"""SFT v6 통제 A/B 평가기 — Adaptive `<|think|>` 발동률 & 버킷별 결정론적 정답률 측정 (notes/54).

    .venv/bin/python -u src/eval_sft_v6_ab.py \
        --ckpt runs/arm_b/best.pt --eval-file data/sft/v6_ab/eval_holdout.jsonl \
        --mode auto --out runs/arm_b/eval_auto.json

지원 모드 (--mode):
  - legacy    : `<|user|> q <|assistant|>` 프리필 (기존 Whole-only Arm A)
  - auto      : `<|user|> q <|assistant|><|think|>` 없이 모델이 스스로 `<|think|>` 시작 vs `<|end|>`(OFF) 결정
  - force_off : `<|user|> q <|assistant|><|think|><|end|>` 프리필 (100% 생각 생략)
  - force_on  : `<|user|> q <|assistant|><|think|>\n` 프리필 후 첫 토큰 `<|end|>` 차단
"""
import argparse
import collections
import json
import os
import re
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE  # noqa: E402
from model_v2 import GPTv2  # noqa: E402
from rl.verifiers import (  # noqa: E402
    REFUSAL_RE,
    _extract_boolq,
    _extract_mcqa_letter,
    repetition_penalty,
    score_ifeval,
    score_rag_miss,
)


def extract_numbers(text):
    return [float(x.replace(',', '')) for x in re.findall(r'-?\d+(?:,\d{3})*(?:\.\d+)?', text or '')]


def numbers_close(a, b):
    try:
        fa, fb = float(str(a).replace(',', '')), float(str(b).replace(',', ''))
    except (ValueError, TypeError):
        return False
    return abs(fa - fb) <= max(1e-3, 1e-4 * max(abs(fa), abs(fb)))


def extract_circled(text):
    m = re.findall(r'[①②③④⑤]', text or '')
    if not m:
        return None
    me = re.findall(r'(?:정답|답|따라서|그러므로)[^①②③④⑤\n]{0,20}([①②③④⑤])', text or '')
    return me[-1] if me else m[-1]


def grounded_ratio(ans, passage):
    keys = re.findall(r'[가-힣A-Za-z0-9]{2,}', ans or '')
    if not keys:
        return 0.0
    return sum(k in (passage or '') for k in keys) / len(keys)


def split_think_and_answer(raw_text):
    """생성 문자열에서 `<|think|> ... <|end|>` 사고 구간과 최종 답변을 분리한다."""
    t = raw_text or ''
    if '<|think|>' in t:
        _, rest = t.split('<|think|>', 1)
        if '<|end|>' in rest:
            th, ans = rest.split('<|end|>', 1)
            return th.strip(), ans.replace('<|endoftext|>', '').strip(), True
        return rest.replace('<|endoftext|>', '').strip(), '', True
    return '', t.replace('<|endoftext|>', '').strip(), False


def score_holdout_item(row, pred_ans):
    """홀드아웃 7개 버킷에 대해 결정론적 합격 여부를 채점한다."""
    ans = (pred_ans or '').strip()
    if not ans:
        return False, 'empty'
    pen, r_why = repetition_penalty(ans)
    if pen < 0:
        return False, r_why

    b = row.get('bucket', '')
    gold_ans = str(row.get('answer') or '').strip()

    if b in ('a1_exam', 'a3_reason_proc'):
        # 1) 객관식 (A~E) / ①~⑤ / BoolQ / 숫자 순으로 골드 형식 추출
        g_mcqa = _extract_mcqa_letter(gold_ans)
        if g_mcqa and re.search(r'정답\s*:\s*\(?[A-E]\)?', gold_ans):
            return (_extract_mcqa_letter(ans) == g_mcqa), 'mcqa'
        g_circ = extract_circled(gold_ans)
        if g_circ and re.search(r'정답\s*:\s*[①②③④⑤]', gold_ans):
            return (extract_circled(ans) == g_circ), 'circled'
        if gold_ans.startswith(('예.', '아니오.', '예 ', '아니오 ')):
            g_b = _extract_boolq(gold_ans)
            return (_extract_boolq(ans) == g_b), 'boolq'
        gn = extract_numbers(gold_ans)
        pn = extract_numbers(ans)
        if gn and pn:
            return numbers_close(pn[-1], gn[-1]), 'num'
        return (len(ans) >= 4), 'len_fallback'

    if b == 'a2_math':
        gn = extract_numbers(gold_ans)
        pn = extract_numbers(ans)
        if not gn or not pn:
            return False, 'no_num'
        return numbers_close(pn[-1], gn[-1]), 'math_num'

    if b == 'b1_hinted_rag':
        mode = (row.get('steps') or {}).get('mode', 'hit')
        if mode == 'miss':
            _, st, rsn = score_rag_miss(row.get('question', ''), ans)
            return st, f'miss_{rsn}'
        if REFUSAL_RE.search(ans[:60]):
            return False, 'false_refusal'
        return (grounded_ratio(ans, row.get('question', '')) >= 0.25), 'hit_ground'

    if b == 'b2_repair':
        ok_kind = (row.get('steps') or {}).get('orig_kind', '')
        if ok_kind.startswith('ifeval:'):
            rule = ok_kind.split(':', 1)[1]
            _, st, rsn = score_ifeval(rule, ans)
            return st, f'ifeval_{rsn}'
        if ok_kind == 'rag_miss':
            _, st, rsn = score_rag_miss(row.get('question', ''), ans)
            return st, f'ragmiss_{rsn}'
        return (len(ans) >= 6), 'repair_nonempty'

    if b == 'b3_bridge':
        gn = extract_numbers(gold_ans)
        pn = extract_numbers(ans)
        if gn and pn:
            return any(numbers_close(x, gn[-1]) for x in pn), 'bridge_num'
        return (grounded_ratio(ans, gold_ans) >= 0.25 or len(ans) >= 8), 'bridge_text'

    # b4_multiturn
    return (len(ans) >= 10), 'mt_nonempty'


@torch.no_grad()
def generate_greedy(model, tok, prompt_ids, max_new_tokens, block_size, device,
                    forbid_first_id=None, stop_ids=()):
    """KV 미사용/단순 안전 greedy 디코더 (평가 재현성 보장, T4/CPU 호환)."""
    ids = list(prompt_ids[-block_size:])
    out = []
    for step in range(max_new_tokens):
        x = torch.tensor([ids[-block_size:]], dtype=torch.long, device=device)
        logits, _ = model(x)
        next_logits = logits[0, -1, :].float()
        if step == 0 and forbid_first_id is not None:
            next_logits[forbid_first_id] = -float('inf')
        nxt = int(torch.argmax(next_logits).item())
        ids.append(nxt)
        out.append(nxt)
        if nxt in stop_ids:
            break
    return out


def build_prompt_ids(row, tok, special, mode):
    ids = []
    sys_txt = (row.get('system') or '').strip()
    if sys_txt and 'system' in special:
        ids += [special['system']] + tok.encode(sys_txt)
    if row.get('bucket') == 'b4_multiturn' and isinstance(row.get('steps'), dict):
        st = row['steps']
        for pt in st.get('prefix_turns') or []:
            ids += [special['user']] + tok.encode(pt.get('q', '')) + [special['assistant']] + tok.encode(pt.get('a', '')) + [tok.eot_id]
        q_txt = row.get('question', '')
        if st.get('last_result'):
            q_txt = f"[참고 검색 결과]\n{st['last_result']}\n\n{q_txt}"
    else:
        q_txt = row.get('question', '')
    ids += [special['user']] + tok.encode(q_txt) + [special['assistant']]
    if mode == 'force_off' and 'think' in special and 'end' in special:
        ids += [special['think'], special['end']]
    elif mode == 'force_on' and 'think' in special:
        ids += [special['think']] + tok.encode('\n')
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--eval-file', required=True)
    ap.add_argument('--mode', default='', choices=('', 'legacy', 'auto', 'force_off', 'force_on'))
    ap.add_argument('--max-new-tokens', type=int, default=256)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--device', default='auto', choices=('auto', 'cuda', 'mps', 'cpu'))
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    device = ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu') if args.device == 'auto' else args.device
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    meta = ck['tokenizer']
    tok = BPE([tuple(m) for m in meta['merges']], list(meta['vocab']))
    special = dict(ck.get('special') or {})
    mode = args.mode or ('auto' if ck.get('think_mode') == 'adaptive' else 'legacy')

    model = GPTv2(ck['cfg'], drop=0.0).to(device)
    model.load_state_dict(ck['model'])
    model.eval()
    block_size = ck['cfg']['block_size']

    rows = [json.loads(l) for l in open(args.eval_file, encoding='utf-8') if l.strip()]
    if args.limit > 0:
        rows = rows[:args.limit]

    t0 = time.time()
    by_bucket = collections.defaultdict(lambda: {'n': 0, 'ok': 0, 'th_on': 0, 'th_off': 0, 'th_chars': 0})
    details = []
    for r in rows:
        p_ids = build_prompt_ids(r, tok, special, mode)
        forbid = special.get('end') if mode == 'force_on' else None
        gen_ids = generate_greedy(model, tok, p_ids, args.max_new_tokens, block_size, device,
                                  forbid_first_id=forbid, stop_ids=(tok.eot_id,))
        raw_txt = tok.decode(gen_ids)
        if mode == 'force_on':
            raw_txt = '<|think|>\n' + raw_txt
        elif mode == 'force_off':
            raw_txt = raw_txt
        th_txt, ans_txt, had_th_tag = split_think_and_answer(raw_txt)
        th_triggered = bool(th_txt) if mode != 'force_off' else False
        ok, why = score_holdout_item(r, ans_txt if (had_th_tag or mode == 'force_on') else raw_txt)
        st = by_bucket[r.get('bucket', '?')]
        st['n'] += 1
        st['ok'] += int(ok)
        if th_triggered:
            st['th_on'] += 1
            st['th_chars'] += len(th_txt)
        else:
            st['th_off'] += 1
        details.append({
            'src_key': r.get('src_key'),
            'bucket': r.get('bucket'),
            'expect_think': bool(r.get('use_think', True)),
            'th_triggered': th_triggered,
            'ok': ok,
            'reason': why,
            'think_preview': th_txt[:120],
            'ans_preview': ans_txt[:120],
        })

    tot_n = sum(v['n'] for v in by_bucket.values())
    tot_ok = sum(v['ok'] for v in by_bucket.values())
    exp_on = [d for d in details if d['expect_think']]
    exp_off = [d for d in details if not d['expect_think']]
    summary = {
        'ckpt': args.ckpt,
        'mode': mode,
        'total_n': tot_n,
        'total_ok': tot_ok,
        'pass_rate': round(tot_ok / max(1, tot_n), 4),
        'think_rate_when_expected_on': round(sum(d['th_triggered'] for d in exp_on) / max(1, len(exp_on)), 4) if exp_on else None,
        'think_rate_when_expected_off': round(sum(d['th_triggered'] for d in exp_off) / max(1, len(exp_off)), 4) if exp_off else None,
        'elapsed_s': round(time.time() - t0, 2),
        'by_bucket': {
            b: {
                'n': v['n'],
                'ok': v['ok'],
                'pass_rate': round(v['ok'] / max(1, v['n']), 4),
                'think_on_rate': round(v['th_on'] / max(1, v['n']), 4),
                'avg_think_chars': round(v['th_chars'] / max(1, v['th_on']), 1) if v['th_on'] else 0.0,
            }
            for b, v in sorted(by_bucket.items())
        },
        'samples': details[:5],
    }
    print(f"\n=== EVAL {os.path.basename(args.ckpt)} [mode={mode}] : {tot_ok}/{tot_n} ({summary['pass_rate']*100:.1f}%) in {summary['elapsed_s']:.1f}s ===")
    for b, v in summary['by_bucket'].items():
        print(f"  {b:15s} | {v['ok']:3d}/{v['n']:3d} ({v['pass_rate']*100:5.1f}%) | think_on={v['think_on_rate']*100:5.1f}% (avg {v['avg_think_chars']:.0f}c)")
    if args.out:
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)


if __name__ == '__main__':
    main()
