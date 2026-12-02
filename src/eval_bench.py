"""공개 벤치마크 객관식 평가 — 로그우도(loglikelihood) 방식, lm-evaluation-harness 프롬프트를 따름 (11-29).

    .venv/bin/python src/eval_bench.py --ckpt runs/32_sft-v2_400M_2ep/best.pt --out /tmp/bench_best.json --limit 300

왜 이 방식인가
  - 생성(600토큰 탐욕)으로 푸는 기출 평가는 111문항에 45분이 걸린다. 가중치를 고칠 때마다 돌리기엔 느리다.
  - 객관식 로그우도는 선택지마다 순전파 한 번이면 끝난다. 생성·형식 실패(루프, '정답:' 누락)와 상관없이
    "모델이 정답 쪽에 확률을 더 주는가"만 잰다. 그래서 편집이 **지식·이해를 망가뜨렸는지** 보는 안전망으로 쓴다.
  - Base와 SFT 체크포인트를 같은 프롬프트(채팅 토큰 없음)로 재므로 나란히 비교할 수 있다.

과제 (chance = 찍기 기준선)
  | 과제 | 언어 | 선택지 | 지표 | chance |
  |---|---|---|---|---|
  | kobest_boolq     | 한 | 예/아니오        | acc, macro_f1 | 50% |
  | kobest_copa      | 한 | 원인·결과 2지    | acc           | 50% |
  | kobest_hellaswag | 한 | 이어질 문장 4지  | acc_norm      | 25% |
  | kobest_sentineg  | 한 | 긍정/부정        | acc, macro_f1 | 50% |
  | kobest_wic       | 한 | 같은 뜻 예/아니오 | acc, macro_f1 | 50% |
  | haerae_* (6종)   | 한 | 한국 지식·어휘 5지 | acc, acc_norm | 20% |
  | arc_easy         | 영 | 과학 4지         | acc_norm      | 25% |
  | hellaswag        | 영 | 이어질 문장 4지  | acc_norm      | 25% |
  acc는 선택지 로그확률 합, acc_norm은 선택지 바이트 길이로 나눈 값으로 고른다 (lm-eval 규약).
  모든 과제에 다중 클래스 macro_f1(acc 기준)과 macro_f1_norm(acc_norm 기준)을 함께 남긴다.

결과 json의 items에 문항별 정답 여부(0/1)를 남긴다. 편집 전후를 같은 문항끼리 짝지어 비교(McNemar)할 수 있다.
데이터는 data/bench_pub/ (HF skt/kobest_v1 test, HAERAE-HUB/HAE_RAE_BENCH test, allenai/ai2_arc ARC-Easy test, Rowan/hellaswag validation).
"""
import argparse
import json
import os
import random
import re
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE  # noqa: E402
from model_v2 import GPTv2  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data/bench_pub')


def _jsonl(name):
    return [json.loads(l) for l in open(os.path.join(DATA, name), encoding='utf-8') if l.strip()]


def _parquet(name):
    import pandas as pd
    return pd.read_parquet(os.path.join(DATA, name)).to_dict('records')


def _hs_clean(t):
    t = t.strip().replace(' [title]', '. ')
    t = re.sub(r'\[.*?\]', '', t)
    return t.replace('  ', ' ')


def load_task(name):
    """(context, [choices], gold_index) 목록."""
    out = []
    if name == 'kobest_boolq':
        for d in _jsonl('kobest_boolq.jsonl'):
            out.append((f"{d['paragraph']} 질문: {d['question']} 답변:", [' 아니오', ' 예'], int(d['label'])))
    elif name == 'kobest_copa':
        for d in _jsonl('kobest_copa.jsonl'):
            conn = {'원인': ' 왜냐하면', '결과': ' 그래서'}[d['question'].strip()]
            out.append((d['premise'].strip().rstrip('.') + conn,
                        [' ' + d['alternative_1'], ' ' + d['alternative_2']], int(d['label'])))
    elif name == 'kobest_hellaswag':
        for d in _jsonl('kobest_hellaswag.jsonl'):
            out.append((d['context'], [' ' + d[f'ending_{i}'] for i in range(1, 5)], int(d['label'])))
    elif name == 'kobest_sentineg':
        for d in _jsonl('kobest_sentineg.jsonl'):
            out.append((f"문장: {d['sentence']} 긍부정:", [' 부정', ' 긍정'], int(d['label'])))
    elif name == 'kobest_wic':
        for d in _jsonl('kobest_wic.jsonl'):
            out.append((f"문장1: {d['context_1']} 문장2: {d['context_2']} 두 문장에서 {d['word']}가 같은 뜻으로 쓰였나?",
                        [' 아니오', ' 예'], int(d['label'])))
    elif name == 'arc_easy':
        for d in _parquet('arc_easy_test.parquet'):
            labels = list(d['choices']['label'])
            out.append((f"Question: {d['question']}\nAnswer:", [' ' + t for t in d['choices']['text']],
                        labels.index(d['answerKey'])))
    elif name == 'hellaswag':
        for d in _parquet('hellaswag_val.parquet'):
            ctx = d['ctx_a'] + ' ' + d['ctx_b'].capitalize()
            out.append((_hs_clean(d['activity_label'] + ': ' + ctx), [' ' + _hs_clean(e) for e in d['endings']],
                        int(d['label'])))
    elif name.startswith('haerae_'):
        # lm-evaluation-harness _default_haerae_yaml 규약: doc_to_text=query, target_delimiter=" ", choices=(A)..(E)
        opts = ['(A)', '(B)', '(C)', '(D)', '(E)']
        for d in _jsonl(name + '.jsonl'):
            ans = d['answer'].strip()
            out.append((d['query'], [' ' + o for o in opts], opts.index(ans)))
    else:
        raise ValueError(name)
    return out


HAERAE_TASKS = [
    'haerae_general_knowledge', 'haerae_history', 'haerae_loan_words',
    'haerae_rare_words', 'haerae_standard_nomenclature', 'haerae_reading_comprehension',
]
TASKS = ['kobest_boolq', 'kobest_copa', 'kobest_hellaswag', 'kobest_sentineg', 'kobest_wic',
         'arc_easy', 'hellaswag'] + HAERAE_TASKS
MAIN = {'kobest_hellaswag': 'acc_norm', 'arc_easy': 'acc_norm', 'hellaswag': 'acc_norm'}


def macro_f1(pred, gold, n_cls=None):
    if n_cls is None:
        n_cls = max(max(pred, default=0), max(gold, default=0)) + 1
    f = []
    for c in range(n_cls):
        tp = sum(p == c and g == c for p, g in zip(pred, gold))
        fp = sum(p == c and g != c for p, g in zip(pred, gold))
        fn = sum(p != c and g == c for p, g in zip(pred, gold))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(f) / n_cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tasks', default=','.join(TASKS))
    ap.add_argument('--limit', type=int, default=0, help='과제마다 고정 시드로 섞은 앞 N문항만 (0=전부)')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--fp16', action='store_true', help='MPS/CUDA에서 반정밀도(fp16) 추론 가속')
    ap.add_argument('--max-len', type=int, default=1024, help='문맥이 길면 왼쪽을 자른다')
    ap.add_argument('--chat', action='store_true',
                    help='SFT 채팅 형식: <|user|> 문맥 <|assistant|> 선택지 (형식 차이로 인한 하락분을 가르기 위함)')
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    meta = ck['tokenizer']
    tok = BPE([tuple(m) for m in meta['merges']], list(meta['vocab']))
    model = GPTv2(ck['cfg'], drop=0.0)
    model.load_state_dict(ck['model'])
    model = model.to(a.device).eval()
    if a.fp16 and a.device != 'cpu':
        model = model.half()
    del ck['model']
    sp = ck.get('special') or {}
    if a.chat and not {'user', 'assistant'} <= set(sp):
        raise SystemExit('--chat: 체크포인트에 user/assistant 특수 토큰이 없음 (base 모델은 채팅 형식 불가)')

    @torch.no_grad()
    def score(ctx, choices):
        """선택지마다 (로그확률 합, 바이트 수). 한 문항의 선택지를 한 배치로 민다."""
        c_ids = [sp['user']] + tok.encode(ctx) + [sp['assistant']] if a.chat else tok.encode(ctx)
        seqs, spans = [], []
        for ch in choices:
            x_ids = tok.encode(ch.lstrip() if a.chat else ch)
            ids = (c_ids + x_ids)[-a.max_len:]
            seqs.append(ids)
            spans.append(len(x_ids))
        L = max(map(len, seqs))
        x = torch.zeros(len(seqs), L, dtype=torch.long)
        for i, s in enumerate(seqs):
            x[i, :len(s)] = torch.tensor(s)
        logits, _ = model(x.to(a.device))
        lp = F.log_softmax(logits.float(), -1).cpu()
        res = []
        for i, (s, n) in enumerate(zip(seqs, spans)):
            tgt = torch.tensor(s[len(s) - n:])
            pos = torch.arange(len(s) - n - 1, len(s) - 1)
            res.append((lp[i, pos, tgt].sum().item(), len(choices[i].encode('utf-8'))))
        return res

    out = {'ckpt': a.ckpt, 'iter': ck.get('iter'), 'limit': a.limit, 'chat': a.chat, 'fp16': a.fp16, 'tasks': {}}
    t0 = time.time()
    for name in a.tasks.split(','):
        docs = load_task(name)
        random.Random(0).shuffle(docs)
        if a.limit:
            docs = docs[:a.limit]
        acc, accn, pred, predn, gold = [], [], [], [], []
        n_cls = len(docs[0][1])
        for k, (ctx, choices, g) in enumerate(docs):
            r = score(ctx, choices)
            p = max(range(len(r)), key=lambda i: r[i][0])
            pn = max(range(len(r)), key=lambda i: r[i][0] / r[i][1])
            acc.append(int(p == g)); accn.append(int(pn == g))
            pred.append(p); predn.append(pn); gold.append(g)
            if a.device == 'mps' and (k + 1) % 200 == 0:
                torch.mps.empty_cache()
        m = MAIN.get(name, 'acc')
        n = len(docs)
        res = {'n': n, 'acc': round(sum(acc) / n, 4), 'acc_norm': round(sum(accn) / n, 4), 'main': m,
               'chance': round(1 / n_cls, 4)}
        main_v = res[m]
        res['stderr'] = round((main_v * (1 - main_v) / n) ** 0.5, 4)
        res['macro_f1'] = round(macro_f1(pred, gold, n_cls), 4)
        res['macro_f1_norm'] = round(macro_f1(predn, gold, n_cls), 4)
        res['items'] = accn if m == 'acc_norm' else acc
        out['tasks'][name] = res
        print('BENCH {} · {} {:.1%} ±{:.1%} · f1 {:.3f} (찍기 {:.0%}) · n={} · {:.1f}분'.format(
            name, m, main_v, res['stderr'], res['macro_f1'], res['chance'], n, (time.time() - t0) / 60), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False)
    print('BENCH_DONE {:.1f}분'.format((time.time() - t0) / 60), flush=True)


if __name__ == '__main__':
    main()
