"""Process + Adaptive CoT SFT v6 통제 A/B 데이터셋 조립·검증기 (notes/54).

    # 파일럿(196건)으로 로컬 조립·인코딩 검증
    .venv/bin/python -u src/sft/build_sft_v6_ab.py --pilot --out-dir /tmp/test_sft_v6_ab

    # 본 18,000건 완료 후 통제 A/B 세트 조립 (24,000건 균등 예산, 홀드아웃 버킷당 50건)
    .venv/bin/python -u src/sft/build_sft_v6_ab.py --full --out-dir data/sft/v6_ab

    # 본 18,000건 + sft_v5.1 전체 통합 프로덕션 SFT v6 조립
    .venv/bin/python -u src/sft/build_sft_v6_ab.py --full --mode full_v6 --out-dir data/sft/v6_full

산출물 (--mode ab):
  - eval_holdout.jsonl      : 7개 버킷에서 사전 분리한 순수 평가셋 (학습셋과 0% 중복 보장)
  - arm_a_whole.jsonl       : sft_v5.1 균형 표본 (Whole-only, think 없음)
  - arm_b_process_cot.jsonl : sft_v5.1 (1 - process_ratio) + Process/CoT 7버킷 (process_ratio)
  - manifest.json           : 건수·비율·토큰·think ON/OFF 통계
"""
import argparse
import collections
import glob
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from bpe import BPE  # noqa: E402
from train_sft import IGNORE, build  # noqa: E402

TOKENIZER_PATH = os.path.join(ROOT, 'data', 'tokenizer', 'bpe_v6_32k.json')
V5_1_DIR = os.path.join(ROOT, 'data', 'sft', 'v5_1')
BUCKETS = (
    'a1_exam',
    'a2_math',
    'a3_reason_proc',
    'b1_hinted_rag',
    'b2_repair',
    'b3_bridge',
    'b4_multiturn',
)


def load_jsonl(path):
    rows = []
    if not os.path.isfile(path):
        return rows
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def normalize_process_row(r):
    """Process+CoT JSONL 레코드를 train_sft.build() 친화 규격으로 변환한다."""
    out = dict(r)
    out.setdefault('source', f"v6_{r.get('bucket', 'proc')}")
    # b4_multiturn: prefix_turns + 마지막 턴을 표준 `turns` 배열로 전개
    if r.get('bucket') == 'b4_multiturn' and isinstance(r.get('steps'), dict):
        st = r['steps']
        turns = []
        for pt in st.get('prefix_turns') or []:
            t_item = {'q': pt.get('q', ''), 'a': pt.get('a', ''), 'think': ''}
            if pt.get('call') and pt.get('result'):
                t_item['call'] = pt['call']
                t_item['result'] = pt['result']
            turns.append(t_item)
        last_t = {
            'q': r.get('question', ''),
            'a': r.get('answer', ''),
            'think': r.get('think', '') if r.get('use_think') else '',
        }
        if st.get('last_result'):
            # 마지막 턴이 직전 검색 결과를 이어받으면 context에 명시(도구 재호출 없는 continuation)
            last_t['q'] = f"[참고 검색 결과]\n{st['last_result']}\n\n{last_t['q']}"
        turns.append(last_t)
        out['turns'] = turns
        out.pop('steps', None)
    return out


def sample_v5_1(rng, total_n, helium_v5_dir=''):
    """data/sft/v5_1/*.jsonl에서 파일별 비율을 보존해 total_n건을 결정적으로 샘플링한다.

    helium_v5_dir 지정 시 파일명 stem별로 clean_final → clean_tone → clean 순으로 우선 사용한다.
    """
    paths = sorted(glob.glob(os.path.join(V5_1_DIR, '*.jsonl')))
    if not paths:
        raise FileNotFoundError(f'sft_v5_1 파일이 없습니다: {V5_1_DIR}')
    by_file = {}
    v5_sources = {}
    for p in paths:
        fn = os.path.basename(p)
        stem = fn.replace('.jsonl', '')
        chosen = p
        if helium_v5_dir:
            for cand in ('clean_final.jsonl', 'clean_tone.jsonl', 'clean.jsonl'):
                cp = os.path.join(helium_v5_dir, stem, cand)
                if os.path.isfile(cp):
                    chosen = cp
                    break
        rows = load_jsonl(chosen)
        by_file[fn] = rows
        v5_sources[stem] = {
            'path': os.path.relpath(chosen, ROOT),
            'helium': (chosen != p),
            'rows': len(rows),
        }
    pool_total = sum(len(v) for v in by_file.values())
    if total_n <= 0 or total_n >= pool_total:
        all_rows = []
        for fn, rows in by_file.items():
            for r in rows:
                x = dict(r)
                x.setdefault('source', fn.replace('.jsonl', ''))
                all_rows.append(x)
        rng.shuffle(all_rows)
        return all_rows, v5_sources

    out = []
    for fn, rows in by_file.items():
        if not rows:
            continue
        k = max(1, int(round(len(rows) / pool_total * total_n)))
        copied = list(rows)
        rng.shuffle(copied)
        for r in copied[:k]:
            x = dict(r)
            x.setdefault('source', fn.replace('.jsonl', ''))
            out.append(x)
    rng.shuffle(out)
    return out[:total_n], v5_sources


def sample_process_stratified(by_bucket, target_n, rng):
    """7개 버킷에서 층화 균형 샘플링해 target_n건을 추출한다."""
    if target_n <= 0:
        return []
    avail = {b: list(rows) for b, rows in by_bucket.items() if rows}
    for rows in avail.values():
        rng.shuffle(rows)
    total_avail = sum(len(v) for v in avail.values())
    if target_n >= total_avail:
        out = [r for rows in avail.values() for r in rows]
        rng.shuffle(out)
        return out

    out = []
    cursors = {b: 0 for b in avail}
    keys = sorted(avail.keys())
    while len(out) < target_n:
        progressed = False
        for b in keys:
            if cursors[b] < len(avail[b]):
                out.append(avail[b][cursors[b]])
                cursors[b] += 1
                progressed = True
                if len(out) >= target_n:
                    break
        if not progressed:
            break
    rng.shuffle(out)
    return out


def verify_build(label, rows, tok, block, think_mode):
    special = {
        'user': tok.stoi['<|user|>'],
        'assistant': tok.stoi['<|assistant|>'],
        'tool': tok.stoi['<|tool|>'],
        'result': tok.stoi['<|result|>'],
        'end': tok.stoi['<|end|>'],
        'system': tok.stoi['<|system|>'],
        'think': tok.stoi['<|think|>'],
    }
    print(f'\n[{label}] think_mode={think_mode} 입력 {len(rows):,}건 검증:')
    X, Y = build(rows, tok, special['user'], special['assistant'], tok.eot_id,
                 block=block, pad_to=None, special=special, tool_mode='auto', think_mode=think_mode)
    n_loss = sum(int((y != IGNORE).sum()) for y in Y)
    n_tot = sum(len(x) for x in X)
    print(f'  총 시퀀스 토큰: {n_tot:,} · 학습(loss) 토큰: {n_loss:,} ({n_loss / max(1, n_tot):.1%})')
    return {'used': len(X), 'skipped': len(rows) - len(X), 'total_tokens': n_tot, 'loss_tokens': n_loss}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pilot', action='store_true', help='data/sft_v6_process/pilot 기반 소규모 검증 조립')
    ap.add_argument('--full', action='store_true', help='data/sft_v6_process/full 기반 정식 조립')
    ap.add_argument('--proc-dir', default='', help='직접 지정 시 우선')
    ap.add_argument('--helium-proc-dir', default='', help='지정 시 {dir}/{bucket}/clean.jsonl 우선 사용')
    ap.add_argument('--helium-v5-dir', default='', help='지정 시 {dir}/{stem}/clean_final|clean_tone|clean.jsonl 우선 사용')
    ap.add_argument('--out-dir', default='')
    ap.add_argument('--mode', choices=('ab', 'full_v6'), default='ab')
    ap.add_argument('--total-n', type=int, default=0, help='A/B Arm별 목표 건수 (0: pilot=240, full=24000)')
    ap.add_argument('--process-ratio', type=float, default=0.30, help='Arm B 내 Process+CoT 비율')
    ap.add_argument('--holdout-per-bucket', type=int, default=0, help='0: pilot=4, full=50')
    ap.add_argument('--block-size', type=int, default=2048)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    is_pilot = args.pilot or not args.full
    if args.proc_dir:
        proc_dir = args.proc_dir
    elif is_pilot:
        proc_dir = os.path.join(ROOT, 'data', 'sft_v6_process', 'pilot')
    else:
        cand_full = os.path.join(ROOT, 'data', 'sft_v6_process', 'full')
        cand_v2 = os.path.join(ROOT, 'data', 'sft_v6_process', 'full_v2')
        proc_dir = cand_full if os.path.isdir(cand_full) else cand_v2
    out_dir = args.out_dir or os.path.join(ROOT, 'data', 'sft', 'v6_ab_pilot' if is_pilot else 'v6_ab')
    total_n = args.total_n or (240 if is_pilot else 24000)
    holdout_k = args.holdout_per_bucket or (4 if is_pilot else 50)
    rng = random.Random(args.seed)

    # 1. Process+CoT 버킷 로드 + 홀드아웃 사전 분리 (zero overlap)
    holdout = []
    train_by_bucket = {}
    holdout_keys = set()
    proc_sources = {}
    for b in BUCKETS:
        fallback_p = os.path.join(proc_dir, f'{b}.jsonl')
        chosen_p = fallback_p
        if args.helium_proc_dir:
            hp = os.path.join(args.helium_proc_dir, b, 'clean.jsonl')
            if os.path.isfile(hp):
                chosen_p = hp
        raw = load_jsonl(chosen_p)
        proc_sources[b] = {
            'path': os.path.relpath(chosen_p, ROOT),
            'helium': (chosen_p != fallback_p),
            'rows': len(raw),
        }
        rng.shuffle(raw)
        ho = raw[:min(holdout_k, max(1, len(raw) // 5))] if raw else []
        b_ho_keys = {r.get('src_key') for r in ho if r.get('src_key')}
        tr = [r for r in raw[len(ho):] if not r.get('src_key') or r.get('src_key') not in b_ho_keys]
        n_sib_drop = (len(raw) - len(ho)) - len(tr)
        for r in ho:
            holdout_keys.add(r.get('src_key'))
            holdout.append(r)
        train_by_bucket[b] = [normalize_process_row(r) for r in tr]
        tag = 'helium' if chosen_p != fallback_p else 'raw'
        extra = f' (sib_excl={n_sib_drop})' if n_sib_drop else ''
        print(f'  bucket {b:15s} [{tag:6s}]: 전체 {len(raw):5d} → holdout {len(ho):3d} / train {len(tr):5d}{extra}')

    # 홀드아웃에 간단한 일상 대화(think OFF 확인용) 태그가 b4에 포함됨
    write_jsonl(os.path.join(out_dir, 'eval_holdout.jsonl'), holdout)
    tok = BPE.load(TOKENIZER_PATH)

    if args.mode == 'full_v6':
        whole_all, v5_sources = sample_v5_1(rng, 0, helium_v5_dir=args.helium_v5_dir)
        proc_all = [r for rows in train_by_bucket.values() for r in rows]
        # 누수 안전 검증
        assert not any(r.get('src_key') in holdout_keys for r in proc_all if r.get('src_key'))
        merged = whole_all + proc_all
        rng.shuffle(merged)
        write_jsonl(os.path.join(out_dir, 'sft_v6_full.jsonl'), merged)
        stats_full = verify_build('sft_v6_full', merged, tok, args.block_size, 'adaptive')
        manifest = {
            'mode': 'full_v6',
            'proc_dir': proc_dir,
            'helium_proc_dir': args.helium_proc_dir,
            'helium_v5_dir': args.helium_v5_dir,
            'proc_sources': proc_sources,
            'v5_sources': v5_sources,
            'holdout': len(holdout),
            'whole': len(whole_all),
            'process': len(proc_all),
            'verify': stats_full,
        }
    else:
        n_proc = int(round(total_n * args.process_ratio))
        n_whole_b = total_n - n_proc
        arm_a, v5_sources = sample_v5_1(rng, total_n, helium_v5_dir=args.helium_v5_dir)
        arm_b_whole = arm_a[:n_whole_b]
        arm_b_proc = sample_process_stratified(train_by_bucket, n_proc, rng)
        assert not any(r.get('src_key') in holdout_keys for r in arm_b_proc if r.get('src_key'))
        arm_b = arm_b_whole + arm_b_proc
        rng.shuffle(arm_b)

        write_jsonl(os.path.join(out_dir, 'arm_a_whole.jsonl'), arm_a)
        write_jsonl(os.path.join(out_dir, 'arm_b_process_cot.jsonl'), arm_b)

        st_a = verify_build('arm_a_whole', arm_a, tok, args.block_size, 'off')
        st_b = verify_build('arm_b_process_cot', arm_b, tok, args.block_size, 'adaptive')
        manifest = {
            'mode': 'ab',
            'proc_dir': proc_dir,
            'helium_proc_dir': args.helium_proc_dir,
            'helium_v5_dir': args.helium_v5_dir,
            'proc_sources': proc_sources,
            'v5_sources': v5_sources,
            'total_n': total_n,
            'process_ratio': args.process_ratio,
            'holdout': len(holdout),
            'arm_a_n': len(arm_a),
            'arm_b_n': len(arm_b),
            'arm_b_whole': len(arm_b_whole),
            'arm_b_proc': len(arm_b_proc),
            'arm_b_buckets': dict(collections.Counter(r.get('bucket', '?') for r in arm_b_proc)),
            'verify_arm_a': st_a,
            'verify_arm_b': st_b,
        }

    with open(os.path.join(out_dir, 'manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f'\nBUILD_SFT_V6_AB_OK → {out_dir}')
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
