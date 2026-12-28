"""Gemini Helium SFT 검수·교정 청크 분할/안전 병합 키트 (`data/sft/v5_1/` 원본 무변경).

    # 단위 테스트
    .venv/bin/python src/sft/helium_clean_kit.py --self-test

    # 청크 분할 (파일럿: --limit 40, 전량: --limit 0)
    .venv/bin/python src/sft/helium_clean_kit.py prep \
        --src data/sft/v5_1/pairs_slim.jsonl \
        --out-dir data/sft/v5_2_helium/pilot/pairs_slim \
        --chunk-size 40 --limit 40

    # 패치 안전 병합 + 결정론적 검증 + Before/After diff 리포트
    .venv/bin/python src/sft/helium_clean_kit.py merge \
        --work-dir data/sft/v5_2_helium/pilot/pairs_slim

패치 JSONL 계약 (`patches/patch_XXXX.jsonl`, 청크 내 `_cid` 0..N-1당 1줄):
  - {"_cid": 0, "action": "KEEP"}
  - {"_cid": 1, "action": "DROP", "reason": "사유"}
  - {"_cid": 2, "action": "FIX", "patch": {"answer": "..."}, "reason": "사유"}
"""
import argparse
import collections
import glob
import json
import os
import random
import re
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from rl.verifiers import _extract_boolq, _extract_mcqa_letter, repetition_penalty, score_ifeval  # noqa: E402

TAG_BLEED_RE = re.compile(r'<\|(?:tool|result|end|user|assistant|system|think)\|>')
PROTECTED_KEYS = frozenset({'_cid', '_src_line', 'source', 'src_key', 'kind', 'tool', 'mode', 'now', 'rule', 'gold_letter', 'gold_bool', 'test', 'key'})


def _ans_texts(row):
    if 'turns' in row and isinstance(row['turns'], list):
        return [str(t.get('a', t.get('answer', ''))) for t in row['turns'] if isinstance(t, dict)]
    if 'a' in row:
        return [str(row.get('a', ''))]
    return [str(row.get('answer', ''))]


def _validate_row(orig_row, patched_row):
    """FIX 결과를 결정론적으로 검증해 (ok, reason) 반환. 실패 시 merge가 원본으로 안전 폴백한다."""
    if 'turns' in orig_row:
        ts = patched_row.get('turns')
        if not isinstance(ts, list) or not ts:
            return False, 'turns_empty_or_not_list'
        for t in ts:
            if not isinstance(t, dict):
                return False, 'turn_not_dict'
            q = str(t.get('q', '')).strip()
            a = str(t.get('a', t.get('answer', ''))).strip()
            if not q or not a:
                return False, 'turn_empty_qa'
    elif orig_row.get('kind') == 'tool':
        for k in ('q', 'call', 'result'):
            if not str(patched_row.get(k, '')).strip():
                return False, f'tool_missing_{k}'
        if not str(patched_row.get('a', patched_row.get('answer', ''))).strip():
            return False, 'tool_empty_a'
    else:
        q = str(patched_row.get('question', patched_row.get('q', ''))).strip()
        a = str(patched_row.get('answer', patched_row.get('a', ''))).strip()
        if not q or not a:
            return False, 'single_empty_qa'

    for a in _ans_texts(patched_row):
        if TAG_BLEED_RE.search(a):
            return False, 'tag_bleed'
        pen, r_why = repetition_penalty(a)
        if pen < 0 and r_why != 'empty':
            return False, f'rep_{r_why}'

    joined_ans = '\n'.join(_ans_texts(patched_row)).strip()
    if orig_row.get('rule'):
        _, strict, rsn = score_ifeval(orig_row['rule'], joined_ans)
        if not strict:
            return False, f'ifeval_{orig_row["rule"]}_{rsn}'
    if orig_row.get('gold_letter'):
        g = str(orig_row['gold_letter']).strip().upper()
        if _extract_mcqa_letter(joined_ans) != g:
            return False, f'mcqa_mismatch_{g}'
    if orig_row.get('gold_bool') is not None:
        g_int = 1 if str(orig_row['gold_bool']).strip() in ('1', '예', 'true', 'True') else 0
        if _extract_boolq(joined_ans) != g_int:
            return False, f'boolq_mismatch_{g_int}'
    return True, 'ok'


def _apply_patch(orig_row, patch_dict):
    out = dict(orig_row)
    if not isinstance(patch_dict, dict):
        return out
    for k, v in patch_dict.items():
        if k in PROTECTED_KEYS:
            continue
        out[k] = v
    return out


def cmd_prep(src, out_dir, chunk_size=40, limit=0, seed=42):
    os.makedirs(os.path.join(out_dir, 'chunks'), exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'patches'), exist_ok=True)

    rows = []
    with open(src, encoding='utf-8') as f:
        for idx, line in enumerate(f):
            if line.strip():
                rows.append((idx, json.loads(line)))
    if limit > 0 and limit < len(rows):
        rng = random.Random(seed)
        rows = rng.sample(rows, limit)
        rows.sort(key=lambda x: x[0])

    chunk_sizes = []
    for ci, start in enumerate(range(0, len(rows), chunk_size)):
        part = rows[start:start + chunk_size]
        cp = os.path.join(out_dir, 'chunks', f'chunk_{ci:04d}.jsonl')
        with open(cp, 'w', encoding='utf-8') as f:
            for cid, (sline, obj) in enumerate(part):
                rec = {'_cid': cid, '_src_line': sline}
                rec.update(obj)
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        chunk_sizes.append({'chunk': f'chunk_{ci:04d}.jsonl', 'n': len(part), 'bytes': os.path.getsize(cp)})

    meta = {
        'src': src,
        'out_dir': out_dir,
        'total_rows': len(rows),
        'chunk_size': chunk_size,
        'n_chunks': len(chunk_sizes),
        'limit': limit,
        'seed': seed,
        'chunks': chunk_sizes,
    }
    with open(os.path.join(out_dir, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f'PREP_OK | src={os.path.basename(src)} | total={len(rows)} | chunks={len(chunk_sizes)} -> {out_dir}')
    for c in chunk_sizes:
        print(f"  {c['chunk']} | n={c['n']:2d} | bytes={c['bytes']:6d}")
    return meta


def cmd_merge(work_dir):
    chunk_paths = sorted(glob.glob(os.path.join(work_dir, 'chunks', 'chunk_*.jsonl')))
    if not chunk_paths:
        raise FileNotFoundError(f'청크 파일 없음: {work_dir}/chunks')

    clean_rows, drop_rows, diff_rows, warn_rows = [], [], [], []
    counts = collections.Counter()
    drop_reasons = collections.Counter()
    fix_reasons = collections.Counter()

    for cp in chunk_paths:
        cname = os.path.basename(cp)
        pname = cname.replace('chunk_', 'patch_')
        pp = os.path.join(work_dir, 'patches', pname)
        orig_by_cid = {}
        with open(cp, encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    o = json.loads(line)
                    orig_by_cid[int(o['_cid'])] = o

        patch_by_cid = {}
        if os.path.isfile(pp):
            with open(pp, encoding='utf-8') as f:
                for lno, line in enumerate(f, 1):
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        p = json.loads(s)
                        if isinstance(p, dict) and '_cid' in p:
                            patch_by_cid[int(p['_cid'])] = p
                    except ValueError as e:
                        warn_rows.append({'chunk': cname, 'line': lno, 'error': f'json_parse:{e}'})

        for cid in sorted(orig_by_cid.keys()):
            raw = orig_by_cid[cid]
            sline = raw.get('_src_line')
            orig = {k: v for k, v in raw.items() if k not in ('_cid', '_src_line')}
            counts['total'] += 1
            p = patch_by_cid.get(cid)
            if p is None:
                counts['missing_patch'] += 1
                clean_rows.append(orig)
                warn_rows.append({'chunk': cname, '_cid': cid, '_src_line': sline, 'error': 'missing_patch_kept_orig'})
                continue

            act = str(p.get('action', '')).upper()
            rsn = str(p.get('reason', '')).strip()
            if act == 'KEEP':
                counts['keep'] += 1
                clean_rows.append(orig)
            elif act == 'DROP':
                counts['drop'] += 1
                drop_reasons[rsn or 'unspecified'] += 1
                drop_rows.append({'_chunk': cname, '_cid': cid, '_src_line': sline, 'reason': rsn, 'row': orig})
            elif act == 'FIX':
                cand = _apply_patch(orig, p.get('patch'))
                ok, why = _validate_row(orig, cand)
                if ok:
                    counts['fix_ok'] += 1
                    fix_reasons[rsn or 'unspecified'] += 1
                    clean_rows.append(cand)
                    diff_rows.append({
                        '_chunk': cname, '_cid': cid, '_src_line': sline, 'reason': rsn,
                        'before': orig, 'after': cand,
                    })
                else:
                    counts['fix_fallback'] += 1
                    clean_rows.append(orig)
                    warn_rows.append({'chunk': cname, '_cid': cid, '_src_line': sline, 'error': f'fix_safety_fail:{why}', 'reason': rsn})
            else:
                counts['bad_action_fallback'] += 1
                clean_rows.append(orig)
                warn_rows.append({'chunk': cname, '_cid': cid, '_src_line': sline, 'error': f'bad_action:{act}'})

    def _dump(fn, data):
        with open(os.path.join(work_dir, fn), 'w', encoding='utf-8') as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')

    _dump('clean.jsonl', clean_rows)
    _dump('dropped.jsonl', drop_rows)
    _dump('fixed_diffs.jsonl', diff_rows)
    _dump('merge_warnings.jsonl', warn_rows)

    summary = {
        'work_dir': work_dir,
        **{k: counts[k] for k in ('total', 'keep', 'fix_ok', 'fix_fallback', 'drop', 'missing_patch', 'bad_action_fallback')},
        'clean_out': len(clean_rows),
        'top_fix_reasons': fix_reasons.most_common(5),
        'top_drop_reasons': drop_reasons.most_common(5),
    }
    with open(os.path.join(work_dir, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"MERGE_OK | {os.path.basename(work_dir)} | total={summary['total']} "
          f"keep={summary['keep']} fix_ok={summary['fix_ok']} fallback={summary['fix_fallback']} "
          f"drop={summary['drop']} missing={summary['missing_patch']} clean_out={summary['clean_out']}")
    return summary


def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, 'in.jsonl')
        work = os.path.join(tmp, 'work')
        samples = [
            {'source': 's', 'question': '안녕?', 'answer': '안녕하세요! 무엇을 도와드릴까요?'},
            {'source': 's', 'rule': 'three_lines', 'question': 'q', 'answer': '첫째 줄.\n둘째 줄.\n셋째 줄.'},
            {'source': 's', 'turns': [{'q': '질문1', 'a': '답변1'}, {'q': '질문2', 'a': '답변2'}]},
            {'source': 's', 'question': '그림 보고 풀어라', 'answer': '정답은 3번'},
        ]
        with open(src, 'w', encoding='utf-8') as f:
            for r in samples:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        cmd_prep(src, work, chunk_size=10, limit=0)
        patches = [
            {'_cid': 0, 'action': 'KEEP'},
            # three_lines 위반 → 안전 폴백되어야 함!
            {'_cid': 1, 'action': 'FIX', 'patch': {'answer': '한 줄로 줄임'}, 'reason': 'bad_edit'},
            # 정상 turns 수정
            {'_cid': 2, 'action': 'FIX', 'patch': {'turns': [{'q': '질문1', 'a': '다듬은 답변1'}, {'q': '질문2', 'a': '다듬은 답변2'}]}, 'reason': 'polish'},
            {'_cid': 3, 'action': 'DROP', 'reason': 'missing_diagram'},
        ]
        with open(os.path.join(work, 'patches', 'patch_0000.jsonl'), 'w', encoding='utf-8') as f:
            for p in patches:
                f.write(json.dumps(p, ensure_ascii=False) + '\n')
        st = cmd_merge(work)
        assert st['keep'] == 1 and st['fix_ok'] == 1 and st['fix_fallback'] == 1 and st['drop'] == 1 and st['clean_out'] == 3, st
    print('HELIUM_CLEAN_KIT_SELF_TEST_OK')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--self-test', action='store_true')
    sub = ap.add_subparsers(dest='cmd')
    p_prep = sub.add_parser('prep')
    p_prep.add_argument('--src', required=True)
    p_prep.add_argument('--out-dir', required=True)
    p_prep.add_argument('--chunk-size', type=int, default=40)
    p_prep.add_argument('--limit', type=int, default=0)
    p_prep.add_argument('--seed', type=int, default=42)
    p_merge = sub.add_parser('merge')
    p_merge.add_argument('--work-dir', required=True)
    a = ap.parse_args()
    if a.self_test:
        self_test()
    elif a.cmd == 'prep':
        cmd_prep(a.src, a.out_dir, a.chunk_size, a.limit, a.seed)
    elif a.cmd == 'merge':
        cmd_merge(a.work_dir)
    else:
        ap.print_help()


if __name__ == '__main__':
    main()
