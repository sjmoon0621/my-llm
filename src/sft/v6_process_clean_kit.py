"""Process+CoT SFT v6 (`data/sft_v6_process/full_v2/`) Helium 정제 청크 분할/안전 병합 키트.

원본 `data/sft_v6_process/full_v2/`는 절대 수정하지 않는다.
`raw_reasoning`은 청크 파일에서만 제외해 토큰을 절약하고, `merge` 시 원본에서 그대로 복원한다.

    .venv/bin/python src/sft/v6_process_clean_kit.py --self-test
    .venv/bin/python src/sft/v6_process_clean_kit.py prep --bucket a1_exam --chunk-size 25
    .venv/bin/python src/sft/v6_process_clean_kit.py merge --bucket a1_exam
"""
import argparse
import collections
import glob
import json
import os
import re
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from rl.verifiers import repetition_penalty  # noqa: E402

SRC_BASE = os.path.join(ROOT, 'data', 'sft_v6_process', 'full_v2')
OUT_BASE = os.path.join(ROOT, 'data', 'sft_v6_process', 'full_v2_helium')
BUCKETS = (
    'a1_exam',
    'a2_math',
    'a3_reason_proc',
    'b1_hinted_rag',
    'b2_repair',
    'b3_bridge',
    'b4_multiturn',
)
TAG_BLEED_RE = re.compile(r'<\|(?:tool|result|end|user|assistant|system|think)\|>')
MATH_ANS_RE = re.compile(r'답\s*[:：]\s*([^\n]+)')
VALID_CALL_RE = re.compile(r'^(?:search|calc)\s+\S')


def _read_jsonl(path):
    rows = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def _check_text_safety(text, label):
    if TAG_BLEED_RE.search(text):
        return False, f'{label}_tag_bleed'
    pen, why = repetition_penalty(text)
    if pen < 0 and why != 'empty':
        return False, f'{label}_rep_{why}'
    return True, 'ok'


def _apply_and_validate(bucket, orig, patch_dict):
    """패치를 원본(raw_reasoning 포함)에 안전 적용하고 (ok, cand, reason) 반환."""
    if not isinstance(patch_dict, dict):
        return False, orig, 'patch_not_dict'

    cand = json.loads(json.dumps(orig, ensure_ascii=False))
    allowed = {'answer', 'think'}
    if bucket in ('b3_bridge', 'b4_multiturn'):
        allowed.add('steps')

    for k, v in patch_dict.items():
        if k not in allowed:
            continue
        if k in ('answer', 'think'):
            if not isinstance(v, str):
                return False, orig, f'{k}_not_str'
            cand[k] = v
        elif k == 'steps':
            if bucket == 'b3_bridge':
                ost = orig.get('steps')
                if not isinstance(ost, list) or not isinstance(v, list) or len(ost) != len(v):
                    return False, orig, 'b3_steps_len_mismatch'
                new_steps = []
                for si, (bo, bp) in enumerate(zip(ost, v)):
                    if not isinstance(bp, dict):
                        return False, orig, f'b3_step{si}_not_dict'
                    ns = dict(bo)
                    # result는 절대 불변, call과 think만 허용
                    if 'result' in bp and bp['result'] != bo.get('result'):
                        return False, orig, f'b3_step{si}_result_changed'
                    if 'call' in bp:
                        if not isinstance(bp['call'], str) or not VALID_CALL_RE.match(bp['call'].strip()):
                            return False, orig, f'b3_step{si}_invalid_call'
                        ns['call'] = bp['call']
                    if 'think' in bp:
                        if not isinstance(bp['think'], str):
                            return False, orig, f'b3_step{si}_think_not_str'
                        ns['think'] = bp['think']
                    new_steps.append(ns)
                cand['steps'] = new_steps
            elif bucket == 'b4_multiturn':
                ost = orig.get('steps')
                if not isinstance(ost, dict) or not isinstance(v, dict):
                    return False, orig, 'b4_steps_type_mismatch'
                if 'last_result' in v and v['last_result'] != ost.get('last_result'):
                    return False, orig, 'b4_last_result_changed'
                bpts = ost.get('prefix_turns')
                apts = v.get('prefix_turns')
                if bpts is not None:
                    if not isinstance(apts, list) or len(bpts) != len(apts):
                        return False, orig, 'b4_prefix_len_mismatch'
                    new_pts = []
                    for ti, (bo, bp) in enumerate(zip(bpts, apts)):
                        if not isinstance(bp, dict):
                            return False, orig, f'b4_pt{ti}_not_dict'
                        nt = dict(bo)
                        for tk in ('q', 'call', 'result'):
                            if tk in bp and bp[tk] != bo.get(tk):
                                return False, orig, f'b4_pt{ti}_{tk}_changed'
                        if 'a' in bp:
                            if not isinstance(bp['a'], str) or not bp['a'].strip():
                                return False, orig, f'b4_pt{ti}_empty_a'
                            nt['a'] = bp['a']
                        new_pts.append(nt)
                    cand['steps']['prefix_turns'] = new_pts

    # 공통 안전성 검사
    ans = str(cand.get('answer', '')).strip()
    if not ans:
        return False, orig, 'empty_answer'
    ok_a, why_a = _check_text_safety(ans, 'answer')
    if not ok_a:
        return False, orig, why_a

    use_think = bool(orig.get('use_think'))
    th = str(cand.get('think', '')).strip()
    if use_think:
        if not th:
            return False, orig, 'empty_think_when_use_think'
        ok_t, why_t = _check_text_safety(th, 'think')
        if not ok_t:
            return False, orig, why_t
    else:
        if th:
            return False, orig, 'nonempty_think_when_off'

    # b3/b4 steps 내부 텍스트 안전성 검사
    if bucket == 'b3_bridge' and isinstance(cand.get('steps'), list):
        for si, st in enumerate(cand['steps']):
            if isinstance(st, dict) and st.get('think'):
                ok_s, why_s = _check_text_safety(str(st['think']), f'step{si}_think')
                if not ok_s:
                    return False, orig, why_s
    if bucket == 'b4_multiturn' and isinstance(cand.get('steps'), dict):
        for ti, pt in enumerate(cand['steps'].get('prefix_turns') or []):
            ok_p, why_p = _check_text_safety(str(pt.get('a', '')), f'pt{ti}_a')
            if not ok_p:
                return False, orig, why_p

    # a2_math 최종 '답:' 수치 보존 검사
    if bucket == 'a2_math':
        mo = MATH_ANS_RE.search(str(orig.get('answer', '')))
        if mo:
            mn = MATH_ANS_RE.search(ans)
            if not mn:
                return False, orig, 'math_missing_final_ans_label'
            orig_tok = re.sub(r'[,\s]+', '', mo.group(1).strip().rstrip('.'))
            new_tok = re.sub(r'[,\s]+', '', mn.group(1).strip().rstrip('.'))
            if orig_tok != new_tok:
                return False, orig, f'math_ans_changed:{orig_tok}->{new_tok}'

    return True, cand, 'ok'


def cmd_prep(bucket, chunk_size=25, src_base=SRC_BASE, out_base=OUT_BASE):
    src = os.path.join(src_base, f'{bucket}.jsonl')
    out_dir = os.path.join(out_base, bucket)
    os.makedirs(os.path.join(out_dir, 'chunks'), exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'patches'), exist_ok=True)

    rows = _read_jsonl(src)
    chunk_infos = []
    for ci, start in enumerate(range(0, len(rows), chunk_size)):
        part = rows[start:start + chunk_size]
        cname = f'chunk_{ci:04d}.jsonl'
        cp = os.path.join(out_dir, 'chunks', cname)
        with open(cp, 'w', encoding='utf-8') as f:
            for cid, obj in enumerate(part):
                rec = {'_cid': cid, '_src_line': start + cid}
                for k, v in obj.items():
                    if k == 'raw_reasoning':
                        continue
                    rec[k] = v
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        chunk_infos.append({'chunk': cname, 'n': len(part), 'bytes': os.path.getsize(cp)})

    meta = {
        'bucket': bucket,
        'src': src,
        'out_dir': out_dir,
        'total_rows': len(rows),
        'chunk_size': chunk_size,
        'n_chunks': len(chunk_infos),
        'max_bytes': max((c['bytes'] for c in chunk_infos), default=0),
        'chunks': chunk_infos,
    }
    with open(os.path.join(out_dir, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"V6_PREP_OK | {bucket} | total={len(rows)} chunks={len(chunk_infos)} max_bytes={meta['max_bytes']} -> {out_dir}")
    return meta


def cmd_merge(bucket, src_base=SRC_BASE, out_base=OUT_BASE):
    src = os.path.join(src_base, f'{bucket}.jsonl')
    work_dir = os.path.join(out_base, bucket)
    orig_rows = _read_jsonl(src)
    chunk_paths = sorted(glob.glob(os.path.join(work_dir, 'chunks', 'chunk_*.jsonl')))
    if not chunk_paths:
        raise FileNotFoundError(f'청크 없음: {work_dir}/chunks')

    clean_rows, drop_rows, diff_rows, warn_rows = [], [], [], []
    counts = collections.Counter()
    drop_reasons = collections.Counter()
    fix_reasons = collections.Counter()

    for cp in chunk_paths:
        cname = os.path.basename(cp)
        pp = os.path.join(work_dir, 'patches', cname.replace('chunk_', 'patch_'))
        chunk_rows = {int(o['_cid']): o for o in _read_jsonl(cp)}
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

        for cid in sorted(chunk_rows.keys()):
            sline = int(chunk_rows[cid]['_src_line'])
            orig = orig_rows[sline]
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
                ok, cand, why = _apply_and_validate(bucket, orig, p.get('patch'))
                if ok:
                    counts['fix_ok'] += 1
                    fix_reasons[rsn or 'unspecified'] += 1
                    clean_rows.append(cand)
                    diff_rows.append({
                        '_chunk': cname, '_cid': cid, '_src_line': sline, 'reason': rsn,
                        'before': {k: v for k, v in orig.items() if k != 'raw_reasoning'},
                        'after': {k: v for k, v in cand.items() if k != 'raw_reasoning'},
                    })
                else:
                    counts['fix_fallback'] += 1
                    clean_rows.append(orig)
                    warn_rows.append({'chunk': cname, '_cid': cid, '_src_line': sline, 'error': f'fix_safety_fail:{why}', 'reason': rsn})
            else:
                counts['bad_action_fallback'] += 1
                clean_rows.append(orig)
                warn_rows.append({'chunk': cname, '_cid': cid, '_src_line': sline, 'error': f'bad_action:{act}'})

    _write_jsonl(os.path.join(work_dir, 'clean.jsonl'), clean_rows)
    _write_jsonl(os.path.join(work_dir, 'dropped.jsonl'), drop_rows)
    _write_jsonl(os.path.join(work_dir, 'fixed_diffs.jsonl'), diff_rows)
    _write_jsonl(os.path.join(work_dir, 'merge_warnings.jsonl'), warn_rows)

    summary = {
        'bucket': bucket,
        'work_dir': work_dir,
        **{k: counts[k] for k in ('total', 'keep', 'fix_ok', 'fix_fallback', 'drop', 'missing_patch', 'bad_action_fallback')},
        'clean_out': len(clean_rows),
        'top_fix_reasons': fix_reasons.most_common(5),
        'top_drop_reasons': drop_reasons.most_common(5),
    }
    with open(os.path.join(work_dir, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(
        f"V6_MERGE_OK | {bucket} | total={summary['total']} keep={summary['keep']} "
        f"fix_ok={summary['fix_ok']} fb={summary['fix_fallback']} drop={summary['drop']} "
        f"missing={summary['missing_patch']} clean_out={summary['clean_out']}"
    )
    return summary


def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        src_b = os.path.join(tmp, 'src')
        out_b = os.path.join(tmp, 'out')
        os.makedirs(src_b)
        # a2_math
        m_rows = [
            {'bucket': 'a2_math', 'src_key': 'm1', 'use_think': True, 'raw_reasoning': 'keep_me', 'question': '2+3?', 'think': '2+3=5이다.', 'answer': '다 더하면 5다.\n답: 5'},
            {'bucket': 'a2_math', 'src_key': 'm2', 'use_think': True, 'raw_reasoning': 'keep_me2', 'question': '1+1?', 'think': '1+1=2이다.', 'answer': '2다.\n답: 2'},
            {'bucket': 'a2_math', 'src_key': 'm3', 'use_think': False, 'raw_reasoning': '', 'question': 'hi', 'think': '', 'answer': '안녕'},
        ]
        _write_jsonl(os.path.join(src_b, 'a2_math.jsonl'), m_rows)
        cmd_prep('a2_math', chunk_size=10, src_base=src_b, out_base=out_b)
        ch0 = _read_jsonl(os.path.join(out_b, 'a2_math', 'chunks', 'chunk_0000.jsonl'))
        assert 'raw_reasoning' not in ch0[0]
        _write_jsonl(os.path.join(out_b, 'a2_math', 'patches', 'patch_0000.jsonl'), [
            {'_cid': 0, 'action': 'FIX', 'patch': {'answer': '다 더하면 5입니다.\n답: 5'}, 'reason': '존댓말'},
            {'_cid': 1, 'action': 'FIX', 'patch': {'answer': '3입니다.\n답: 3'}, 'reason': '잘못된 수정'},
            {'_cid': 2, 'action': 'FIX', 'patch': {'think': '몰래넣기', 'answer': '안녕하세요.'}, 'reason': 'off인데 think 넣음'},
        ])
        sm = cmd_merge('a2_math', src_base=src_b, out_base=out_b)
        assert sm['fix_ok'] == 1 and sm['fix_fallback'] == 2, sm
        cl = _read_jsonl(os.path.join(out_b, 'a2_math', 'clean.jsonl'))
        assert cl[0]['raw_reasoning'] == 'keep_me' and cl[0]['answer'].startswith('다 더하면 5입니다.')

        # b3_bridge
        b3_rows = [{
            'bucket': 'b3_bridge', 'src_key': 'b1', 'use_think': True, 'raw_reasoning': 'rr', 'question': 'q', 'think': 't',
            'answer': '답이다.', 'steps': [{'call': 'search A', 'result': 'RES1', 'think': 'st1'}],
        }]
        _write_jsonl(os.path.join(src_b, 'b3_bridge.jsonl'), b3_rows)
        cmd_prep('b3_bridge', chunk_size=10, src_base=src_b, out_base=out_b)
        _write_jsonl(os.path.join(out_b, 'b3_bridge', 'patches', 'patch_0000.jsonl'), [
            {'_cid': 0, 'action': 'FIX', 'patch': {'answer': '답입니다.', 'steps': [{'call': 'search B', 'result': 'TAMPER', 'think': 'st1'}]}},
        ])
        sm3 = cmd_merge('b3_bridge', src_base=src_b, out_base=out_b)
        assert sm3['fix_fallback'] == 1, sm3

        # b4_multiturn
        b4_rows = [{
            'bucket': 'b4_multiturn', 'src_key': 't1', 'use_think': True, 'raw_reasoning': 'rr', 'question': 'q2', 'think': 't',
            'answer': '답이다.', 'steps': {'prefix_turns': [{'q': 'q1', 'call': 'search X', 'result': 'R', 'a': '전턴이다.'}], 'last_result': 'LR'},
        }]
        _write_jsonl(os.path.join(src_b, 'b4_multiturn.jsonl'), b4_rows)
        cmd_prep('b4_multiturn', chunk_size=10, src_base=src_b, out_base=out_b)
        _write_jsonl(os.path.join(out_b, 'b4_multiturn', 'patches', 'patch_0000.jsonl'), [
            {'_cid': 0, 'action': 'FIX', 'patch': {'answer': '답입니다.', 'steps': {'prefix_turns': [{'q': 'q1', 'call': 'search X', 'result': 'R', 'a': '전턴입니다.'}], 'last_result': 'LR'}}},
        ])
        sm4 = cmd_merge('b4_multiturn', src_base=src_b, out_base=out_b)
        assert sm4['fix_ok'] == 1, sm4
    print('V6_PROCESS_CLEAN_KIT_SELF_TEST_OK')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--self-test', action='store_true')
    sub = ap.add_subparsers(dest='cmd')
    p_prep = sub.add_parser('prep')
    p_prep.add_argument('--bucket', required=True)
    p_prep.add_argument('--chunk-size', type=int, default=25)
    p_merge = sub.add_parser('merge')
    p_merge.add_argument('--bucket', required=True)
    a = ap.parse_args()
    if a.self_test:
        self_test()
    elif a.cmd == 'prep':
        targets = BUCKETS if a.bucket == 'all' else (a.bucket,)
        for b in targets:
            cmd_prep(b, a.chunk_size)
    elif a.cmd == 'merge':
        cmd_merge(a.bucket)
    else:
        ap.print_help()


if __name__ == '__main__':
    main()
