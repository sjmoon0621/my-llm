"""exam 후처리 키트: (1) 정답 의심 101건 분리·보관 + (2) DROP 464건 재심사 청크 분할/안전 병합.

원본 `data/sft/v5_1/exam.jsonl`, `clean.jsonl`, `dropped.jsonl`, `suspect_answers.jsonl`은 절대 수정하지 않는다.

    .venv/bin/python src/sft/exam_post_kit.py --self-test
    .venv/bin/python src/sft/exam_post_kit.py split-suspects --work-dir data/sft/v5_2_helium/full/exam
    .venv/bin/python src/sft/exam_post_kit.py prep-rereview --work-dir data/sft/v5_2_helium/full/exam --chunk-size 10
    .venv/bin/python src/sft/exam_post_kit.py merge-rereview --work-dir data/sft/v5_2_helium/full/exam
"""
import argparse
import collections
import glob
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from sft.helium_clean_kit import _apply_patch, _validate_row  # noqa: E402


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


def cmd_split_suspects(work_dir):
    clean_rows = _read_jsonl(os.path.join(work_dir, 'clean.jsonl'))
    chunk_paths = sorted(glob.glob(os.path.join(work_dir, 'chunks', 'chunk_*.jsonl')))
    if not chunk_paths:
        raise FileNotFoundError(f'청크 파일 없음: {work_dir}/chunks')

    replayed = []
    for cp in chunk_paths:
        cname = os.path.basename(cp)
        pp = os.path.join(work_dir, 'patches', cname.replace('chunk_', 'patch_'))
        orig_by_cid = {int(o['_cid']): o for o in _read_jsonl(cp)}
        patch_by_cid = {int(p['_cid']): p for p in _read_jsonl(pp)} if os.path.isfile(pp) else {}
        for cid in sorted(orig_by_cid.keys()):
            raw = orig_by_cid[cid]
            sline = raw.get('_src_line')
            orig = {k: v for k, v in raw.items() if k not in ('_cid', '_src_line')}
            p = patch_by_cid.get(cid)
            if p is None:
                replayed.append((cname, cid, sline, 'MISSING', False, '', orig))
                continue
            act = str(p.get('action', '')).upper()
            flag = bool(p.get('flag_suspect_answer'))
            rsn = str(p.get('reason', '')).strip()
            if act == 'DROP':
                continue
            if act == 'KEEP':
                row = orig
            elif act == 'FIX':
                cand = _apply_patch(orig, p.get('patch'))
                ok, _ = _validate_row(orig, cand)
                row = cand if ok else orig
            else:
                row = orig
            replayed.append((cname, cid, sline, act, flag, rsn, row))

    assert len(replayed) == len(clean_rows), f'재현 행 수 불일치: {len(replayed)} != {len(clean_rows)}'

    clean_no_suspect = []
    excluded = []
    for idx, (cname, cid, sline, act, flag, rsn, row) in enumerate(replayed):
        assert row == clean_rows[idx], f'idx={idx} ({cname} cid={cid}) clean.jsonl 불일치'
        if flag:
            excluded.append({
                'stage': 'batch2_pass1',
                '_chunk': cname,
                '_cid': cid,
                '_src_line': sline,
                'key': row.get('key'),
                'test': row.get('test'),
                'action': act,
                'reason': rsn,
                'row': row,
            })
        else:
            clean_no_suspect.append(row)

    _write_jsonl(os.path.join(work_dir, 'clean_no_suspect.jsonl'), clean_no_suspect)
    _write_jsonl(os.path.join(work_dir, 'excluded_suspect_answers.jsonl'), excluded)
    summary = {
        'work_dir': work_dir,
        'clean_in': len(clean_rows),
        'excluded_suspect_pass1': len(excluded),
        'clean_no_suspect': len(clean_no_suspect),
    }
    _write_jsonl(os.path.join(work_dir, 'split_suspects_summary.jsonl'), [summary])
    print(
        f"SPLIT_SUSPECTS_OK | clean_in={len(clean_rows)} "
        f"excluded={len(excluded)} clean_no_suspect={len(clean_no_suspect)}"
    )
    return summary


def cmd_prep_rereview(work_dir, chunk_size=10):
    drops = _read_jsonl(os.path.join(work_dir, 'dropped.jsonl'))
    rr_dir = os.path.join(work_dir, 'rereview')
    os.makedirs(os.path.join(rr_dir, 'chunks'), exist_ok=True)
    os.makedirs(os.path.join(rr_dir, 'patches'), exist_ok=True)

    chunk_infos = []
    for ci, start in enumerate(range(0, len(drops), chunk_size)):
        part = drops[start:start + chunk_size]
        cname = f'chunk_{ci:04d}.jsonl'
        cp = os.path.join(rr_dir, 'chunks', cname)
        with open(cp, 'w', encoding='utf-8') as f:
            for cid, d in enumerate(part):
                rec = {
                    '_cid': cid,
                    '_orig_chunk': d.get('_chunk'),
                    '_orig_cid': d.get('_cid'),
                    '_src_line': d.get('_src_line'),
                    '_orig_drop_reason': d.get('reason', ''),
                }
                rec.update(d['row'])
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        chunk_infos.append({'chunk': cname, 'n': len(part), 'bytes': os.path.getsize(cp)})

    meta = {
        'work_dir': work_dir,
        'src': os.path.join(work_dir, 'dropped.jsonl'),
        'total_rows': len(drops),
        'chunk_size': chunk_size,
        'n_chunks': len(chunk_infos),
        'chunks': chunk_infos,
    }
    with open(os.path.join(rr_dir, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"PREP_REREVIEW_OK | total={len(drops)} chunks={len(chunk_infos)} -> {rr_dir}")
    return meta


def _validate_exam_turns(orig, cand):
    ok, why = _validate_row(orig, cand)
    if not ok:
        return False, why
    bt = orig.get('turns', [])
    at = cand.get('turns', [])
    if len(bt) != len(at):
        return False, f'turns_len:{len(bt)}->{len(at)}'
    for i, (b, a) in enumerate(zip(bt, at)):
        if str(b.get('q', '')) != str(a.get('q', '')):
            return False, f't{i+1}_q_changed'
        if set(b.keys()) != set(a.keys()):
            return False, f't{i+1}_keys_changed'
    return True, 'ok'


def cmd_merge_rereview(work_dir):
    clean_no_suspect = _read_jsonl(os.path.join(work_dir, 'clean_no_suspect.jsonl'))
    excl_all = _read_jsonl(os.path.join(work_dir, 'excluded_suspect_answers.jsonl'))
    # 재실행 안전성: 이전 drop_rereview 항목을 중복 추가하지 않도록 batch2_pass1만 남긴 뒤 다시 누적
    excl_pass1 = [e for e in excl_all if e.get('stage') == 'batch2_pass1']
    dropped_in = _read_jsonl(os.path.join(work_dir, 'dropped.jsonl'))

    rr_dir = os.path.join(work_dir, 'rereview')
    chunk_paths = sorted(glob.glob(os.path.join(rr_dir, 'chunks', 'chunk_*.jsonl')))
    if not chunk_paths:
        raise FileNotFoundError(f'재심사 청크 없음: {rr_dir}/chunks')

    rescued_rows = []
    newly_excluded = []
    dropped_final = []
    diff_rows = []
    warn_rows = []
    counts = collections.Counter()
    drop_reasons = collections.Counter()

    meta_keys = ('_cid', '_orig_chunk', '_orig_cid', '_src_line', '_orig_drop_reason')

    for cp in chunk_paths:
        cname = os.path.basename(cp)
        pp = os.path.join(rr_dir, 'patches', cname.replace('chunk_', 'patch_'))
        orig_by_cid = {int(o['_cid']): o for o in _read_jsonl(cp)}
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
            orig = {k: v for k, v in raw.items() if k not in meta_keys}
            counts['total'] += 1
            p = patch_by_cid.get(cid)
            if p is None:
                counts['missing_patch'] += 1
                dropped_final.append({
                    '_chunk': cname, '_cid': cid,
                    '_orig_chunk': raw.get('_orig_chunk'), '_orig_cid': raw.get('_orig_cid'),
                    '_src_line': raw.get('_src_line'), 'reason': 'missing_patch_kept_drop',
                    'row': orig,
                })
                warn_rows.append({'chunk': cname, '_cid': cid, 'error': 'missing_patch_kept_drop'})
                continue

            act = str(p.get('action', '')).upper()
            flag = bool(p.get('flag_suspect_answer'))
            rsn = str(p.get('reason', '')).strip()

            if act == 'DROP':
                counts['drop_confirmed'] += 1
                drop_reasons[rsn or 'unspecified'] += 1
                dropped_final.append({
                    '_chunk': cname, '_cid': cid,
                    '_orig_chunk': raw.get('_orig_chunk'), '_orig_cid': raw.get('_orig_cid'),
                    '_src_line': raw.get('_src_line'),
                    '_orig_drop_reason': raw.get('_orig_drop_reason', ''),
                    'reason': rsn, 'row': orig,
                })
                continue

            if act == 'KEEP':
                row = orig
                counts['rescued_keep'] += 1
            elif act == 'FIX':
                cand = _apply_patch(orig, p.get('patch'))
                ok, why = _validate_exam_turns(orig, cand)
                if ok:
                    row = cand
                    counts['rescued_fix_ok'] += 1
                    diff_rows.append({
                        '_chunk': cname, '_cid': cid, '_src_line': raw.get('_src_line'),
                        '_orig_drop_reason': raw.get('_orig_drop_reason', ''),
                        'reason': rsn, 'flag_suspect_answer': flag,
                        'before': orig, 'after': cand,
                    })
                else:
                    row = orig
                    counts['rescued_fix_fallback'] += 1
                    warn_rows.append({
                        'chunk': cname, '_cid': cid, '_src_line': raw.get('_src_line'),
                        'error': f'fix_safety_fail:{why}', 'reason': rsn,
                    })
            else:
                counts['bad_action_fallback'] += 1
                warn_rows.append({'chunk': cname, '_cid': cid, 'error': f'bad_action:{act}'})
                dropped_final.append({
                    '_chunk': cname, '_cid': cid, '_src_line': raw.get('_src_line'),
                    'reason': f'bad_action:{act}', 'row': orig,
                })
                continue

            if flag:
                counts['rescued_to_suspect'] += 1
                newly_excluded.append({
                    'stage': 'drop_rereview',
                    '_chunk': cname,
                    '_cid': cid,
                    '_orig_chunk': raw.get('_orig_chunk'),
                    '_orig_cid': raw.get('_orig_cid'),
                    '_src_line': raw.get('_src_line'),
                    '_orig_drop_reason': raw.get('_orig_drop_reason', ''),
                    'key': row.get('key'),
                    'test': row.get('test'),
                    'action': act,
                    'reason': rsn,
                    'row': row,
                })
            else:
                counts['rescued_to_clean'] += 1
                rescued_rows.append(row)

    clean_final = clean_no_suspect + rescued_rows
    excl_final = excl_pass1 + newly_excluded
    expected_total = len(clean_no_suspect) + len(excl_pass1) + len(dropped_in)
    assert len(clean_final) + len(excl_final) + len(dropped_final) == expected_total, (
        len(clean_final), len(excl_final), len(dropped_final), expected_total
    )

    _write_jsonl(os.path.join(work_dir, 'clean_final.jsonl'), clean_final)
    _write_jsonl(os.path.join(work_dir, 'excluded_suspect_answers.jsonl'), excl_final)
    _write_jsonl(os.path.join(work_dir, 'dropped_final.jsonl'), dropped_final)
    _write_jsonl(os.path.join(rr_dir, 'fixed_diffs.jsonl'), diff_rows)
    _write_jsonl(os.path.join(rr_dir, 'merge_warnings.jsonl'), warn_rows)

    summary = {
        'work_dir': work_dir,
        'rereview_total': counts['total'],
        'drop_confirmed': counts['drop_confirmed'],
        'rescued_keep': counts['rescued_keep'],
        'rescued_fix_ok': counts['rescued_fix_ok'],
        'rescued_fix_fallback': counts['rescued_fix_fallback'],
        'rescued_to_clean': counts['rescued_to_clean'],
        'rescued_to_suspect': counts['rescued_to_suspect'],
        'missing_patch': counts['missing_patch'],
        'bad_action_fallback': counts['bad_action_fallback'],
        'clean_no_suspect': len(clean_no_suspect),
        'excluded_pass1': len(excl_pass1),
        'clean_final': len(clean_final),
        'excluded_final': len(excl_final),
        'dropped_final': len(dropped_final),
        'grand_total_check': len(clean_final) + len(excl_final) + len(dropped_final),
        'top_drop_reasons': drop_reasons.most_common(5),
    }
    with open(os.path.join(rr_dir, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(
        f"MERGE_REREVIEW_OK | rr={summary['rereview_total']} drop_confirmed={summary['drop_confirmed']} "
        f"rescued_clean={summary['rescued_to_clean']} rescued_suspect={summary['rescued_to_suspect']} "
        f"fix_ok={summary['rescued_fix_ok']} fb={summary['rescued_fix_fallback']} missing={summary['missing_patch']} | "
        f"FINAL clean={summary['clean_final']} excl={summary['excluded_final']} drop={summary['dropped_final']} sum={summary['grand_total_check']}"
    )
    return summary


def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, 'chunks'))
        os.makedirs(os.path.join(tmp, 'patches'))
        rows = [
            {'_cid': 0, '_src_line': 0, 'key': 'k1', 'test': 't', 'turns': [{'q': 'q1', 'a': 'a1입니다.'}]},
            {'_cid': 1, '_src_line': 1, 'key': 'k2', 'test': 't', 'turns': [{'q': 'q2', 'a': 'a2입니다.'}]},
            {'_cid': 2, '_src_line': 2, 'key': 'k3', 'test': 't', 'turns': [{'q': 'q3', 'a': 'a3입니다.'}]},
            {'_cid': 3, '_src_line': 3, 'key': 'k4', 'test': 't', 'turns': [{'q': 'q4', 'a': 'a4입니다.'}]},
            {'_cid': 4, '_src_line': 4, 'key': 'k5', 'test': 't', 'turns': [{'q': 'q5', 'a': 'a5입니다.'}]},
        ]
        _write_jsonl(os.path.join(tmp, 'chunks', 'chunk_0000.jsonl'), rows)
        patches = [
            {'_cid': 0, 'action': 'KEEP'},
            {'_cid': 1, 'action': 'KEEP', 'flag_suspect_answer': True, 'reason': '정답 의심: 테스트'},
            {'_cid': 2, 'action': 'DROP', 'reason': '표 누락'},
            {'_cid': 3, 'action': 'DROP', 'reason': '과잉 드롭'},
            {'_cid': 4, 'action': 'DROP', 'reason': '드롭되었으나 정답 의심'},
        ]
        _write_jsonl(os.path.join(tmp, 'patches', 'patch_0000.jsonl'), patches)
        _write_jsonl(os.path.join(tmp, 'clean.jsonl'), [
            {k: v for k, v in r.items() if k not in ('_cid', '_src_line')} for r in rows[:2]
        ])
        _write_jsonl(os.path.join(tmp, 'dropped.jsonl'), [
            {'_chunk': 'chunk_0000.jsonl', '_cid': r['_cid'], '_src_line': r['_src_line'], 'reason': 'r',
             'row': {k: v for k, v in r.items() if k not in ('_cid', '_src_line')}}
            for r in rows[2:]
        ])
        st1 = cmd_split_suspects(tmp)
        assert st1['excluded_suspect_pass1'] == 1 and st1['clean_no_suspect'] == 1
        meta = cmd_prep_rereview(tmp, chunk_size=2)
        assert meta['n_chunks'] == 2
        _write_jsonl(os.path.join(tmp, 'rereview', 'patches', 'patch_0000.jsonl'), [
            {'_cid': 0, 'action': 'DROP', 'reason': '표 누락 확정'},
            {'_cid': 1, 'action': 'FIX', 'patch': {'turns': [{'q': 'q4', 'a': '수정된 a4입니다.'}]}, 'reason': '살림'},
        ])
        _write_jsonl(os.path.join(tmp, 'rereview', 'patches', 'patch_0001.jsonl'), [
            {'_cid': 0, 'action': 'KEEP', 'flag_suspect_answer': True, 'reason': '정답 의심: 재심사'},
        ])
        st2 = cmd_merge_rereview(tmp)
        assert st2['clean_final'] == 2 and st2['excluded_final'] == 2 and st2['dropped_final'] == 1 and st2['grand_total_check'] == 5, st2
    print('EXAM_POST_KIT_SELF_TEST_OK')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--self-test', action='store_true')
    sub = ap.add_subparsers(dest='cmd')
    p_sp = sub.add_parser('split-suspects')
    p_sp.add_argument('--work-dir', required=True)
    p_pr = sub.add_parser('prep-rereview')
    p_pr.add_argument('--work-dir', required=True)
    p_pr.add_argument('--chunk-size', type=int, default=10)
    p_mr = sub.add_parser('merge-rereview')
    p_mr.add_argument('--work-dir', required=True)
    a = ap.parse_args()
    if a.self_test:
        self_test()
    elif a.cmd == 'split-suspects':
        cmd_split_suspects(a.work_dir)
    elif a.cmd == 'prep-rereview':
        cmd_prep_rereview(a.work_dir, a.chunk_size)
    elif a.cmd == 'merge-rereview':
        cmd_merge_rereview(a.work_dir)
    else:
        ap.print_help()


if __name__ == '__main__':
    main()
