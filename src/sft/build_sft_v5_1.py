"""SFT v5.1 클린 조립·누수 검사·LFM2 기준 비중 감사 스크립트 (data/sft/v5 → data/sft/v5_1).

    # 드라이런: 현재 있는 파일만으로 조립 미리보기 + 예상 비중표 + 실존 subset build() 검증
    .venv/bin/python src/sft/build_sft_v5_1.py --dry-run

    # 정식 조립 (모든 생성물 완료 후 data/sft/v5_1/ 생성 및 auto/forced 전수 검증)
    .venv/bin/python -u src/sft/build_sft_v5_1.py --seed 42

구성 규칙 (--seed 42 결정적):
  1. data/sft/v5/ 기존 17개 파일 무변경 복사:
     arith, chat, exam, facts, identity, multi2, rag, read, search2, search_c,
     solve, system, tool, tools2, v5_ifeval, v5_mcqa_boolq, v5_rag_dec
  2. multiturn.jsonl → multiturn_clean.jsonl: 가짜 이어붙이기 4,594건 제거, source=='followup-fixed' (198건)만 보존
  3. pairs.jsonl → pairs_slim.jsonl: 10,000 → 4,000건 축소 (Luna 정제 rm 3,000 + sft 1,000)
  4. aihub_multiturn_rag.jsonl → v5_1_aihub_mtrag.jsonl:
     load_eval_exclusions() 누수 제목/질문 제외 후 010 전부 + 011 전부 + 009 최대 5,000건(human 우선)
  5. ergo_daily_chat.jsonl → v5_1_ergo_chat.jsonl (10,000건)
  6. ergo_edit_sum.jsonl   → v5_1_ergo_edit.jsonl (4,500건)
  7. ergo_tools_v5.jsonl   → v5_1_ergo_tools.jsonl (3,500건)
"""
import argparse
import collections
import json
import os
import random
import re
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'src', 'distill'))

from bpe import BPE  # noqa: E402
from hms_pool import load_eval_exclusions  # noqa: E402
from train_sft import IGNORE, build  # noqa: E402

V5_DIR = os.path.join(ROOT, 'data', 'sft', 'v5')
GEN_DIR = os.path.join(ROOT, 'data', 'sft_v5')
OUT_DIR = os.path.join(ROOT, 'data', 'sft', 'v5_1')
TOKENIZER = os.path.join(ROOT, 'data', 'tokenizer', 'bpe_v6_32k.json')

UNCHANGED_FILES = [
    'arith.jsonl', 'chat.jsonl', 'exam.jsonl', 'facts.jsonl', 'identity.jsonl',
    'multi2.jsonl', 'rag.jsonl', 'read.jsonl', 'search2.jsonl', 'search_c.jsonl',
    'solve.jsonl', 'system.jsonl', 'tool.jsonl', 'tools2.jsonl',
    'v5_ifeval.jsonl', 'v5_mcqa_boolq.jsonl', 'v5_rag_dec.jsonl',
]

NEW_FILES = {
    'v5_ifeval.jsonl', 'v5_mcqa_boolq.jsonl', 'v5_rag_dec.jsonl',
    'v5_1_aihub_mtrag.jsonl', 'v5_1_ergo_chat.jsonl', 'v5_1_ergo_edit.jsonl', 'v5_1_ergo_tools.jsonl',
}

CAT_ORDER = ['일반/채팅', '지시/IF', 'RAG/독해', '요약/편집', '비검색도구', '수학/추론/시험']


def norm_q(s):
    return re.sub(r'\s+', '', (s or '').strip())


def load_jsonl(path):
    rows = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def row_questions(r):
    if 'turns' in r:
        return [t.get('q', '') for t in r['turns']]
    if 'q' in r:
        return [r['q']]
    return [r.get('question', '')]


def row_titles(r):
    out = []
    res_list = [t.get('result', '') for t in r.get('turns', []) if 'result' in t]
    if 'result' in r:
        res_list.append(r['result'])
    for res in res_list:
        m = re.match(r'《([^》]+)》', str(res))
        if m:
            out.append(m.group(1).strip())
    return out


def row_answer_chars(r):
    if 'turns' in r:
        return sum(len(str(t.get('a', t.get('answer', '')))) for t in r['turns'])
    return len(str(r.get('a', r.get('answer', ''))))


def classify_row(fname, r):
    src = str(r.get('source', ''))
    if fname in ('chat.jsonl', 'pairs_slim.jsonl', 'multi2.jsonl', 'multiturn_clean.jsonl', 'identity.jsonl', 'v5_1_ergo_chat.jsonl'):
        return '일반/채팅'
    if fname in ('system.jsonl', 'v5_ifeval.jsonl'):
        return '지시/IF'
    if fname in ('read.jsonl', 'rag.jsonl', 'search2.jsonl', 'search_c.jsonl', 'v5_rag_dec.jsonl', 'v5_1_aihub_mtrag.jsonl'):
        return 'RAG/독해'
    if fname == 'v5_1_ergo_edit.jsonl':
        return '요약/편집'
    if fname in ('tools2.jsonl', 'v5_1_ergo_tools.jsonl'):
        return '비검색도구'
    if fname == 'tool.jsonl':
        return 'RAG/독해' if src == 'tool-search' else '비검색도구'
    if fname in ('exam.jsonl', 'v5_mcqa_boolq.jsonl', 'solve.jsonl', 'arith.jsonl', 'facts.jsonl'):
        return '수학/추론/시험'
    return '기타'


def has_leak(r, excl_titles, excl_qs_norm):
    if any(t in excl_titles for t in row_titles(r)):
        return True
    if any(norm_q(q) in excl_qs_norm and len(norm_q(q)) >= 8 for q in row_questions(r)):
        return True
    return False


def build_multiturn_clean():
    rows = load_jsonl(os.path.join(V5_DIR, 'multiturn.jsonl'))
    return [r for r in rows if r.get('source') == 'followup-fixed']


def build_pairs_slim(rng):
    rows = load_jsonl(os.path.join(V5_DIR, 'pairs.jsonl'))
    rm = [r for r in rows if r.get('source') == 'rm']
    sft = [r for r in rows if r.get('source') == 'sft']
    rng.shuffle(rm)
    rng.shuffle(sft)
    out = rm[:3000] + sft[:1000]
    rng.shuffle(out)
    return out


def build_aihub_balanced(rng, excl_titles, excl_qs_norm):
    path = os.path.join(GEN_DIR, 'aihub_multiturn_rag.jsonl')
    rows = load_jsonl(path)
    filtered = []
    dropped_leak = 0
    for r in rows:
        if has_leak(r, excl_titles, excl_qs_norm):
            dropped_leak += 1
            continue
        filtered.append(r)

    r010 = [r for r in filtered if r.get('source') == 'aihub_010_mtrag']
    r011 = [r for r in filtered if r.get('source') == 'aihub_011_mtrag']
    r009 = [r for r in filtered if r.get('source') == 'aihub_009_mtrag']
    r009_h = [r for r in r009 if r.get('origin') == 'human']
    r009_s = [r for r in r009 if r.get('origin') != 'human']
    rng.shuffle(r009_s)
    r009_cap = r009_h + r009_s[:max(0, 5000 - len(r009_h))]
    out = r009_cap + r010 + r011
    return out, dropped_leak


def filter_ergo_file(path, excl_titles, excl_qs_norm):
    rows = load_jsonl(path)
    out = []
    dropped = 0
    for r in rows:
        if has_leak(r, excl_titles, excl_qs_norm):
            dropped += 1
            continue
        out.append(r)
    return out, dropped


def verify_and_report(bundles, tok, block=4096, dry_run=False):
    sp_names = {
        'user': '<|user|>', 'assistant': '<|assistant|>', 'system': '<|system|>',
        'tool': '<|tool|>', 'result': '<|result|>', 'end': '<|end|>',
    }
    special = {k: tok.stoi[v] for k, v in sp_names.items() if v in tok.stoi}
    uid, aid, eot = special['user'], special['assistant'], tok.eot_id

    cat_rows = collections.Counter()
    cat_chars = collections.Counter()
    cat_toks = collections.Counter()
    cat_total_toks = collections.Counter()

    print('\n=== FILE & TRAIN_SFT.BUILD AUDIT ===')
    for fname, rows in bundles.items():
        if not rows:
            continue
        X, Y = build(rows, tok, uid, aid, eot, block, verbose=False, special=special, tool_mode='auto')
        skipped = len(rows) - len(X)
        if fname in NEW_FILES:
            assert skipped == 0, f'{fname}: {skipped}행 block {block} 초과!'
        else:
            assert len(X) > 0, f'{fname}: 사용 가능 행 0'
        # 도구 포함 파일은 forced 모드도 전수 검증
        has_tool = any(r.get('kind') == 'tool' or any('call' in t for t in r.get('turns', [])) for r in rows)
        if has_tool:
            Xf, _ = build(rows, tok, uid, aid, eot, block, verbose=False, special=special, tool_mode='forced')
            assert len(Xf) == len(X), f'{fname} forced count mismatch: {len(Xf)} != {len(X)}'

        f_chars = 0
        f_ltoks = 0
        f_ttoks = 0
        # len(X)와 맞추기 위해 길이 초과 제외되지 않은 행들 기준으로 집계 (또는 간단히 build에 인덱스 유지)
        # 여기서는 skipped==0인 파일은 1:1 매핑, skipped>0인 legacy(exam 등)는 전체 a_chars와 build된 X/Y 합산
        for r in rows:
            cat = classify_row(fname, r)
            ac = row_answer_chars(r)
            cat_rows[cat] += 1
            cat_chars[cat] += ac
            f_chars += ac
        # X, Y 토큰 수는 카테고리별로 정확히 잡기 위해 단일-카테고리 파일은 바로 합산, tool.jsonl만 행별 분리
        if fname != 'tool.jsonl':
            cat_f = classify_row(fname, rows[0])
            for x_arr, y_arr in zip(X, Y):
                lt = int((y_arr != IGNORE).sum())
                tt = int(len(x_arr))
                cat_toks[cat_f] += lt
                cat_total_toks[cat_f] += tt
                f_ltoks += lt
                f_ttoks += tt
        else:
            # tool.jsonl은 4096 초과 0건이라 rows와 X가 1:1 대응
            assert skipped == 0
            for r, x_arr, y_arr in zip(rows, X, Y):
                cat = classify_row(fname, r)
                lt = int((y_arr != IGNORE).sum())
                tt = int(len(x_arr))
                cat_toks[cat] += lt
                cat_total_toks[cat] += tt
                f_ltoks += lt
                f_ttoks += tt

        skip_note = f' (skip>{block}={skipped})' if skipped else ''
        print(f'  {fname:24s} | used={len(X):6,d}/{len(rows):6,d}{skip_note:16s} | a_chars={f_chars:9,d} | learn_tok={f_ltoks:8,d}')

    tot_rows = sum(cat_rows.values())
    tot_chars = sum(cat_chars.values())
    tot_ltoks = sum(cat_toks.values())
    tot_all_toks = sum(cat_total_toks.values())

    print('\n=== LFM2-COMPARABLE CATEGORY DISTRIBUTION (실제 존재 파일 기준) ===')
    print(f'{"카테고리":16s} | {"행 수":>8s} | {"답변 글자":>12s} | {"글자 비중":>8s} | {"학습 토큰":>12s} | {"토큰 비중":>8s}')
    print('-' * 82)
    for c in CAT_ORDER:
        print(f'{c:16s} | {cat_rows[c]:8,d} | {cat_chars[c]:12,d} | {100*cat_chars[c]/max(1,tot_chars):7.1f}% | '
              f'{cat_toks[c]:12,d} | {100*cat_toks[c]/max(1,tot_ltoks):7.1f}%')
    print('-' * 82)
    print(f'{"합계":16s} | {tot_rows:8,d} | {tot_chars:12,d} |   100.0% | {tot_ltoks:12,d} |   100.0%  (총 처리토큰 {tot_all_toks:,})')

    if dry_run:
        # 미완성 파일 목표치(10k/4.5k/3.5k) 기준 예상 최종 비중 계산
        proj_rows = collections.Counter(cat_rows)
        proj_chars = collections.Counter(cat_chars)
        proj_toks = collections.Counter(cat_toks)
        cur_ec = len(bundles.get('v5_1_ergo_chat.jsonl', []))
        if 0 < cur_ec < 10000:
            add_n = 10000 - cur_ec
            proj_rows['일반/채팅'] += add_n
            proj_chars['일반/채팅'] += int(cat_chars['일반/채팅'] * 0 + sum(row_answer_chars(r) for r in bundles['v5_1_ergo_chat.jsonl']) * add_n / cur_ec)
            # ergo_chat 평균 learn_tok/row로 외삽
            Xec, Yec = build(bundles['v5_1_ergo_chat.jsonl'], tok, uid, aid, eot, block, verbose=False, special=special, tool_mode='auto')
            avg_lt = sum(int((y != IGNORE).sum()) for y in Yec) / len(Yec)
            proj_toks['일반/채팅'] += int(avg_lt * add_n)
        if not bundles.get('v5_1_ergo_edit.jsonl'):
            proj_rows['요약/편집'] += 4500
            proj_chars['요약/편집'] += 4500 * 240
            proj_toks['요약/편집'] += 4500 * 110
        if not bundles.get('v5_1_ergo_tools.jsonl'):
            proj_rows['비검색도구'] += 3500
            proj_chars['비검색도구'] += 3500 * 75
            proj_toks['비검색도구'] += 3500 * 42
        pt_tot_c = sum(proj_chars.values())
        pt_tot_t = sum(proj_toks.values())
        print('\n=== PROJECTED FULL SFT v5.1 DISTRIBUTION (목표치 10k/4.5k/3.5k 반영 시) ===')
        print(f'{"카테고리":16s} | {"예상 행":>8s} | {"글자 비중":>8s} | {"토큰 비중":>8s}')
        print('-' * 52)
        for c in CAT_ORDER:
            print(f'{c:16s} | {proj_rows[c]:8,d} | {100*proj_chars[c]/max(1,pt_tot_c):7.1f}% | {100*proj_toks[c]/max(1,pt_tot_t):7.1f}%')
        print('-' * 52)
        print(f'{"합계":16s} | {sum(proj_rows.values()):8,d} |   100.0% |   100.0%  (예상 학습토큰 ~{pt_tot_t:,})')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out-dir', default=OUT_DIR)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args()

    rng = random.Random(a.seed)
    excl_titles, excl_qs = load_eval_exclusions()
    excl_qs_norm = {norm_q(q) for q in excl_qs if len(norm_q(q)) >= 8}
    print(f'[exclusions] titles={len(excl_titles)}, qs={len(excl_qs_norm)}')

    bundles = collections.OrderedDict()
    for fn in UNCHANGED_FILES:
        bundles[fn] = load_jsonl(os.path.join(V5_DIR, fn))
    bundles['multiturn_clean.jsonl'] = build_multiturn_clean()
    bundles['pairs_slim.jsonl'] = build_pairs_slim(rng)

    aihub_rows, aihub_leak = build_aihub_balanced(rng, excl_titles, excl_qs_norm)
    bundles['v5_1_aihub_mtrag.jsonl'] = aihub_rows
    print(f'[aihub_mtrag] kept={len(aihub_rows):,} (eval_leak_dropped={aihub_leak})')

    ergo_targets = [
        ('v5_1_ergo_chat.jsonl', os.path.join(GEN_DIR, 'ergo_daily_chat.jsonl'), 10000),
        ('v5_1_ergo_edit.jsonl', os.path.join(GEN_DIR, 'ergo_edit_sum.jsonl'), 4500),
        ('v5_1_ergo_tools.jsonl', os.path.join(GEN_DIR, 'ergo_tools_v5.jsonl'), 3500),
    ]
    missing_or_partial = []
    for out_fn, src_p, tgt_n in ergo_targets:
        if os.path.isfile(src_p):
            rows, dropped = filter_ergo_file(src_p, excl_titles, excl_qs_norm)
            bundles[out_fn] = rows
            print(f'[{out_fn}] loaded={len(rows):,} / target={tgt_n:,} (eval_leak_dropped={dropped})')
            if len(rows) < tgt_n:
                missing_or_partial.append((out_fn, len(rows), tgt_n))
        else:
            bundles[out_fn] = []
            missing_or_partial.append((out_fn, 0, tgt_n))
            print(f'[{out_fn}] NOT YET GENERATED (target={tgt_n:,})')

    if not a.dry_run and missing_or_partial:
        raise SystemExit(f'아직 미완료 파일 있음 (--dry-run으로 미리보기 가능): {missing_or_partial}')

    # 신규 v5/v5_1 파일 전체 누수 0건 단언
    for fn in NEW_FILES:
        for r in bundles.get(fn, []):
            assert not has_leak(r, excl_titles, excl_qs_norm), f'Leak remaining in {fn}'
    print('New v5/v5_1 eval leakage assertion (0 hits): PASS')

    tok = BPE.load(TOKENIZER)
    verify_and_report(bundles, tok, block=4096, dry_run=a.dry_run)

    if a.dry_run:
        # 미완료 파일이 있는 상태에서 예상 최종 10k/4.5k/3.5k 시뮬레이션 수치도 출력
        if missing_or_partial:
            print('\n[dry-run note] 현재 존재하는 실 파일만으로 verify_and_report 통과 확인 완료.')
        return

    if os.path.exists(a.out_dir):
        if not a.overwrite:
            raise SystemExit(f'출력 폴더가 이미 존재합니다 (--overwrite 필요): {a.out_dir}')
        shutil.rmtree(a.out_dir)
    os.makedirs(a.out_dir, exist_ok=True)

    for fn, rows in bundles.items():
        if fn in UNCHANGED_FILES:
            shutil.copy2(os.path.join(V5_DIR, fn), os.path.join(a.out_dir, fn))
        else:
            write_jsonl(os.path.join(a.out_dir, fn), rows)

    print(f'\nSFT v5.1 조립 완료: {a.out_dir} ({len(bundles)}개 파일, 총 {sum(len(v) for v in bundles.values()):,}행)')


if __name__ == '__main__':
    main()
