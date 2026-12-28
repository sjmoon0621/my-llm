"""Batch 1 말투 통일(기준 A: 항상 존댓말, 예외 유지) 후보 추출·안전 병합·감사 키트.

원본 `data/sft/v5_1/` 및 기존 `clean.jsonl`은 절대 덮어쓰지 않고 `clean_tone.jsonl`을 새로 만든다.

    .venv/bin/python src/sft/tone_unify_kit.py --self-test
    .venv/bin/python src/sft/tone_unify_kit.py prep --work-dir data/sft/v5_2_helium/full/pairs_slim --chunk-size 40
    .venv/bin/python src/sft/tone_unify_kit.py merge --work-dir data/sft/v5_2_helium/full/v5_1_ergo_edit --fix-ergo-src-key
    .venv/bin/python src/sft/tone_unify_kit.py audit --base-dir data/sft/v5_2_helium/full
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
from sft.helium_clean_kit import _apply_patch, _validate_row  # noqa: E402

POLITE_END_RE = re.compile(
    r'(?:요|니다|니까|세요|십시오|시죠|게요|래요|네요|군요|거든요|잖아요|랍니다|드립니다|입니다|습니다|ㅂ니다|까요|나요|어요|아요|예요|이에요|해요|돼요|죠)[.!?\"\'”’)\]]*$'
)
DA_END_RE = re.compile(
    r'(?<!니)(?<!습니)(?<!입니)(?<!랍니)(?<!드립니)'
    r'(?:다|한다|된다|있다|없다|이다|않는다|못한다|같다|싶다|왔다|갔다|했다|됐다|였다|었다|았다|겠다|는다|ㄴ다)[.!?\"\'”’)\]]*$'
)
BANMAL_END_RE = re.compile(
    r'(?:어|아|여|야|지|네|군|구나|거든|잖아|래|게|해|돼|줘|봐|마|냐|니|까|나|라|자|'
    r'워|켜|쳐|펴|려|져|셔|혀|겨|뎌|며|벼|서|써|떠|꺼|퍼|커|터|허|때)[.!?\"\'”’)\]]*$'
)

NUM_RE = re.compile(r'\d+(?:[.,:/~-]\d+)*')
LATIN_RE = re.compile(r'[A-Za-z][A-Za-z0-9_+.-]*')
BRACKET_ENTITY_RE = re.compile(r'[《『「]([^》』」]{1,60})[》』」]')
LIST_LINE_RE = re.compile(r'^\s*(?:\d+\.|-|\*|•)\s+')
KO_TOKEN_RE = re.compile(r'[가-힣]{2,}')
PARTICLE_STRIP_RE = re.compile(
    r'(?:으로부터|에서부터|에게는|한테는|에서는|으로는|이라도|이나마|까지도|조차도|'
    r'에서|으로|에게|한테|께|부터|까지|처럼|보다|라고|이라고|이란|란|에는|에도|'
    r'이야|야|랑|이랑|은|는|이|가|을|를|의|에|로|와|과|도|만)$'
)
STOP_KO = frozenset({
    '어떤', '무엇', '무슨', '얼마', '어디', '언제', '누구', '왜', '어떻게', '어째서',
    '알려', '설명', '정리', '비교', '아래', '다음', '경우', '방법', '위해', '통해',
    '대한', '있는', '없는', '하는', '되는', '그리고', '하지만', '또한', '또는',
    '많이', '자주', '가장', '매우', '정말', '조금', '먼저', '다시', '바로', '계속',
    '함께', '없이', '있어', '없어', '같아', '해줘', '주세요', '부탁', '관련', '내용',
    '이유', '차이', '특징', '장점', '단점', '예시', '기준', '부분', '정도', '가지',
    '사용', '가능', '필요', '중요', '일반', '기본', '대해', '때문', '이것', '그것',
    '저것', '여기', '거기', '저기', '우리', '저는', '제가', '나의', '당신', '질문',
    '답변', '말해', '작성', '추천', '해결', '확인', '구분', '선택', '하나', '둘째',
    '첫째', '모든', '다른', '같은', '그런', '이런', '저런', '아니', '아닌', '정도',
    '동안', '이후', '이전', '이상', '이하', '이내', '사이', '현재', '최근', '보통',
    '거야', '뭐야', '있나', '있어', '있니', '인지', '인가', '나요', '까요', '세요',
    '해요', '돼요', '줄래', '볼래', '할까', '일까', '건가', '거든', '잖아', '는데',
    '으로', '에서', '라는', '이라는', '하는지', '되는지', '있는지', '없는지', '대해서',
})


def _strip_code_and_tables(txt):
    t = re.sub(r'```[\s\S]*?```', '', txt)
    lines = []
    for ln in t.splitlines():
        s = ln.strip()
        if not s or s.startswith('|') or s.startswith('#') or s.startswith('---'):
            continue
        lines.append(s)
    return lines


def _extract_prose_sentences(txt):
    sents = []
    for ln in _strip_code_and_tables(txt):
        for s in re.split(r'(?<=[.!?])\s+', ln):
            s = s.strip()
            if s and re.search(r'[가-힣]', s):
                sents.append(s)
    return sents


def classify_text_tone(txt):
    sents = _extract_prose_sentences(str(txt or ''))
    if not sents:
        return 'non_ko'
    polite = 0
    banmal = 0
    da = 0
    for s in sents:
        if POLITE_END_RE.search(s):
            polite += 1
        elif DA_END_RE.search(s):
            da += 1
        elif BANMAL_END_RE.search(s):
            banmal += 1
    if banmal > 0 and polite == 0:
        return 'banmal'
    if da > 0 and polite == 0:
        return 'da'
    if banmal > 0 or da > 0:
        return 'mixed'
    if polite == 0:
        # 문장부호 없는 단답/명사형/특수 종결 중 한국어 문장부호 끝이 있을 때만 후보
        if any(re.search(r'[.!?]$', s) for s in sents):
            return 'other'
        return 'non_prose'
    return 'polite'


def classify_row_tone(row):
    if 'turns' in row and isinstance(row['turns'], list):
        tags = [classify_text_tone(t.get('a', '')) for t in row['turns'] if isinstance(t, dict)]
    else:
        tags = [classify_text_tone(row.get('answer', row.get('a', '')))]
    if any(t == 'banmal' for t in tags):
        return 'banmal'
    if any(t == 'da' for t in tags):
        return 'da'
    if any(t == 'mixed' for t in tags):
        return 'mixed'
    if any(t == 'other' for t in tags):
        return 'other'
    if any(t == 'polite' for t in tags):
        return 'polite'
    return 'non_prose'


def _extract_q_key_nouns(q_text, orig_a):
    found = set()
    for tok in KO_TOKEN_RE.findall(q_text or ''):
        # 용언·반말 종결형(좋아해/걸려/결정돼/싶어/좋아/고려해 등)은 명사 앵커에서 제외
        if re.search(r'(?:해요|나요|까요|세요|니다|입니|습니|할까|일까|했어|됐어|인가|인지|해줘|줘요|하세|되세|거야|뭐야|좋아해|좋아|싫어|싶어|걸려|결정돼|고려해|할게|줄게|볼게)$', tok):
            continue
        stripped = PARTICLE_STRIP_RE.sub('', tok)
        if stripped != tok:
            if len(stripped) < 2:
                continue
            c = stripped
        else:
            c = tok
        if len(c) < 2 or c in STOP_KO:
            continue
        if c in orig_a:
            found.add(c)
    return sorted(found)


def _check_pair_preservation(q_text, orig_a, patched_a, label=''):
    orig_nums = collections.Counter(NUM_RE.findall(orig_a))
    new_nums = collections.Counter(NUM_RE.findall(patched_a))
    if orig_nums != new_nums:
        return False, f'{label}num_changed'

    orig_latin = collections.Counter(LATIN_RE.findall(orig_a))
    new_latin = collections.Counter(LATIN_RE.findall(patched_a))
    if orig_latin != new_latin:
        return False, f'{label}latin_changed'

    for ent in BRACKET_ENTITY_RE.findall(orig_a):
        if ent not in patched_a:
            return False, f'{label}entity_lost:{ent[:16]}'

    for kw in _extract_q_key_nouns(q_text, orig_a):
        if kw not in patched_a:
            return False, f'{label}q_noun_lost:{kw}'

    orig_len = max(1, len(orig_a))
    ratio = len(patched_a) / orig_len
    if not (0.80 <= ratio <= 1.28):
        return False, f'{label}len_ratio:{ratio:.2f}'

    orig_list = sum(1 for ln in orig_a.splitlines() if LIST_LINE_RE.match(ln))
    new_list = sum(1 for ln in patched_a.splitlines() if LIST_LINE_RE.match(ln))
    if orig_list != new_list:
        return False, f'{label}list_cnt:{orig_list}->{new_list}'

    return True, 'ok'


def validate_tone_fix(orig_row, patched_row):
    """말투 교정 패치를 결정론적으로 검증. 실패 시 (False, reason) 반환 → 원본 폴백."""
    ok, why = _validate_row(orig_row, patched_row)
    if not ok:
        return False, f'schema:{why}'

    if 'turns' in orig_row:
        bt = orig_row.get('turns', [])
        at = patched_row.get('turns', [])
        if len(bt) != len(at):
            return False, f'turns_len:{len(bt)}->{len(at)}'
        for i, (b, a) in enumerate(zip(bt, at)):
            if str(b.get('q', '')) != str(a.get('q', '')):
                return False, f't{i+1}_q_changed'
            if set(b.keys()) != set(a.keys()):
                return False, f't{i+1}_keys_changed'
            for k in b:
                if k != 'a' and b[k] != a[k]:
                    return False, f't{i+1}_{k}_changed'
            ba = str(b.get('a', ''))
            aa = str(a.get('a', ''))
            if ba != aa:
                ok_p, why_p = _check_pair_preservation(str(b.get('q', '')), ba, aa, label=f't{i+1}_')
                if not ok_p:
                    return False, why_p
        return True, 'ok'

    orig_q = str(orig_row.get('question', orig_row.get('q', '')))
    orig_a = str(orig_row.get('answer', orig_row.get('a', '')))
    new_q = str(patched_row.get('question', patched_row.get('q', '')))
    new_a = str(patched_row.get('answer', patched_row.get('a', '')))
    if orig_q != new_q:
        return False, 'q_changed'
    return _check_pair_preservation(orig_q, orig_a, new_a)


def cmd_prep(work_dir, chunk_size=40):
    clean_path = os.path.join(work_dir, 'clean.jsonl')
    tone_dir = os.path.join(work_dir, 'tone_work')
    os.makedirs(os.path.join(tone_dir, 'chunks'), exist_ok=True)
    os.makedirs(os.path.join(tone_dir, 'patches'), exist_ok=True)

    rows = []
    with open(clean_path, encoding='utf-8') as f:
        for idx, line in enumerate(f):
            if line.strip():
                rows.append((idx, json.loads(line)))

    tag_counts = collections.Counter()
    cands = []
    for idx, obj in rows:
        tag = classify_row_tone(obj)
        tag_counts[tag] += 1
        if tag in ('banmal', 'da', 'mixed', 'other'):
            cands.append((idx, tag, obj))

    chunk_infos = []
    for ci, start in enumerate(range(0, len(cands), chunk_size)):
        part = cands[start:start + chunk_size]
        cname = f'chunk_{ci:04d}.jsonl'
        cp = os.path.join(tone_dir, 'chunks', cname)
        with open(cp, 'w', encoding='utf-8') as f:
            for cid, (clean_idx, tag, obj) in enumerate(part):
                rec = {'_cid': cid, '_clean_idx': clean_idx, '_tone_tag': tag}
                rec.update(obj)
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        chunk_infos.append({'chunk': cname, 'n': len(part), 'bytes': os.path.getsize(cp)})

    meta = {
        'work_dir': work_dir,
        'src': clean_path,
        'total_rows': len(rows),
        'candidate_rows': len(cands),
        'tag_counts': dict(tag_counts),
        'chunk_size': chunk_size,
        'n_chunks': len(chunk_infos),
        'chunks': chunk_infos,
    }
    with open(os.path.join(tone_dir, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(
        f"TONE_PREP_OK | {os.path.basename(work_dir)} | total={len(rows)} "
        f"cands={len(cands)} chunks={len(chunk_infos)} tags={dict(tag_counts)}"
    )
    return meta


def cmd_merge(work_dir, fix_ergo_src_key=False):
    clean_path = os.path.join(work_dir, 'clean.jsonl')
    tone_dir = os.path.join(work_dir, 'tone_work')
    out_path = os.path.join(work_dir, 'clean_tone.jsonl')

    with open(clean_path, encoding='utf-8') as f:
        rows = [json.loads(l) for l in f if l.strip()]

    chunk_paths = sorted(glob.glob(os.path.join(tone_dir, 'chunks', 'chunk_*.jsonl')))
    counts = collections.Counter()
    warn_rows = []
    diff_rows = []
    fix_reasons = collections.Counter()
    warn_reasons = collections.Counter()

    for cp in chunk_paths:
        cname = os.path.basename(cp)
        pp = os.path.join(tone_dir, 'patches', cname.replace('chunk_', 'patch_'))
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
            cidx = int(raw['_clean_idx'])
            orig = rows[cidx]
            counts['candidates'] += 1
            p = patch_by_cid.get(cid)
            if p is None:
                counts['missing_patch'] += 1
                warn_rows.append({'chunk': cname, '_cid': cid, '_clean_idx': cidx, 'error': 'missing_patch_kept_orig'})
                continue
            act = str(p.get('action', '')).upper()
            rsn = str(p.get('reason', '')).strip()
            if act == 'KEEP':
                counts['keep'] += 1
            elif act == 'FIX':
                cand = _apply_patch(orig, p.get('patch'))
                ok, why = validate_tone_fix(orig, cand)
                if ok:
                    rows[cidx] = cand
                    counts['fix_ok'] += 1
                    fix_reasons[rsn or 'unspecified'] += 1
                    diff_rows.append({
                        '_chunk': cname, '_cid': cid, '_clean_idx': cidx,
                        '_tone_tag': raw.get('_tone_tag', ''), 'reason': rsn,
                        'before': orig, 'after': cand,
                    })
                else:
                    counts['fix_fallback'] += 1
                    warn_reasons[why.split(':')[0] if ':' in why else why] += 1
                    warn_rows.append({
                        'chunk': cname, '_cid': cid, '_clean_idx': cidx,
                        'error': f'guardrail_fail:{why}', 'reason': rsn,
                    })
            else:
                counts['bad_action_fallback'] += 1
                warn_rows.append({'chunk': cname, '_cid': cid, '_clean_idx': cidx, 'error': f'bad_action:{act}'})

    src_key_fixed = 0
    if fix_ergo_src_key or any(r.get('src_key') == 'ee_{id:05d}' for r in rows):
        used = {r.get('src_key') for r in rows if r.get('src_key') and '{' not in str(r.get('src_key'))}
        seq = 1
        for r in rows:
            if r.get('src_key') == 'ee_{id:05d}':
                while True:
                    nk = f'ee_{seq:05d}'
                    seq += 1
                    if nk not in used:
                        r['src_key'] = nk
                        used.add(nk)
                        src_key_fixed += 1
                        break
        unique_keys = {r.get('src_key') for r in rows}
        assert len(unique_keys) == len(rows), f'src_key 중복 발생: {len(unique_keys)} != {len(rows)}'
        assert not any('{' in str(r.get('src_key', '')) for r in rows), 'src_key에 중괄호 잔존'

    with open(out_path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    with open(os.path.join(tone_dir, 'fixed_diffs.jsonl'), 'w', encoding='utf-8') as f:
        for r in diff_rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    with open(os.path.join(tone_dir, 'tone_warnings.jsonl'), 'w', encoding='utf-8') as f:
        for r in warn_rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    summary = {
        'work_dir': work_dir,
        'total_rows': len(rows),
        'candidates': counts['candidates'],
        'keep': counts['keep'],
        'fix_ok': counts['fix_ok'],
        'fix_fallback': counts['fix_fallback'],
        'missing_patch': counts['missing_patch'],
        'bad_action_fallback': counts['bad_action_fallback'],
        'src_key_fixed': src_key_fixed,
        'out_path': out_path,
        'top_warn_reasons': warn_reasons.most_common(10),
        'top_fix_reasons': fix_reasons.most_common(5),
    }
    with open(os.path.join(tone_dir, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(
        f"TONE_MERGE_OK | {os.path.basename(work_dir)} | total={summary['total_rows']} "
        f"cands={summary['candidates']} keep={summary['keep']} fix_ok={summary['fix_ok']} "
        f"fallback={summary['fix_fallback']} missing={summary['missing_patch']} "
        f"src_key_fixed={summary['src_key_fixed']}"
    )
    return summary


def cmd_audit(base_dir, n_samples=20, seed=42):
    names = ('pairs_slim', 'multi2', 'v5_1_ergo_edit')
    diffs_by_name = {}
    print('=== REMAINING NON-POLITE IN clean_tone.jsonl ===')
    for name in names:
        wd = os.path.join(base_dir, name)
        ct_path = os.path.join(wd, 'clean_tone.jsonl')
        rows = [json.loads(l) for l in open(ct_path, encoding='utf-8') if l.strip()]
        tags = collections.Counter()
        non_polite = []
        for i, r in enumerate(rows):
            t = classify_row_tone(r)
            tags[t] += 1
            if t in ('banmal', 'da', 'mixed', 'other'):
                non_polite.append((i, t, r))
        print(f'  {name} (n={len(rows)}): {dict(tags)}')
        for i, t, r in non_polite[:8]:
            q = (' | '.join(x.get('q', '')[:30] for x in r['turns']) if 'turns' in r else r.get('question', ''))[:70]
            a = (r['turns'][-1].get('a', '') if 'turns' in r else r.get('answer', ''))[-90:]
            print(f'    [{t} #{i}] Q={q!r} | A_tail={a!r}')
        dp = os.path.join(wd, 'tone_work', 'fixed_diffs.jsonl')
        diffs_by_name[name] = [json.loads(l) for l in open(dp, encoding='utf-8') if l.strip()] if os.path.isfile(dp) else []

    rng = random.Random(seed)
    quotas = {'v5_1_ergo_edit': 2, 'multi2': 6}
    picked = []
    for name in ('v5_1_ergo_edit', 'multi2'):
        pool = diffs_by_name[name]
        k = min(quotas[name], len(pool))
        for d in rng.sample(pool, k):
            picked.append((name, d))
    rem = max(0, n_samples - len(picked))
    p_pool = diffs_by_name['pairs_slim']
    for d in rng.sample(p_pool, min(rem, len(p_pool))):
        picked.append(('pairs_slim', d))

    print(f'\n=== RANDOM {len(picked)} TONE DIFF SAMPLES (seed={seed}) ===')
    for idx, (name, d) in enumerate(picked, 1):
        print(f'--- [{idx:02d}] {name} {d["_chunk"]} cid={d["_cid"]} tag={d.get("_tone_tag","")} | reason={d.get("reason","")} ---')
        if 'turns' in d['before']:
            for ti, (b, a) in enumerate(zip(d['before']['turns'], d['after']['turns']), 1):
                if b.get('a') == a.get('a'):
                    print(f'  T{ti} Q={b.get("q","")[:80]} | A(UNCHANGED)')
                else:
                    print(f'  T{ti} Q={b.get("q","")}')
                    print(f'    BEFORE: {b.get("a","")}')
                    print(f'    AFTER : {a.get("a","")}')
        else:
            print(f'  Q: {d["before"].get("question","")}')
            print(f'  BEFORE: {d["before"].get("answer","")}')
            print(f'  AFTER : {d["after"].get("answer","")}')


def self_test():
    # Detection check
    assert classify_row_tone({'question': '안녕', 'answer': '안녕하세요. 반갑습니다.'}) == 'polite'
    assert classify_row_tone({'question': '뭐야?', 'answer': '이건 사과야. 맛있어.'}) == 'banmal'
    assert classify_row_tone({'question': '원리는?', 'answer': '에너지는 보존된다.'}) == 'da'
    assert classify_row_tone({'question': '알려줘', 'answer': '먼저 확인해. 그다음 적용하면 됩니다.'}) == 'mixed'

    # Guardrail checks
    orig_qa = {'source': 's', 'question': 'SKT 5G 요금제는 얼마야?', 'answer': 'SKT 5G 요금제는 월 55,000원이야. 《요금안내》를 보면 알 수 있어.'}
    good = dict(orig_qa, answer='SKT 5G 요금제는 월 55,000원이에요. 《요금안내》를 보면 알 수 있어요.')
    assert validate_tone_fix(orig_qa, good) == (True, 'ok')
    bad_num = dict(orig_qa, answer='SKT 5G 요금제는 월 59,000원이에요. 《요금안내》를 보면 알 수 있어요.')
    assert not validate_tone_fix(orig_qa, bad_num)[0]
    bad_latin = dict(orig_qa, answer='KT 5G 요금제는 월 55,000원이에요. 《요금안내》를 보면 알 수 있어요.')
    assert not validate_tone_fix(orig_qa, bad_latin)[0]
    bad_ent = dict(orig_qa, answer='SKT 5G 요금제는 월 55,000원이에요. 안내서를 보면 알 수 있어요.')
    assert not validate_tone_fix(orig_qa, bad_ent)[0]
    orig_list = {'source': 's', 'question': '방법?', 'answer': '1. 물을 끓여.\n2. 면을 넣어.\n3. 잘 저어.'}
    bad_list = dict(orig_list, answer='물을 끓이고 면을 넣은 뒤 잘 저어 주세요.')
    assert not validate_tone_fix(orig_list, bad_list)[0]
    bad_len = dict(orig_qa, answer='SKT 5G 요금제는 월 55,000원이에요. 《요금안내》를 보시면 자세히 알 수 있으며 추가 안내도 언제든지 확인해 보실 수 있어요.')
    assert not validate_tone_fix(orig_qa, bad_len)[0]

    # End-to-end prep + merge + src_key fix
    with tempfile.TemporaryDirectory() as tmp:
        rows = [
            {'source': 'ergo_edit_sum', 'src_key': 'ee_{id:05d}', 'question': '설명해줘', 'answer': '이 기능은 2배 빨라. 꼭 써봐.'},
            {'source': 'ergo_edit_sum', 'src_key': 'ee_{id:05d}', 'question': '시 써줘', 'answer': '밤하늘에 별이 뜬다.\n바람이 지나간다.'},
            {'source': 'ergo_edit_sum', 'src_key': 'ee_{id:05d}', 'question': '안녕?', 'answer': '안녕하세요. 무엇을 도와드릴까요?'},
        ]
        with open(os.path.join(tmp, 'clean.jsonl'), 'w', encoding='utf-8') as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        meta = cmd_prep(tmp, chunk_size=10)
        assert meta['candidate_rows'] == 2, meta
        patches = [
            {'_cid': 0, 'action': 'FIX', 'patch': {'answer': '이 기능은 2배 빨라요. 꼭 써 보세요.'}, 'reason': '존댓말'},
            {'_cid': 1, 'action': 'KEEP', 'reason': '시 문체 예외'},
        ]
        with open(os.path.join(tmp, 'tone_work', 'patches', 'patch_0000.jsonl'), 'w', encoding='utf-8') as f:
            for p in patches:
                f.write(json.dumps(p, ensure_ascii=False) + '\n')
        st = cmd_merge(tmp, fix_ergo_src_key=True)
        assert st['fix_ok'] == 1 and st['keep'] == 1 and st['src_key_fixed'] == 3, st
        out = [json.loads(l) for l in open(os.path.join(tmp, 'clean_tone.jsonl')) if l.strip()]
        assert [r['src_key'] for r in out] == ['ee_00001', 'ee_00002', 'ee_00003']
        # 원본 clean.jsonl 무변경 확인
        orig_after = [json.loads(l) for l in open(os.path.join(tmp, 'clean.jsonl')) if l.strip()]
        assert orig_after[0]['src_key'] == 'ee_{id:05d}'
    print('TONE_UNIFY_KIT_SELF_TEST_OK')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--self-test', action='store_true')
    sub = ap.add_subparsers(dest='cmd')
    p_prep = sub.add_parser('prep')
    p_prep.add_argument('--work-dir', required=True)
    p_prep.add_argument('--chunk-size', type=int, default=40)
    p_merge = sub.add_parser('merge')
    p_merge.add_argument('--work-dir', required=True)
    p_merge.add_argument('--fix-ergo-src-key', action='store_true')
    p_audit = sub.add_parser('audit')
    p_audit.add_argument('--base-dir', required=True)
    p_audit.add_argument('--n-samples', type=int, default=20)
    p_audit.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()
    if a.self_test:
        self_test()
    elif a.cmd == 'prep':
        cmd_prep(a.work_dir, a.chunk_size)
    elif a.cmd == 'merge':
        cmd_merge(a.work_dir, a.fix_ergo_src_key)
    elif a.cmd == 'audit':
        cmd_audit(a.base_dir, a.n_samples, a.seed)
    else:
        ap.print_help()


if __name__ == '__main__':
    main()
