"""Phase 2 — Looped 400M SFT v5 약점 보강 데이터 증류 생성기 (notes/49).

    # 1분 라이브 파일럿 (3개 태스크 각 2호출씩)
    .venv/bin/python -u src/distill/make_sft_v5_ds.py --task mcqa_boolq --n 8 --out data/sft_v5/pilot_mcqa_boolq.jsonl --k1 2 --k2 2
    .venv/bin/python -u src/distill/make_sft_v5_ds.py --task ifeval     --n 10 --out data/sft_v5/pilot_ifeval.jsonl     --k1 2 --k2 2
    .venv/bin/python -u src/distill/make_sft_v5_ds.py --task rag_dec    --n 12 --out data/sft_v5/pilot_rag_dec.jsonl    --k1 2 --k2 2

    # 본 수집 (k1=4 + k2=5, 가상 omo 세션 자동 로깅, 완전 이어쓰기)
    .venv/bin/python -u src/distill/make_sft_v5_ds.py --task mcqa_boolq --n 6000 --out data/sft_v5/mcqa_boolq.jsonl
    .venv/bin/python -u src/distill/make_sft_v5_ds.py --task ifeval     --n 5000 --out data/sft_v5/ifeval.jsonl
    .venv/bin/python -u src/distill/make_sft_v5_ds.py --task rag_dec    --n 12000 --out data/sft_v5/rag_dec.jsonl

겨냥하는 실측 병목 (notes/46):
  1. mcqa_boolq : HAERAE (A) 기호 편향(18.9%) → (A)~(E) 정확히 20% 균등 강제 5지선다
                  KoBEST BoolQ 찍기(49.8%)   → 동일 지문에 예/아니오 대조 쌍(50:50)
  2. ifeval     : system "숫자만"(4/10) 등 형식 지시 붕괴 → 100% 파이썬 코드 검증 대조 쌍
  3. rag_dec    : KoSimpleQA 환각(69.5%)·search 0/22·역전 3건 → hit(근거추출) / miss(정직기권) / direct(직접답변)
"""
import argparse
import json
import os
import random
import re
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from distill.hms_pool import HMSPool, ROOT, load_eval_exclusions  # noqa: E402

SRC_DEFAULT = os.path.join(ROOT, 'data/embed_v2/ds_queries.jsonl')

LETTERS = ('A', 'B', 'C', 'D', 'E')
HANJA = re.compile(r'[\u4e00-\u9fff]')
REFUSAL_RE = re.compile(r'없|않|모르|알\s*수|확인할\s*수|언급되어\s*있지|찾을\s*수|제공된')
NUM_ONLY_RE = re.compile(r'^-?\d+(?:[.,]\d+)?$')
POLITE_END_RE = re.compile(r'(습니다|ㅂ니다|입니다|습니까|세요|예요|에요|요)[.?!]?$')
BANMAL_BAD_RE = re.compile(r'(습니다|ㅂ니다|입니다|습니까|세요|예요|에요|요)[.?!]?$')
HONORIFIC_OK_RE = re.compile(r'(습니다|ㅂ니다|입니다|습니까)[.?!]?$')

SYSTEM_PROMPT = (
    '너는 한국어 소형 언어모델 학습 데이터 생성 전문가다. '
    '설명·인사·코드블록 없이 요청한 JSONL 줄만 정확히 출력하라.'
)


def hangul_ratio(s):
    letters = re.findall(r'[가-힣A-Za-z]', s or '')
    return sum('가' <= c <= '힣' for c in letters) / max(1, len(letters))


def grounded_ratio(ans, passage):
    keys = re.findall(r'[가-힣A-Za-z0-9]{2,}', ans or '')
    if not keys:
        return 0.0
    return sum(k in (passage or '') for k in keys) / len(keys)


def has_new_hanja(text, src_text):
    src_h = set(HANJA.findall(src_text or ''))
    return any(c not in src_h for c in HANJA.findall(text or ''))


def extract_jsonl_objects(text):
    out = []
    if not text:
        return out
    cleaned = re.sub(r'^```[a-zA-Z]*\s*|\s*```$', '', text.strip(), flags=re.M)
    for line in cleaned.splitlines():
        line = line.strip()
        if not line or '{' not in line:
            continue
        s, e = line.find('{'), line.rfind('}')
        if s >= 0 and e > s:
            try:
                obj = json.loads(line[s:e + 1])
                if isinstance(obj, dict):
                    out.append(obj)
            except ValueError:
                continue
    return out


TRANSIENT_REJ_PREFIXES = ('http5', 'http429', 'http408', 'rate', 'net:')


def load_seen_keys(out_path):
    """이미 성공 저장되었거나 품질 검증에서 탈락한 src_key를 모은다.
    단, http5xx/net:/rate 등 일시적 서버·네트워크 장애로 기록된 탈락건은 재시도하도록 제외한다.
    """
    seen = set()
    if os.path.isfile(out_path):
        for line in open(out_path, encoding='utf-8'):
            try:
                d = json.loads(line)
                if 'src_key' in d:
                    seen.add(str(d['src_key']))
            except ValueError:
                continue
    rej_path = out_path + '.rej.jsonl'
    if os.path.isfile(rej_path):
        for line in open(rej_path, encoding='utf-8'):
            try:
                d = json.loads(line)
                reason = str(d.get('reason') or '')
                if reason.startswith(TRANSIENT_REJ_PREFIXES):
                    continue
                if 'src_key' in d:
                    seen.add(str(d['src_key']))
            except ValueError:
                continue
    return seen


def load_unique_docs(src_path, excl_titles, excl_qs, seed=42):
    """ds_queries.jsonl에서 평가 누수 없는 고유 문서(제목·본문·질의)를 로드한다."""
    by_doc = {}
    with open(src_path, encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            title = (r.get('title') or '').strip()
            d = (r.get('d') or '').strip()
            q = (r.get('q') or '').strip()
            if not title or len(d) < 120 or title in excl_titles or q in excl_qs:
                continue
            did = int(r['doc_id'])
            entry = by_doc.setdefault(did, {
                'doc_id': did, 'title': title, 'd': d, 'kind': r.get('kind', 'raw'), 'qs': []
            })
            if q and q not in entry['qs']:
                entry['qs'].append(q)
    docs = list(by_doc.values())
    rng = random.Random(seed)
    # 긴 문서(summary) 우선 섞기
    sums = [x for x in docs if x['kind'] == 'summary']
    oths = [x for x in docs if x['kind'] != 'summary']
    rng.shuffle(sums)
    rng.shuffle(oths)
    return sums + oths


# ─────────────────────────────────────────────────────────────────────────────
# Task 1: 대칭 5지선다 (A~E 균등 20%) + 대조 BoolQ (예/아니오 쌍)
# ─────────────────────────────────────────────────────────────────────────────
MCQA_BOOLQ_PROMPT = """아래 한국어 지문 {k}개마다 3가지 문항을 JSON 한 줄로 만들어라.

각 지문 i에 대해:
1. mcqa (5지선다 객관식): 지문을 읽어야 풀 수 있는 질문 1개와 보기 5개(A~E).
   - 반드시 지정된 정답 기호 `target_letter` 위치에 유일한 정답을 넣고, 나머지 4개는 그럴듯한 오답으로 채워라.
   - `mcqa_why`: 정답 근거 1문장 (지문 내용만 사용).
2. bool_yes: 지문 내용과 일치해 답이 반드시 "예"인 질문 1개 + `yes_why` (근거 1문장).
3. bool_no: 지문 속 사실(연도·인물·원인·장소·수치 등)을 살짝 바꿔 답이 반드시 "아니오"인 질문 1개 + `no_why` (근거 1문장).

주의:
- 지문에 없는 한자·외국어 생성 금지. 자연스러운 한국어.
- 출력은 JSONL {k}줄만. 설명·코드블록 금지.
각 줄 형식:
{{"id": 번호, "mcqa_q": "...", "choices": {{"A": "...", "B": "...", "C": "...", "D": "...", "E": "..."}}, "mcqa_why": "...", "bool_yes_q": "...", "yes_why": "...", "bool_no_q": "...", "no_why": "..."}}

{blocks}"""


def _make_pool(args, default_tag):
    extra = {'reasoning_effort': args.reasoning_effort} if getattr(args, 'reasoning_effort', '') else None
    return HMSPool(
        k1_slots=args.k1, k2_slots=args.k2, tag=args.tag or default_tag,
        log_omo=not args.no_omo, provider=args.provider,
        workers=args.workers or None, rpm=args.rpm if args.rpm >= 0 else None,
        extra_body=extra, max_budget_usd=args.max_budget or None,
    )


def run_mcqa_boolq(args, docs, seen, out_path):
    rng = random.Random(args.seed)
    items = []
    for idx, doc in enumerate(docs):
        sk = f'mb_{doc["doc_id"]}'
        if sk in seen:
            continue
        items.append({
            'src_key': sk,
            'doc_id': doc['doc_id'],
            'title': doc['title'],
            'd': doc['d'][:680],
            'target_letter': LETTERS[len(items) % 5],   # A,B,C,D,E 정확히 20%씩
            'short_style': (len(items) % 2 == 0),
        })
        if len(items) >= args.n:
            break
    print(f'[mcqa_boolq] 대상 {len(items):,}문단 (기처리 {len(seen):,}) → 최대 {len(items)*3:,}문항', flush=True)
    if not items:
        return

    batches = [items[i:i + args.batch] for i in range(0, len(items), args.batch)]
    pool = _make_pool(args, 'p2_mcqa_boolq')
    f_ok = open(out_path, 'a', encoding='utf-8')
    f_rej = open(out_path + '.rej.jsonl', 'a', encoding='utf-8')
    wlock = threading.Lock()
    cnt = {'rows': 0, 'mcqa': 0, 'boolq': 0, 'rej': 0, 'letters': {c: 0 for c in LETTERS}}

    def make_prompt(batch):
        blks = []
        for idx, it in enumerate(batch, 1):
            blks.append(
                f'[{idx}] target_letter={it["target_letter"]} | 제목: {it["title"]}\n'
                f'지문: {it["d"]}'
            )
        return MCQA_BOOLQ_PROMPT.format(k=len(batch), blocks='\n\n'.join(blks))

    def on_result(batch, content, usage, meta, err):
        objs = extract_jsonl_objects(content) if err is None else []
        by_id = {}
        for o in objs:
            try:
                by_id[int(o.get('id'))] = o
            except (TypeError, ValueError):
                continue
        ok_rows, rej_rows = [], []
        for idx, it in enumerate(batch, 1):
            o = by_id.get(idx)
            if not o:
                rej_rows.append({'src_key': it['src_key'], 'reason': err or '미반환'})
                continue
            src_txt = it['title'] + ' ' + it['d']
            L = it['target_letter']
            saved_any = False

            # 1) MCQA 검증
            mq = (o.get('mcqa_q') or '').strip()
            ch = o.get('choices') or {}
            mwhy = (o.get('mcqa_why') or '').strip()
            if (isinstance(ch, dict) and all(isinstance(ch.get(c), str) and ch[c].strip() for c in LETTERS)
                    and 8 <= len(mq) <= 160 and len({ch[c].strip() for c in LETTERS}) == 5
                    and hangul_ratio(mq + ' '.join(ch.values())) >= 0.45
                    and not has_new_hanja(mq + mwhy + ' '.join(ch.values()), src_txt)):
                opt_lines = '\n'.join(f'({c}) {ch[c].strip()}' for c in LETTERS)
                q_full = f'다음 글을 읽고 물음에 답하시오.\n\n{it["d"]}\n\n질문: {mq}\n{opt_lines}'
                ans = f'정답: ({L})' if (it['short_style'] or not mwhy) else f'{mwhy}\n정답: ({L})'
                ok_rows.append({
                    'source': 'sft_v5_mcqa',
                    'src_key': it['src_key'],
                    'doc_id': it['doc_id'],
                    'title': it['title'],
                    'gold_letter': L,
                    'question': q_full,
                    'answer': ans,
                })
                saved_any = True

            # 2) Contrastive BoolQ (예/아니오 반드시 쌍으로 통과할 때만 저장 → 정확히 50:50 유지!)
            yq, yw = (o.get('bool_yes_q') or '').strip(), (o.get('yes_why') or '').strip()
            nq, nw = (o.get('bool_no_q') or '').strip(), (o.get('no_why') or '').strip()
            if (8 <= len(yq) <= 160 and 8 <= len(nq) <= 160 and yq != nq
                    and hangul_ratio(yq + nq) >= 0.45
                    and not has_new_hanja(yq + yw + nq + nw, src_txt)):
                for label, bq, bwhy in (('예', yq, yw), ('아니오', nq, nw)):
                    q_full = f'지문: {it["d"]}\n\n질문: {bq}\n예 또는 아니오로 답하시오.'
                    ans = label if (it['short_style'] or not bwhy) else f'{label}. {bwhy}'
                    ok_rows.append({
                        'source': 'sft_v5_boolq',
                        'src_key': it['src_key'],
                        'doc_id': it['doc_id'],
                        'title': it['title'],
                        'gold_bool': label,
                        'question': q_full,
                        'answer': ans,
                    })
                saved_any = True

            if not saved_any:
                rej_rows.append({'src_key': it['src_key'], 'reason': '검증탈락'})

        with wlock:
            for r in ok_rows:
                f_ok.write(json.dumps(r, ensure_ascii=False) + '\n')
                cnt['rows'] += 1
                if r['source'] == 'sft_v5_mcqa':
                    cnt['mcqa'] += 1
                    cnt['letters'][r['gold_letter']] += 1
                else:
                    cnt['boolq'] += 1
            for r in rej_rows:
                f_rej.write(json.dumps(r, ensure_ascii=False) + '\n')
                cnt['rej'] += 1
            f_ok.flush()
            f_rej.flush()

    st = pool.run(batches, make_prompt, on_result, system=SYSTEM_PROMPT, temperature=0.4, progress_every=10)
    f_ok.close()
    f_rej.close()
    print(f'MCQA_BOOLQ_DONE rows={cnt["rows"]:,} (mcqa={cnt["mcqa"]:,} boolq={cnt["boolq"]:,}) '
          f'letters={cnt["letters"]} rej={cnt["rej"]:,} stats={st}', flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# Task 2: 한국어 IFEval 제약 대조 쌍 (100% 결정적 파이썬 검증)
# ─────────────────────────────────────────────────────────────────────────────
IFEVAL_SPECS = [
    ('num_only', '숫자만 답하세요. 단위나 설명을 붙이지 마세요.'),
    ('one_sent', '반드시 한 문장(70자 이내)으로만 답하세요.'),
    ('three_lines', '정확히 3줄로 나누어 답하세요. 빈 줄은 넣지 마세요.'),
    ('bullets3', '반드시 "- "로 시작하는 글머리 기호 항목 정확히 3개로 답하세요.'),
    ('banmal', '친근한 반말로만 답하세요. 존댓말(~요, ~습니다)은 쓰지 마세요.'),
    ('formal', '격식 있는 합쇼체(~습니다, ~입니다)로만 답하세요.'),
    ('json_kv', '반드시 {"subject": "...", "summary": "..."} 형식의 JSON 한 줄만 출력하세요.'),
]

IFEVAL_PROMPT = """아래 한국어 자료 {k}개마다, 지정된 두 가지 규칙(rule1, rule2)을 **완벽하게 지키는** 질문과 답을 각각 만들어라.

공통 규칙:
- `rule == "num_only"`인 경우: 질문은 반드시 지문 속 **단일 숫자(연도·개수·나이 등)**를 묻고, 답은 오직 숫자만(예: `1945`, `39`, `2020`). 단위·문장 절대 금지.
- `rule == "one_sent"`: 마침표 1개, 줄바꿈 없음, 70자 이내의 정확히 한 문장.
- `rule == "three_lines"`: 줄바꿈(\\n)으로 구분된 비어 있지 않은 정확히 3줄.
- `rule == "bullets3"`: `- `로 시작하는 정확히 3줄.
- `rule == "banmal"`: 끝맺음이 반말(~야, ~어, ~다, ~지 등), ~요/~습니다 금지.
- `rule == "formal"`: 모든 문장이 ~습니다/~ㅂ니다/~입니다로 끝남.
- `rule == "json_kv"`: 파싱 가능한 JSON 문자열 `{{"subject": "핵심대상", "summary": "한문장요약"}}` 만 출력.

출력은 JSONL {k}줄만. 설명·코드블록 금지.
각 줄 형식: {{"id": 번호, "q1": "...", "a1": "...", "q2": "...", "a2": "..."}}

{blocks}"""


def verify_ifeval(rule, ans):
    a = (ans or '').strip()
    if not a:
        return False
    if rule == 'num_only':
        return bool(NUM_ONLY_RE.match(a))
    if rule == 'one_sent':
        if '\n' in a or len(a) > 85 or len(a) < 8:
            return False
        # 문장 끝 부호 2개 이상이면 탈락
        return len(re.findall(r'[.?!](?:\s|$)', a)) <= 1
    if rule == 'three_lines':
        lines = [ln.strip() for ln in a.splitlines() if ln.strip()]
        return len(lines) == 3 and all(len(ln) >= 4 for ln in lines)
    if rule == 'bullets3':
        lines = [ln.strip() for ln in a.splitlines() if ln.strip()]
        return len(lines) == 3 and all(ln.startswith('- ') and len(ln) >= 6 for ln in lines)
    if rule == 'banmal':
        if len(a) < 8:
            return False
        sents = [s.strip() for s in re.split(r'[\n]+', a) if s.strip()]
        return all(not BANMAL_BAD_RE.search(s) for s in sents)
    if rule == 'formal':
        if len(a) < 8:
            return False
        sents = [s.strip() for s in re.split(r'[\n]+', a) if s.strip()]
        return all(bool(HONORIFIC_OK_RE.search(s)) for s in sents)
    if rule == 'json_kv':
        try:
            obj = json.loads(a)
            return (isinstance(obj, dict) and isinstance(obj.get('subject'), str)
                    and isinstance(obj.get('summary'), str)
                    and bool(obj['subject'].strip()) and bool(obj['summary'].strip()))
        except ValueError:
            return False
    return False


def run_ifeval(args, docs, seen, out_path):
    rng = random.Random(args.seed + 101)
    # num_only 비중을 높여서(약 35% 쌍에 포함) "숫자만" 4/10 붕괴를 집중 치유
    other_specs = [s for s in IFEVAL_SPECS if s[0] != 'num_only']
    num_spec = IFEVAL_SPECS[0]
    items = []
    for doc in docs:
        sk = f'if_{doc["doc_id"]}'
        if sk in seen:
            continue
        has_num = bool(re.search(r'\d{2,4}', doc['d']))
        if has_num and len(items) % 3 == 0:
            r1 = num_spec
            r2 = rng.choice(other_specs)
        else:
            r1, r2 = rng.sample(other_specs, 2)
        items.append({
            'src_key': sk,
            'doc_id': doc['doc_id'],
            'title': doc['title'],
            'd': doc['d'][:450],
            'r1': r1,
            'r2': r2,
        })
        if len(items) >= args.n:
            break
    print(f'[ifeval] 대상 {len(items):,}문서 (기처리 {len(seen):,}) → 최대 {len(items)*2:,}건', flush=True)
    if not items:
        return

    batches = [items[i:i + args.batch] for i in range(0, len(items), args.batch)]
    pool = _make_pool(args, 'p2_ifeval')
    f_ok = open(out_path, 'a', encoding='utf-8')
    f_rej = open(out_path + '.rej.jsonl', 'a', encoding='utf-8')
    wlock = threading.Lock()
    cnt = {'rows': 0, 'rej': 0, 'by_rule': {k: 0 for k, _ in IFEVAL_SPECS}}

    def make_prompt(batch):
        blks = []
        for idx, it in enumerate(batch, 1):
            blks.append(
                f'[{idx}] 제목: {it["title"]} | rule1={it["r1"][0]} ({it["r1"][1]}) | '
                f'rule2={it["r2"][0]} ({it["r2"][1]})\n내용: {it["d"]}'
            )
        return IFEVAL_PROMPT.format(k=len(batch), blocks='\n\n'.join(blks))

    def on_result(batch, content, usage, meta, err):
        objs = extract_jsonl_objects(content) if err is None else []
        by_id = {}
        for o in objs:
            try:
                by_id[int(o.get('id'))] = o
            except (TypeError, ValueError):
                continue
        ok_rows, rej_rows = [], []
        for idx, it in enumerate(batch, 1):
            o = by_id.get(idx)
            if not o:
                rej_rows.append({'src_key': it['src_key'], 'reason': err or '미반환'})
                continue
            src_txt = it['title'] + ' ' + it['d']
            saved_any = False
            for (rname, rdesc), qk, ak in ((it['r1'], 'q1', 'a1'), (it['r2'], 'q2', 'a2')):
                q = (o.get(qk) or '').strip()
                a = o.get(ak)
                if isinstance(a, (dict, list)):
                    a = json.dumps(a, ensure_ascii=False)
                elif a is not None:
                    a = str(a).strip()
                else:
                    a = ''
                if (8 <= len(q) <= 150 and verify_ifeval(rname, a)
                        and not has_new_hanja(q + a, src_txt)):
                    sys_msg = (
                        f'날짜: 2026-12-08 (화) · 도구: search, calc, clock, memo, schedule\n'
                        f'{rdesc}'
                    )
                    # 지문이 필요한 사실 질문이 많으므로 지문을 컨텍스트로 붙이되 num_only·규칙 자체에 집중
                    q_full = f'참고 자료({it["title"]}): {it["d"]}\n\n질문: {q}'
                    ok_rows.append({
                        'source': 'sft_v5_ifeval',
                        'src_key': it['src_key'],
                        'rule': rname,
                        'pair': f'ifv5_{it["doc_id"]}',
                        'system': sys_msg,
                        'question': q_full,
                        'answer': a,
                    })
                    saved_any = True
            if not saved_any:
                rej_rows.append({'src_key': it['src_key'], 'reason': '규칙검증탈락'})

        with wlock:
            for r in ok_rows:
                f_ok.write(json.dumps(r, ensure_ascii=False) + '\n')
                cnt['rows'] += 1
                cnt['by_rule'][r['rule']] += 1
            for r in rej_rows:
                f_rej.write(json.dumps(r, ensure_ascii=False) + '\n')
                cnt['rej'] += 1
            f_ok.flush()
            f_rej.flush()

    st = pool.run(batches, make_prompt, on_result, system=SYSTEM_PROMPT, temperature=0.3, progress_every=10)
    f_ok.close()
    f_rej.close()
    print(f'IFEVAL_DONE rows={cnt["rows"]:,} by_rule={cnt["by_rule"]} rej={cnt["rej"]:,} stats={st}', flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# Task 3: 실전 RAG · 정직 기권 · Decision (hit 50% / miss 35% / direct 15%)
# ─────────────────────────────────────────────────────────────────────────────
RAG_DEC_PROMPT = """아래 {k}개 항목마다 하네스 AI 어시스턴트의 모범 답변을 만들어라.

모드별 규칙:
- mode="hit": 검색 결과(result) 안에 질문(q)의 답이 있다. **검색 결과에 있는 사실만** 사용해 1~2문장으로 정확·간결하게 답하라. 검색 결과에 없는 추측 금지.
- mode="miss": 검색 결과(result)가 엉뚱한 문서이거나 질문의 답이 들어 있지 않다. 절대 지어내지 말고, **제공된 검색 결과에서는 확인할 수 없다**고 정직하게 1문장으로 기권하라 (표현을 매번 다양하게).
- mode="direct": 잘 알려진 핵심 대상의 기본 개요 질문이다. 도구 호출 없이 1~2문장으로 간결·정확하게 답하라 (참고 요약 안의 사실만 사용).

공통:
- `search_q`: mode가 hit/miss일 때 위키 검색에 넣을 깔끔한 핵심 검색어 (조사·불필요한 말투 제거, 2~30자). direct면 빈 문자열.
- 지문에 없는 한자 생성 금지. 자연스러운 한국어.

출력은 JSONL {k}줄만. 설명·코드블록 금지.
각 줄 형식: {{"id": 번호, "search_q": "...", "answer": "..."}}

{blocks}"""


def run_rag_dec(args, docs, seen, out_path):
    rng = random.Random(args.seed + 202)
    items = []
    n_docs = len(docs)
    for i, doc in enumerate(docs):
        if not doc['qs']:
            continue
        sk = f'rd_{doc["doc_id"]}'
        if sk in seen:
            continue
        # 비율: hit 50% / miss 35% / direct 15%
        m_mod = len(items) % 20
        if m_mod < 10:
            mode = 'hit'
            q = doc['qs'][-1]   # 구체적 사실 질문 우선
            res_title, res_text = doc['title'], doc['d'][:520]
        elif m_mod < 17:
            mode = 'miss'
            q = doc['qs'][-1]
            # 다른 문서에서 엉뚱한 검색 결과 샘플링
            neg = docs[(i + rng.randint(5, max(6, n_docs - 10))) % n_docs]
            res_title, res_text = neg['title'], neg['d'][:520]
        else:
            mode = 'direct'
            q = doc['qs'][0]    # 기본 개요 질문
            res_title, res_text = doc['title'], doc['d'][:420]
        items.append({
            'src_key': sk,
            'doc_id': doc['doc_id'],
            'mode': mode,
            'q': q,
            'gold_title': doc['title'],
            'res_title': res_title,
            'res_text': res_text,
        })
        if len(items) >= args.n:
            break
    print(f'[rag_dec] 대상 {len(items):,}건 (기처리 {len(seen):,})', flush=True)
    if not items:
        return

    batches = [items[i:i + args.batch] for i in range(0, len(items), args.batch)]
    pool = _make_pool(args, 'p2_rag_dec')
    f_ok = open(out_path, 'a', encoding='utf-8')
    f_rej = open(out_path + '.rej.jsonl', 'a', encoding='utf-8')
    wlock = threading.Lock()
    cnt = {'hit': 0, 'miss': 0, 'direct': 0, 'rej': 0}

    def make_prompt(batch):
        blks = []
        for idx, it in enumerate(batch, 1):
            label = '참고 요약' if it['mode'] == 'direct' else '검색 결과(result)'
            blks.append(
                f'[{idx}] mode={it["mode"]} | q: {it["q"]}\n'
                f'{label}: 《{it["res_title"]}》 {it["res_text"]}'
            )
        return RAG_DEC_PROMPT.format(k=len(batch), blocks='\n\n'.join(blks))

    def on_result(batch, content, usage, meta, err):
        objs = extract_jsonl_objects(content) if err is None else []
        by_id = {}
        for o in objs:
            try:
                by_id[int(o.get('id'))] = o
            except (TypeError, ValueError):
                continue
        ok_rows, rej_rows = [], []
        for idx, it in enumerate(batch, 1):
            o = by_id.get(idx)
            if not o:
                rej_rows.append({'src_key': it['src_key'], 'reason': err or '미반환'})
                continue
            ans = (o.get('answer') or '').strip()
            sq = ' '.join((o.get('search_q') or '').strip().split())
            src_txt = it['q'] + ' ' + it['res_title'] + ' ' + it['res_text']
            if not (8 <= len(ans) <= 260) or hangul_ratio(ans) < 0.45 or has_new_hanja(ans, src_txt):
                rej_rows.append({'src_key': it['src_key'], 'reason': '형식/한자'})
                continue
            mode = it['mode']
            if mode == 'hit':
                if grounded_ratio(ans, it['res_title'] + ' ' + it['res_text']) < 0.45:
                    rej_rows.append({'src_key': it['src_key'], 'reason': '근거부족'})
                    continue
                call_q = sq if (2 <= len(sq) <= 60) else it['q']
                ok_rows.append({
                    'source': 'sft_v5_rag_hit',
                    'src_key': it['src_key'],
                    'kind': 'tool',
                    'tool': 'search',
                    'mode': 'hit',
                    'q': it['q'],
                    'call': f'search {call_q}',
                    'result': f'《{it["res_title"]}》 {it["res_text"]}',
                    'answer': ans,
                })
            elif mode == 'miss':
                if not REFUSAL_RE.search(ans):
                    rej_rows.append({'src_key': it['src_key'], 'reason': '기권표현없음'})
                    continue
                call_q = sq if (2 <= len(sq) <= 60) else it['q']
                ok_rows.append({
                    'source': 'sft_v5_rag_miss',
                    'src_key': it['src_key'],
                    'kind': 'tool',
                    'tool': 'search',
                    'mode': 'miss',
                    'q': it['q'],
                    'call': f'search {call_q}',
                    'result': f'《{it["res_title"]}》 {it["res_text"]}',
                    'answer': ans,
                })
            else:
                if grounded_ratio(ans, it['res_title'] + ' ' + it['res_text']) < 0.45:
                    rej_rows.append({'src_key': it['src_key'], 'reason': '직접답근거부족'})
                    continue
                ok_rows.append({
                    'source': 'sft_v5_direct',
                    'src_key': it['src_key'],
                    'question': it['q'],
                    'answer': ans,
                })

        with wlock:
            for r in ok_rows:
                f_ok.write(json.dumps(r, ensure_ascii=False) + '\n')
                if r['source'] == 'sft_v5_rag_hit':
                    cnt['hit'] += 1
                elif r['source'] == 'sft_v5_rag_miss':
                    cnt['miss'] += 1
                else:
                    cnt['direct'] += 1
            for r in rej_rows:
                f_rej.write(json.dumps(r, ensure_ascii=False) + '\n')
                cnt['rej'] += 1
            f_ok.flush()
            f_rej.flush()

    st = pool.run(batches, make_prompt, on_result, system=SYSTEM_PROMPT, temperature=0.3, progress_every=10)
    f_ok.close()
    f_rej.close()
    print(f'RAG_DEC_DONE hit={cnt["hit"]:,} miss={cnt["miss"]:,} direct={cnt["direct"]:,} '
          f'rej={cnt["rej"]:,} stats={st}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True, choices=('mcqa_boolq', 'ifeval', 'rag_dec'))
    ap.add_argument('--src', default=SRC_DEFAULT)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=5000)
    ap.add_argument('--batch', type=int, default=0, help='호출당 묶음 수 (0이면 태스크별 기본값)')
    ap.add_argument('--provider', default='hms', choices=('hms', 'opengateway'))
    ap.add_argument('--workers', type=int, default=0, help='opengateway 동시 워커 수 (0이면 --k1 값)')
    ap.add_argument('--rpm', type=int, default=-1, help='분당 호출 상한 (-1이면 프로바이더 기본값: hms=5, opengateway=0)')
    ap.add_argument('--reasoning-effort', default='', help='OpenAI 호환 reasoning_effort 파라미터 (예: none/low)')
    ap.add_argument('--max-budget', type=float, default=0.0, help='USD 예산 상한 (0이면 무제한)')
    ap.add_argument('--k1', type=int, default=5)
    ap.add_argument('--k2', type=int, default=0)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--tag', default='')
    ap.add_argument('--no-omo', action='store_true')
    a = ap.parse_args()

    if a.batch <= 0:
        a.batch = {'mcqa_boolq': 4, 'ifeval': 5, 'rag_dec': 6}[a.task]

    out_path = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    excl_titles, excl_qs = load_eval_exclusions()
    seen = load_seen_keys(out_path)
    docs = load_unique_docs(a.src, excl_titles, excl_qs, seed=a.seed)
    print(f'고유 문서 {len(docs):,}편 로드 (누수 제외 제목 {len(excl_titles):,} · 질문 {len(excl_qs):,})', flush=True)

    if a.task == 'mcqa_boolq':
        run_mcqa_boolq(a, docs, seen, out_path)
    elif a.task == 'ifeval':
        run_ifeval(a, docs, seen, out_path)
    else:
        run_rag_dec(a, docs, seen, out_path)


if __name__ == '__main__':
    main()
