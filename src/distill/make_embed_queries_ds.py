"""Phase 1A — 400M 임베딩 v2용 자연어 한국어 검색 질의 대량 증류 (notes/49).

    .venv/bin/python -u src/distill/make_embed_queries_ds.py --n-docs 60 --out data/embed_v2/pilot_queries.jsonl   # 1분 파일럿
    .venv/bin/python -u src/distill/make_embed_queries_ds.py --n-docs 150000 --out data/embed_v2/ds_queries.jsonl  # 본 수집 (~30만 쌍)

특징:
  - 키1 최대 4칸 + 키2 최대 5칸 (HMSPool) + 가상 omo 세션 자동 로깅.
  - 1회 호출당 문서 12편 배치 패킹 → 편당 질의 2개(총 24질의, 질의당 출력 ~17토큰)로 출력 TPS 극대화.
  - 긴 문서(summary) 비중 55% + 토막글 45% 층화 추출 (기존 400M 임베딩의 긴 문서 R@1 54.8% 병목 저격).
  - 평가셋(wiki_gold_eval_v2 · Set B · rag_eval · KoSimpleQA) 정답 제목·질문 자동 누수 차단.
  - doc_id 기준 완전 이어쓰기(resume).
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
from make_embed_pairs import DOC_CHARS, has_title                 # noqa: E402

SRC_DEFAULT = os.path.join(ROOT, 'data/wikisum/embed_input.jsonl')
OUT_DEFAULT = os.path.join(ROOT, 'data/embed_v2/ds_queries.jsonl')

META_BAD = re.compile(r'이\s*문서|위\s*글|해당\s*문서|본문에서|제시된|설명된\s*바')
HANJA = re.compile(r'[\u4e00-\u9fff]')

SYSTEM_PROMPT = (
    '너는 한국어 검색 엔진 학습 데이터 생성기다. '
    '설명이나 코드블록 없이 요청한 JSONL 줄만 정확히 출력하라.'
)

USER_TEMPLATE = """아래 한국어 위키백과 문서 {k}편마다, 실제 사용자가 이 문서를 찾으려고 검색창이나 AI에게 물어볼 법한 자연어 질문 2개(q1, q2)를 만들어라.

규칙:
- q1: 문서의 핵심 대상(제목 또는 별칭)이 무엇인지/누구인지 묻는 자연스러운 질문.
- q2: 본문 속 구체적 사실(연도·인물·장소·원인·특징·기록 등)을 묻는 질문. 반드시 질문만 보고도 어느 대상에 대한 질문인지 알 수 있게 대상 이름(제목 핵심어)을 포함하라.
- 반말·존댓말·구어체·검색형 질문을 자연스럽게 섞어라.
- "이 문서", "위 글", "본문" 같은 메타 표현 금지. 본문에 없는 한자·외국어 생성 금지.
- 본문이 너무 짧아 2개가 어색하면 q2는 빈 문자열("")로 둬라.

출력은 JSONL {k}줄만. 다른 말·코드블록 금지.
각 줄 형식: {{"id": 번호, "q1": "...", "q2": "..."}}

{docs}"""


def hangul_ratio(s):
    letters = re.findall(r'[가-힣A-Za-z]', s or '')
    return sum('가' <= c <= '힣' for c in letters) / max(1, len(letters))


def clean_query(q, title, text, eval_qs):
    if not isinstance(q, str):
        return None, '형식'
    q = ' '.join(q.strip().split())
    if not (6 <= len(q) <= 110):
        return None, '길이'
    if hangul_ratio(q) < 0.45:
        return None, '한글비율'
    if META_BAD.search(q):
        return None, '메타표현'
    src_hanja = set(HANJA.findall((title or '') + ' ' + (text or '')))
    if any(c not in src_hanja for c in HANJA.findall(q)):
        return None, '없는한자'
    if q in eval_qs:
        return None, '평가질문중복'
    return q, None


def extract_jsonl_objects(text):
    """모델 출력에서 JSON 객체 줄들을 관대하게 파싱한다."""
    out = []
    if not text:
        return out
    cleaned = re.sub(r'^```[a-zA-Z]*\s*|\s*```$', '', text.strip(), flags=re.M)
    for line in cleaned.splitlines():
        line = line.strip()
        if not line or '{' not in line:
            continue
        s = line.find('{')
        e = line.rfind('}')
        if s >= 0 and e > s:
            try:
                obj = json.loads(line[s:e + 1])
                if isinstance(obj, dict):
                    out.append(obj)
            except ValueError:
                continue
    return out


def load_seen_doc_ids(out_path):
    seen = set()
    for p in (out_path, out_path + '.rej.jsonl'):
        if not os.path.isfile(p):
            continue
        for line in open(p, encoding='utf-8'):
            try:
                d = json.loads(line)
                if 'doc_id' in d:
                    seen.add(int(d['doc_id']))
            except ValueError:
                continue
    return seen


def sample_docs(src_path, n_docs, summary_ratio, seed, excl_titles, seen_ids):
    sums, others = [], []
    with open(src_path, encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            did = int(r['id'])
            title = r.get('title', '').strip()
            text = (r.get('text') or '').strip()
            if not title or len(text) < 40:
                continue
            if title in excl_titles or did in seen_ids:
                continue
            item = {'doc_id': did, 'title': title, 'kind': r.get('kind', 'raw'), 'text': text}
            if r.get('kind') == 'summary':
                sums.append(item)
            else:
                others.append(item)
    rng = random.Random(seed)
    rng.shuffle(sums)
    rng.shuffle(others)
    n_sum = min(len(sums), int(round(n_docs * summary_ratio)))
    n_oth = min(len(others), n_docs - n_sum)
    if n_sum + n_oth < n_docs:
        n_sum = min(len(sums), n_docs - n_oth)
    picked = sums[:n_sum] + others[:n_oth]
    rng.shuffle(picked)
    return picked, len(sums), len(others)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=SRC_DEFAULT)
    ap.add_argument('--out', default=OUT_DEFAULT)
    ap.add_argument('--n-docs', type=int, default=150000, help='처리할 위키 문서 수 (문서당 최대 2질의)')
    ap.add_argument('--batch-docs', type=int, default=12, help='호출당 묶을 문서 수')
    ap.add_argument('--summary-ratio', type=float, default=0.55, help='긴 문서(summary) 비중')
    ap.add_argument('--k1', type=int, default=5, help='키1 동시 칸 (최대 5)')
    ap.add_argument('--k2', type=int, default=0, help='키2 동시 칸 (기본 0, 미사용)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--tag', default='p1a_embed')
    ap.add_argument('--no-omo', action='store_true')
    a = ap.parse_args()

    out_path = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    excl_titles, excl_qs = load_eval_exclusions()
    seen = load_seen_doc_ids(out_path)
    docs, avail_sum, avail_oth = sample_docs(a.src, a.n_docs, a.summary_ratio, a.seed, excl_titles, seen)
    print(f'대상 문서 {len(docs):,}편 (가용 summary {avail_sum:,} · 기타 {avail_oth:,} · 기처리 {len(seen):,} · '
          f'제외 제목 {len(excl_titles):,})', flush=True)
    if not docs:
        print('처리할 새 문서가 없습니다.')
        return

    batches = [docs[i:i + a.batch_docs] for i in range(0, len(docs), a.batch_docs)]
    pool = HMSPool(k1_slots=a.k1, k2_slots=a.k2, tag=a.tag, log_omo=not a.no_omo)
    print(f'Phase 1A 시작: {len(batches):,}호출 (호출당 {a.batch_docs}편) · slots={pool.slots} · out={out_path}', flush=True)

    f_ok = open(out_path, 'a', encoding='utf-8')
    f_rej = open(out_path + '.rej.jsonl', 'a', encoding='utf-8')
    wlock = threading.Lock()
    cnt = {'pairs': 0, 'has_title': 0, 'rej_docs': 0, 'parse_miss': 0}

    def make_prompt(batch):
        lines = []
        for idx, d in enumerate(batch, 1):
            snippet = ' '.join(d['text'].split())[:360]
            lines.append(f'[{idx}] 제목: {d["title"]}\n내용: {snippet}')
        return USER_TEMPLATE.format(k=len(batch), docs='\n\n'.join(lines))

    def on_result(batch, content, usage, meta, err):
        objs = extract_jsonl_objects(content) if err is None else []
        by_id = {}
        for o in objs:
            try:
                by_id[int(o.get('id'))] = o
            except (TypeError, ValueError):
                continue
        ok_rows, rej_rows = [], []
        for idx, d in enumerate(batch, 1):
            o = by_id.get(idx)
            if not o:
                rej_rows.append({'doc_id': d['doc_id'], 'title': d['title'], 'reason': err or '미반환'})
                continue
            saved_any = False
            for qk in ('q1', 'q2'):
                raw_q = o.get(qk)
                if not raw_q or not str(raw_q).strip():
                    continue
                q, why = clean_query(raw_q, d['title'], d['text'], excl_qs)
                if why is None:
                    ht = bool(has_title(q, d['title']))
                    ok_rows.append({
                        'doc_id': d['doc_id'],
                        'q': q,
                        'd': d['text'][:DOC_CHARS],
                        'title': d['title'],
                        'kind': d['kind'],
                        'has_title': ht,
                        'qtype': qk,
                        'src': 'ds_v2',
                    })
                    saved_any = True
            if not saved_any:
                rej_rows.append({'doc_id': d['doc_id'], 'title': d['title'], 'reason': '필터탈락', 'raw': o})

        with wlock:
            for r in ok_rows:
                f_ok.write(json.dumps(r, ensure_ascii=False) + '\n')
                cnt['pairs'] += 1
                cnt['has_title'] += int(r['has_title'])
            for r in rej_rows:
                f_rej.write(json.dumps(r, ensure_ascii=False) + '\n')
                cnt['rej_docs'] += 1
                if r.get('reason') == '미반환':
                    cnt['parse_miss'] += 1
            f_ok.flush()
            f_rej.flush()

    st = pool.run(batches, make_prompt, on_result, system=SYSTEM_PROMPT, temperature=0.4, progress_every=10)
    f_ok.close()
    f_rej.close()
    ht_pct = 100.0 * cnt['has_title'] / max(1, cnt['pairs'])
    print(f'P1A_DONE pairs={cnt["pairs"]:,} (has_title {ht_pct:.1f}%) · rej_docs={cnt["rej_docs"]:,} '
          f'(parse_miss {cnt["parse_miss"]:,}) · stats={st} · omo={pool.logger._path}', flush=True)


if __name__ == '__main__':
    main()
