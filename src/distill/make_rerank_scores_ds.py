"""Phase 1B — 리랭커 Listwise Soft-KL 증류용 0~10 연속 점수 채점기 (notes/49).

    .venv/bin/python -u src/distill/make_rerank_scores_ds.py \
        --in data/rerank75/val.jsonl --out data/rerank_v2/pilot_scores.jsonl --limit 20    # 1분 파일럿
    .venv/bin/python -u src/distill/make_rerank_scores_ds.py \
        --in data/rerank75/train.jsonl --out data/rerank_v2/train_scored.jsonl            # 전량 채점

특징:
  - 기존 8후보 그룹(cands[0..7])에 대해 후보 순서를 결정적 셔플한 뒤 deepseek-v4.1-flash-free에
    각 후보의 질의 관련도를 0~10 정수로 채점하게 하고, 원래 순서로 되돌려 scores 필드로 저장한다.
    (셔플로 LLM의 0번 위치 편향을 제거하고, 기존 cands[0] 휴리스틱 정답과의 맹검 일치율도 측정한다.)
  - 1회 호출당 2그룹 배치 패킹 → 그룹당 출력 ~25토큰으로 출력 TPS 극대화.
  - 키1 최대 4칸 + 키2 최대 5칸 (HMSPool) + 가상 omo 세션 자동 로깅.
  - 평가셋(wiki_gold_eval_v2 · Set B · rag_eval · KoSimpleQA) 누수 차단 + gid 기준 완전 이어쓰기.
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

SYSTEM_PROMPT = (
    '너는 한국어 검색 리랭킹 평가자다. '
    '설명이나 코드블록 없이 요청한 JSONL 줄만 정확히 출력하라.'
)

USER_TEMPLATE = """아래 검색 평가 문제 {k}개마다, 질문에 대해 후보 문단 0~{g_last}번이 답을 얼마나 잘 담고 있는지 각각 0~10 정수로 채점하라.

채점 기준:
- 9~10: 질문의 정답이 문단에 명확하고 직접적으로 들어 있음
- 6~8: 정답 단서가 대부분 있으나 일부 불완전하거나 간접적임
- 3~5: 같은 주제/대상이지만 질문이 묻는 구체적 답은 없음 (개요·배경만)
- 0~2: 다른 대상이거나 질문과 무관함

주의:
- 후보 순서에 편향되지 말고 문단 내용만 보고 채점하라.
- 질문이 대명사("그 사람", "그 제도")만 있어 대상이 불명확해도 문단 내용과 맞으면 점수를 주되, 전혀 안 맞으면 0점을 줘라.

출력은 JSONL {k}줄만. 설명·코드블록 금지.
각 줄 형식: {{"id": 문제번호, "scores": [s0, s1, ..., s{g_last}]}} (정수 {g}개)

{groups}"""


def extract_jsonl_objects(text):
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


def load_seen_gids(out_path):
    seen = set()
    for p in (out_path, out_path + '.rej.jsonl'):
        if not os.path.isfile(p):
            continue
        for line in open(p, encoding='utf-8'):
            try:
                d = json.loads(line)
                if 'gid' in d:
                    seen.add(int(d['gid']))
            except ValueError:
                continue
    return seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='in_path', required=True, help='입력 8후보 그룹 JSONL (예: data/rerank75/train.jsonl)')
    ap.add_argument('--out', required=True, help='출력 Soft-KL 점수 JSONL')
    ap.add_argument('--limit', type=int, default=0, help='앞 N그룹만 처리 (0이면 전량)')
    ap.add_argument('--batch-groups', type=int, default=2, help='호출당 묶을 그룹 수')
    ap.add_argument('--cand-chars', type=int, default=340, help='프롬프트에 보여 줄 후보 문단 최대 글자 수')
    ap.add_argument('--provider', default='hms', choices=('hms', 'opengateway'))
    ap.add_argument('--workers', type=int, default=0, help='opengateway 동시 워커 수 (0이면 --k1 값)')
    ap.add_argument('--rpm', type=int, default=-1, help='분당 호출 상한 (-1이면 프로바이더 기본값)')
    ap.add_argument('--reasoning-effort', default='', help='reasoning_effort 파라미터 (예: none/low)')
    ap.add_argument('--max-budget', type=float, default=0.0, help='USD 예산 상한 (0이면 무제한)')
    ap.add_argument('--k1', type=int, default=5, help='키1 동시 칸 (최대 5)')
    ap.add_argument('--k2', type=int, default=0, help='키2 동시 칸 (기본 0, 미사용)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default='p1b_rerank')
    ap.add_argument('--no-omo', action='store_true')
    a = ap.parse_args()

    in_path = a.in_path if os.path.isabs(a.in_path) else os.path.join(ROOT, a.in_path)
    out_path = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    excl_titles, excl_qs = load_eval_exclusions()
    seen = load_seen_gids(out_path)

    rows = []
    skipped_leak = 0
    with open(in_path, encoding='utf-8') as f:
        for gid, line in enumerate(f):
            if a.limit and gid >= a.limit:
                break
            if gid in seen:
                continue
            r = json.loads(line)
            if r.get('gold_title') in excl_titles or (r.get('q') or '').strip() in excl_qs:
                skipped_leak += 1
                continue
            r['gid'] = gid
            rows.append(r)

    print(f'입력 {in_path} → 미처리 {len(rows):,}그룹 (기처리 {len(seen):,} · 누수제외 {skipped_leak})', flush=True)
    if not rows:
        print('처리할 새 그룹이 없습니다.')
        return

    G = len(rows[0]['cands'])
    assert all(len(r['cands']) == G for r in rows), '후보 수 불일치'

    # 각 그룹별 결정적 셔플 순서 생성 (위치 편향 제거)
    items = []
    for r in rows:
        perm = list(range(G))
        random.Random(a.seed * 1000003 + r['gid']).shuffle(perm)
        items.append((r, perm))

    batches = [items[i:i + a.batch_groups] for i in range(0, len(items), a.batch_groups)]
    extra = {'reasoning_effort': a.reasoning_effort} if a.reasoning_effort else None
    pool = HMSPool(
        k1_slots=a.k1, k2_slots=a.k2, tag=a.tag, log_omo=not a.no_omo,
        provider=a.provider, workers=a.workers or None,
        rpm=a.rpm if a.rpm >= 0 else None, extra_body=extra,
        max_budget_usd=a.max_budget or None,
    )
    print(f'Phase 1B 시작: {len(batches):,}호출 (호출당 {a.batch_groups}그룹, G={G}) · slots={pool.slots}', flush=True)

    f_ok = open(out_path, 'a', encoding='utf-8')
    f_rej = open(out_path + '.rej.jsonl', 'a', encoding='utf-8')
    wlock = threading.Lock()
    cnt = {'ok': 0, 'rej': 0, 'gold_top': 0, 'flat_or_zero': 0}

    def make_prompt(batch):
        blocks = []
        for idx, (r, perm) in enumerate(batch, 1):
            clines = [f'### 문제 {idx}', f'질문: {r["q"]}']
            for shown_i, orig_i in enumerate(perm):
                c = r['cands'][orig_i]
                body = ' '.join((c.get('text') or '').split())[:a.cand_chars]
                clines.append(f'[{shown_i}] {c.get("title", "")} — {body}')
            blocks.append('\n'.join(clines))
        return USER_TEMPLATE.format(k=len(batch), g=G, g_last=G - 1, groups='\n\n'.join(blocks))

    def on_result(batch, content, usage, meta, err):
        objs = extract_jsonl_objects(content) if err is None else []
        by_id = {}
        for o in objs:
            try:
                by_id[int(o.get('id'))] = o
            except (TypeError, ValueError):
                continue
        ok_rows, rej_rows = [], []
        for idx, (r, perm) in enumerate(batch, 1):
            o = by_id.get(idx)
            if not o or not isinstance(o.get('scores'), list) or len(o['scores']) != G:
                rej_rows.append({'gid': r['gid'], 'reason': err or '형식불일치', 'raw': o})
                continue
            try:
                shuf_sc = [max(0.0, min(10.0, float(x))) for x in o['scores']]
            except (TypeError, ValueError):
                rej_rows.append({'gid': r['gid'], 'reason': '숫자파싱실패', 'raw': o})
                continue
            # 원래 후보 순서(0..G-1)로 복원
            orig_sc = [0.0] * G
            for shown_i, orig_i in enumerate(perm):
                orig_sc[orig_i] = shuf_sc[shown_i]
            mx, mn = max(orig_sc), min(orig_sc)
            if mx < 2.0 or mx <= mn:
                rej_rows.append({'gid': r['gid'], 'reason': '변별없음', 'scores': orig_sc, 'q': r['q']})
                continue
            out_row = dict(r)
            out_row['scores'] = orig_sc
            ok_rows.append(out_row)

        with wlock:
            for r in ok_rows:
                f_ok.write(json.dumps(r, ensure_ascii=False) + '\n')
                cnt['ok'] += 1
                if r['scores'][0] >= max(r['scores']) - 1e-6:
                    cnt['gold_top'] += 1
            for r in rej_rows:
                f_rej.write(json.dumps(r, ensure_ascii=False) + '\n')
                cnt['rej'] += 1
                if r.get('reason') == '변별없음':
                    cnt['flat_or_zero'] += 1
            f_ok.flush()
            f_rej.flush()

    st = pool.run(batches, make_prompt, on_result, system=SYSTEM_PROMPT, temperature=0.0, progress_every=10)
    f_ok.close()
    f_rej.close()
    agree = 100.0 * cnt['gold_top'] / max(1, cnt['ok'])
    print(f'P1B_DONE ok={cnt["ok"]:,} (맹검 cands[0] 1위 일치 {agree:.1f}%) · rej={cnt["rej"]:,} '
          f'(변별없음 {cnt["flat_or_zero"]:,}) · stats={st} · omo={pool.logger._path}', flush=True)


if __name__ == '__main__':
    main()
