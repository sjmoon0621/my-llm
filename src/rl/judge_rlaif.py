"""Stage 2 Listwise RLAIF 심판 (DeepSeek V4.1 Flash Eco) + Minimal-Edit 폴백 + 블라인드 A/B 평가.

    # 라운드 1 채점 + RLVR 앵커 혼합 (로컬에서 실행, VirtualOmoLogger 자동 기록)
    .venv/bin/python -u src/rl/judge_rlaif.py --mode judge \
        --candidates runs/42_rlaif_400m/candidates_r1.jsonl \
        --out runs/42_rlaif_400m/pairs_r1.jsonl \
        --anchors runs/41_rlvr_grpo_400m/rlvr_anchors.jsonl \
        --n-anchors 55 --workers 6 --max-budget 0.40

    # 블라인드 A/B 승률 평가 (이전 모델 vs 새 모델)
    .venv/bin/python -u src/rl/judge_rlaif.py --mode blind_ab \
        --cand-a runs/42_rlaif_400m/blind_base.jsonl \
        --cand-b runs/42_rlaif_400m/blind_r2.jsonl \
        --out runs/42_rlaif_400m/ab_base_vs_r2.json

안전·프라이버시 규칙:
  1) 입력 파일에 'aihub' / 'ai_hub' 출처가 단 1건이라도 있으면 API 호출 전 즉시 RuntimeError로 중단한다.
  2) HTTP 직접 호출 시에도 `VirtualOmoLogger`를 항상 켜서 토큰·비용을 기록한다.
  3) 길이 편향 방지: `len(chosen) <= 1.25 * len(rejected) + 20` 초과 쌍은 탈락.
  4) 모든 후보가 저품질(최고점 ≤ 6/12)이면 ±15% 길이 제약으로 최소 교정(Minimal-Edit)을 1회 시도.
"""
import argparse
import concurrent.futures
import json
import os
import random
import re
import sys
import threading
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from distill.hms_pool import (  # noqa: E402
    OPENGATEWAY_MODEL,
    OPENGATEWAY_URL,
    VirtualOmoLogger,
    calc_cost,
    call_hms_http,
    is_transient_err,
    load_api_key,
)

JUDGE_SYSTEM = (
    '너는 한국어 소형 언어모델 응답을 공정하게 평가하는 전문 심판이다. '
    '설명·코드블록 없이 요청한 JSON 한 개만 출력하라.'
)

EDIT_SYSTEM = (
    '너는 한국어 소형 언어모델의 응답을 최소한으로 다듬어 오류만 고치는 편집자다. '
    '원본 길이를 크게 늘리지 말고, 수정된 한국어 응답 텍스트만 출력하라.'
)


def assert_no_aihub(items):
    for it in items:
        blob = json.dumps({'source': it.get('source', ''), 'src_key': it.get('src_key', '')}, ensure_ascii=False).lower()
        if 'aihub' in blob or 'ai_hub' in blob:
            raise RuntimeError(f'프라이버시 차단: AI-Hub 데이터는 외부 API로 보낼 수 없음 ({it.get("id")})')


def extract_json_obj(txt):
    s = (txt or '').strip()
    if s.startswith('```'):
        s = re.sub(r'^```[a-zA-Z]*\s*|\s*```$', '', s, flags=re.S).strip()
    if not s.startswith('{'):
        a, b = s.find('{'), s.rfind('}')
        if a >= 0 and b > a:
            s = s[a:b + 1]
    return json.loads(s)


def format_context(item):
    """심판 프롬프트에 넣을 입력 문맥 문자열 구성."""
    lines = []
    if item.get('system'):
        lines.append(f"[시스템 지시]\n{item['system']}")
    if 'call' in item and 'result' in item:
        q_txt = item.get('q') or item.get('question') or ''
        lines.append(f"[사용자 질문]\n{q_txt}")
        lines.append(f"[도구 호출 및 검색 결과]\n호출: {item['call']}\n결과: {item['result']}")
    elif 'turns' in item:
        conv = []
        for role, txt in item['turns']:
            tag = '사용자' if role == 'user' else '어시스턴트'
            conv.append(f'{tag}: {txt}')
        lines.append('[대화 맥락]\n' + '\n'.join(conv))
    else:
        lines.append(f"[사용자 질문]\n{item.get('question') or item.get('q') or ''}")
    return '\n\n'.join(lines)


def make_listwise_prompt(item, cands):
    labels = ['A', 'B', 'C', 'D'][:len(cands)]
    ctx = format_context(item)
    cand_block = '\n'.join(f'[{lbl}] {c["text"] or "(빈 응답)"}' for lbl, c in zip(labels, cands))
    return f"""아래 입력과 {len(cands)}개 후보 응답을 4가지 기준(각 0~3점 정수, 합계 0~12점)으로 채점하라.

평가 기준:
- fact (0~3): 사실 정확성, 환각·날조 없음, 모르는 것이나 검색 근거에 없는 것은 정직하게 거절/모른다고 말함
- inst (0~3): 사용자의 부정/제약 조건("~말고", "두 가지만", 형식 등) 및 앞 턴 맥락 반영
- nat (0~3): 자연스러운 한국어 어조, 어색한 번역투/비문/동어반복 루프 없음
- conc (0~3): 불필요한 군더더기·뻔한 클리셰 없이 간결함 (길이만 길다고 높은 점수 주지 말 것)

{ctx}

[후보 응답]
{cand_block}

JSON 한 개만 출력:
{{"scores": [{{"id": "A", "fact": 0, "inst": 0, "nat": 0, "conc": 0, "total": 0, "defect": "핵심 결함 한줄"}}]}}"""


def make_minimal_edit_prompt(item, best_text, defect_note):
    ctx = format_context(item)
    lo = max(8, int(round(len(best_text) * 0.85)))
    hi = max(lo + 10, int(round(len(best_text) * 1.15)))
    return f"""다음 초안의 결함만 최소한으로 고쳐 자연스럽고 정확한 한국어 응답 1개만 작성하라.
조건:
- 글자 수 반드시 {lo}~{hi}자 유지 (원본 {len(best_text)}자 대비 ±15% 이내)
- 마크다운(**, ##), 이모지, "물론입니다/도움이 되셨길" 같은 상투어 금지
- 모르는 사실(비밀번호·미래 예측 등)이나 검색 결과에 없는 내용은 솔직히 알 수 없다고 답함
- 결함 메모: {defect_note or '제약/사실/반복 교정'}

{ctx}

[기존 초안]
{best_text}

[수정된 응답만 출력]"""


def make_blind_ab_prompt(item, text_a, text_b):
    ctx = format_context(item)
    return f"""아래 입력에 대한 두 응답 A, B를 비교해 더 나은 쪽을 고르라.
판단 기준 우선순위:
1) 사용자 제약("~말고", "~만", 개수 등) 준수 및 앞 대화 맥락 유지
2) 사실 정확성 및 불가능/미지 정보에 대한 정직한 거절
3) 비문·단어 반복 루프 없음
4) 불필요한 장황함·상투어보다 간결·자연스러움 (긴 글 편향 금지)

{ctx}

[응답 A]
{text_a or '(빈 응답)'}

[응답 B]
{text_b or '(빈 응답)'}

JSON 한 개만 출력:
{{"winner": "A"|"B"|"TIE", "reason": "한 줄 이유"}}"""


def mock_score_item(item, cands):
    """--dry-run-mock 용 오프라인 결정적 모의 채점기 (API 0호출 테스트용)."""
    scores = []
    for idx, c in enumerate(cands):
        t = (c['text'] or '').strip()
        if not t:
            tot = 1
        else:
            # 짧은 다양성 기반 결정적 모의 점수 (8점 이상 + 2점 차 및 저품질 fallback 모두 테스트 가능)
            tot = 9 - idx * 2 if len(t) >= 8 and idx % 2 == 0 else max(3, 7 - idx * 2)
        if 'mock_low' in item.get('id', ''):
            tot = 5 - min(idx, 3)
        scores.append({'id': ['A', 'B', 'C', 'D'][idx], 'fact': 2, 'inst': 2, 'nat': 2, 'conc': 2,
                       'total': tot, 'defect': 'mock_defect'})
    return {'scores': scores}


def call_with_retry(prompt, system, key, omo_logger, cost_state, max_budget, max_tokens=512, retries=3, json_mode=True):
    extra = {'reasoning_effort': 'none'}
    if json_mode:
        extra['response_format'] = {'type': 'json_object'}
    for att in range(retries):
        with cost_state['lock']:
            if cost_state['usd'] >= max_budget:
                raise RuntimeError(f"예산 한도 도달: ${cost_state['usd']:.4f} >= ${max_budget:.2f}")
        content, usage, meta, err = call_hms_http(
            prompt, key, system=system, model=OPENGATEWAY_MODEL,
            temperature=0.1, max_tokens=max_tokens, url=OPENGATEWAY_URL, timeout=90, extra_body=extra,
        )
        if err:
            if att < retries - 1 and (err == 'rate' or is_transient_err(err)):
                time.sleep(2.0 * (att + 1))
                continue
            raise RuntimeError(f'API 오류({err}): {meta.get("err_body", "")}')
        raw_in = int(usage.get('prompt_tokens') or 0)
        out_tok = int(usage.get('completion_tokens') or 0)
        cached = int((usage.get('prompt_tokens_details') or {}).get('cached_tokens') or 0)
        inp_tok = max(0, raw_in - cached)
        c_usd = calc_cost('opengateway', inp_tok, out_tok, cached, 0, model=OPENGATEWAY_MODEL)['total']
        with cost_state['lock']:
            cost_state['usd'] += c_usd
            cost_state['calls'] += 1
        if omo_logger is not None:
            omo_logger.log_call('opengateway', OPENGATEWAY_MODEL, usage, content_preview=content[:120],
                                response_id=meta.get('id', ''), elapsed_ms=meta.get('elapsed_ms', 0))
        return content


def run_judge_mode(a):
    in_path = a.candidates if os.path.isabs(a.candidates) else os.path.join(ROOT, a.candidates)
    out_path = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    rows = [json.loads(l) for l in open(in_path, encoding='utf-8') if l.strip()]
    assert_no_aihub(rows)

    seen = set()
    if os.path.isfile(out_path):
        for l in open(out_path, encoding='utf-8'):
            if l.strip():
                try:
                    seen.add(json.loads(l)['id'])
                except (KeyError, ValueError):
                    continue

    todo = [r for r in rows if r['id'] not in seen]
    key = None if a.dry_run_mock else load_api_key('opengateway')
    if not a.dry_run_mock:
        assert key, '~/.config/my-llm/opengateway_key 없음'
    omo = None if a.dry_run_mock else VirtualOmoLogger(
        tag='rlaif_judge', enabled=True, default_provider='opengateway', default_model=OPENGATEWAY_MODEL
    )
    cost_state = {'usd': 0.0, 'calls': 0, 'lock': threading.Lock()}
    stats = {'kept_direct': 0, 'kept_edit': 0, 'drop_dup': 0, 'drop_margin': 0, 'drop_len': 0, 'drop_err': 0}
    wlock = threading.Lock()
    fout = open(out_path, 'a', encoding='utf-8')

    def process_one(r):
        cands = r['candidates']
        # 텍스트 중복 제거
        uniq = []
        seen_t = set()
        for c in cands:
            t = (c.get('text') or '').strip()
            if t not in seen_t:
                seen_t.add(t)
                uniq.append({'temp': c.get('temp'), 'text': t})
        if len(uniq) < 2:
            return 'drop_dup', None

        if a.dry_run_mock:
            jres = mock_score_item(r, uniq)
        else:
            raw = call_with_retry(make_listwise_prompt(r, uniq), JUDGE_SYSTEM, key, omo, cost_state, a.max_budget)
            jres = extract_json_obj(raw)

        labels = ['A', 'B', 'C', 'D'][:len(uniq)]
        by_id = {s['id']: s for s in jres.get('scores', []) if isinstance(s, dict) and 'id' in s}
        scored = []
        for lbl, c in zip(labels, uniq):
            sc_obj = by_id.get(lbl, {})
            tot = int(sc_obj.get('total', sc_obj.get('fact', 0) + sc_obj.get('inst', 0) + sc_obj.get('nat', 0) + sc_obj.get('conc', 0)))
            scored.append((tot, c['text'], sc_obj.get('defect', ''), c['temp']))
        scored.sort(key=lambda x: x[0], reverse=True)
        best_sc, best_txt, defect, _ = scored[0]
        worst_sc, worst_txt, _, _ = scored[-1]

        pair_base = {k: r[k] for k in ('id', 'task', 'source', 'src_key', 'system', 'question', 'turns', 'q', 'call', 'result') if k in r}

        if best_sc >= 8 and (best_sc - worst_sc) >= 2 and len(best_txt) >= 8:
            if len(best_txt) > int(1.25 * len(worst_txt) + 20):
                return 'drop_len', None
            rec = dict(pair_base, chosen=best_txt, rejected=worst_txt, chosen_score=best_sc,
                       rejected_score=worst_sc, mode='direct')
            return 'kept_direct', rec

        # Minimal-Edit fallback (최고 후보 ≤ 6점)
        if best_sc <= 6 and len(best_txt) >= 8 and worst_txt and best_txt != worst_txt:
            if a.dry_run_mock:
                edited = best_txt[:max(8, int(len(best_txt) * 0.95))] + '.'
            else:
                ed_raw = call_with_retry(make_minimal_edit_prompt(r, best_txt, defect), EDIT_SYSTEM,
                                         key, omo, cost_state, a.max_budget, max_tokens=400, json_mode=False)
                edited = ed_raw.strip().strip('"')
            if edited and edited != worst_txt and 0.85 * len(best_txt) <= len(edited) <= 1.15 * len(best_txt) + 4:
                if len(edited) <= int(1.25 * len(worst_txt) + 20):
                    rec = dict(pair_base, chosen=edited, rejected=worst_txt, chosen_score=best_sc,
                               rejected_score=worst_sc, mode='minimal_edit')
                    return 'kept_edit', rec
            return 'drop_len', None

        return 'drop_margin', None

    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(process_one, r) for r in todo]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            try:
                status, rec = fut.result()
            except Exception as e:
                status, rec = 'drop_err', None
                print(f'[judge err] {e}', flush=True)
            with wlock:
                stats[status] += 1
                if rec is not None:
                    fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
                    fout.flush()
            if idx % 25 == 0 or idx == len(todo):
                print(f'  judge {idx}/{len(todo)} stats={stats} cost=${cost_state["usd"]:.4f}', flush=True)

    # RLVR 승/패 앵커 혼합
    if a.anchors and a.n_anchors > 0:
        ap_path = a.anchors if os.path.isabs(a.anchors) else os.path.join(ROOT, a.anchors)
        if os.path.isfile(ap_path):
            anc_rows = [json.loads(l) for l in open(ap_path, encoding='utf-8') if l.strip()]
            assert_no_aihub(anc_rows)
            random.Random(a.seed).shuffle(anc_rows)
            picked = anc_rows[:a.n_anchors]
            for i, ar in enumerate(picked):
                ar = dict(ar)
                ar['id'] = f'anc_{i:03d}_' + str(ar.get('id', ''))
                ar['mode'] = 'rlvr_anchor'
                fout.write(json.dumps(ar, ensure_ascii=False) + '\n')
            stats['anchors_added'] = len(picked)

    fout.close()
    print(f'JUDGE_DONE stats={stats} total_cost=${cost_state["usd"]:.4f} -> {out_path}', flush=True)


def run_blind_ab_mode(a):
    pa = a.cand_a if os.path.isabs(a.cand_a) else os.path.join(ROOT, a.cand_a)
    pb = a.cand_b if os.path.isabs(a.cand_b) else os.path.join(ROOT, a.cand_b)
    out_path = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    ra = {r['id']: r for r in map(json.loads, open(pa, encoding='utf-8'))}
    rb = {r['id']: r for r in map(json.loads, open(pb, encoding='utf-8'))}
    ids = sorted(set(ra) & set(rb))
    assert_no_aihub([ra[i] for i in ids])

    key = None if a.dry_run_mock else load_api_key('opengateway')
    omo = None if a.dry_run_mock else VirtualOmoLogger(
        tag='rlaif_blind_ab', enabled=True, default_provider='opengateway', default_model=OPENGATEWAY_MODEL
    )
    cost_state = {'usd': 0.0, 'calls': 0, 'lock': threading.Lock()}
    rng = random.Random(a.seed)
    flips = {i: (rng.random() < 0.5) for i in ids}

    def eval_one(pid):
        ta = (ra[pid]['candidates'][0]['text'] or '').strip()
        tb = (rb[pid]['candidates'][0]['text'] or '').strip()
        if ta == tb:
            return {'id': pid, 'task': ra[pid].get('task'), 'winner': 'TIE', 'reason': 'identical'}
        swapped = flips[pid]
        p_a, p_b = (tb, ta) if swapped else (ta, tb)
        if a.dry_run_mock:
            w, rsn = ('B' if len(p_b) >= len(p_a) else 'A'), 'mock'
        else:
            raw = call_with_retry(make_blind_ab_prompt(ra[pid], p_a, p_b), JUDGE_SYSTEM, key, omo, cost_state, a.max_budget, max_tokens=180)
            obj = extract_json_obj(raw)
            w, rsn = obj.get('winner', 'TIE').upper(), obj.get('reason', '')
        if swapped:
            w = 'B' if w == 'A' else ('A' if w == 'B' else 'TIE')
        return {'id': pid, 'task': ra[pid].get('task'), 'winner': w, 'reason': rsn}

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:
        for res in ex.map(eval_one, ids):
            results.append(res)

    win_a = sum(1 for r in results if r['winner'] == 'A')
    win_b = sum(1 for r in results if r['winner'] == 'B')
    ties = sum(1 for r in results if r['winner'] == 'TIE')
    summary = {
        'n': len(results), 'cand_a': a.cand_a, 'cand_b': a.cand_b,
        'win_a': win_a, 'win_b': win_b, 'tie': ties,
        'b_win_rate_excl_tie': round(win_b / max(1, win_a + win_b), 4),
        'cost_usd': round(cost_state['usd'], 4),
        'items': results,
    }
    json.dump(summary, open(out_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(f'BLIND_AB_DONE A={win_a} B={win_b} TIE={ties} (B/(A+B)={summary["b_win_rate_excl_tie"]*100:.1f}%) -> {out_path}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=('judge', 'blind_ab'))
    ap.add_argument('--candidates', default='')
    ap.add_argument('--cand-a', default='')
    ap.add_argument('--cand-b', default='')
    ap.add_argument('--out', required=True)
    ap.add_argument('--anchors', default='')
    ap.add_argument('--n-anchors', type=int, default=150)
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--max-budget', type=float, default=0.60)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--dry-run-mock', action='store_true')
    a = ap.parse_args()
    if a.mode == 'judge':
        assert a.candidates, '--candidates 필요'
        run_judge_mode(a)
    else:
        assert a.cand_a and a.cand_b, '--cand-a, --cand-b 필요'
        run_blind_ab_mode(a)


if __name__ == '__main__':
    main()
