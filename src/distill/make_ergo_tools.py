"""Amazon Ergo 1.0 UltraFast — 하네스 비검색 도구(calc·memo·schedule·clock·ask) + 오호출 방지(tool-neg) 생성기 (목표 3,500건).

    # 드라이런 자체 검증 (API 호출 0회: calc · parse_when · organizer 포맷 · train_sft.build auto/forced)
    .venv/bin/python src/distill/make_ergo_tools.py --dry-run

    # 실 실행 (3,500건, 예산 캡 $0.25, 가상 OmO 세션 로깅)
    .venv/bin/python -u src/distill/make_ergo_tools.py --target 3500 --workers 4 --batch 4 --max-budget 0.25

4개 버킷 (harness/TOOL_FORMAT.md & harness/src/organizer.py 100% 규격 일치):
  1. tool-calc              (~31%, ~1,100건): 실생활 문장제 → harness/src/tools.py:calc(expr)로 결과 직접 계산·검증
  2. tool-memo / schedule   (~29%, ~1,000건): add/find/list/done + 다중 턴(~30%) — organizer.parse_when/fmt_dt로 결과 직접 생성
  3. tool-clock / ask       (~9%,   ~300건): 현재 시각 기반 응답 + 모호한 요청 되묻기
  4. tool-neg               (~31%, ~1,100건): 숫자·날짜·'일정/메모/계산/시간' 단어가 있어도 도구를 부르지 않는 일반 응답
"""
import argparse
import datetime
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ergo_common import (  # noqa: E402
    DEFAULT_MODEL,
    ROOT,
    check_text_clean,
    clean_ws,
    norm_cmp,
    run_ergo_batch,
    verify_sft_build,
)

HARNESS_SRC = os.path.join(ROOT, 'harness', 'src')
if HARNESS_SRC not in sys.path:
    sys.path.insert(0, HARNESS_SRC)
from organizer import RANGES, WEEK, fmt_dt, parse_when, range_of  # noqa: E402
from tools import calc  # noqa: E402

DEFAULT_OUT = os.path.join(ROOT, 'data/sft_v5/ergo_tools_v5.jsonl')

SYSTEM_PROMPT = """너는 한국어 AI 어시스턴트 하네스 도구 학습 데이터 작가다.
주어진 각 작업 [idx, kind, 세부조건]에 따라 정확한 JSON 스키마로 출력하라.

[엄수 규칙]
1. 출력 형식: 반드시 JSON 객체 하나만 출력(코드블록·해설 금지): {"items": [{"idx": 0, ...}, ...]}
   - calc: {"idx": i, "q": "실생활 계산 질문", "expr": "사칙연산 수식만(예: 12500*0.85 또는 35000/4)", "a": "계산 결과를 포함한 자연스러운 답변"}
   - memo_add: {"idx": i, "q": "메모 저장 요청", "item": "저장할 짧은 핵심 문구", "a": "저장함 결과(#번호 포함)를 전하는 자연스러운 답변"}
   - memo_query: {"idx": i, "q": "메모 조회/검색 요청", "query": "list 또는 찾을_핵심어", "a": "주어진 [가상메모목록] 결과에 정확히 근거한 답변"}
   - schedule_add: {"idx": i, "q": "일정 추가 요청", "when": "한국어 때 표현(예: 내일 오후 3시, 12월 20일 오전 10시 반, 다음 주 화요일 정오)", "task": "할 일", "a": "일정 번호(#N)와 날짜·시각을 자연스럽게 확인하는 답변"}
   - schedule_query: {"idx": i, "q": "일정 조회/완료 요청", "action": "list 오늘|내일|이번 주|다음 주|이번 달 또는 done #번호", "a": "주어진 [가상일정] 결과에 근거한 답변"}
   - tool_org_multi: {"idx": i, "q1": "1턴 일정/메모 추가 요청", "call_kind": "memo_add 또는 schedule_add", "item": "메모글(memo_add일 때)", "when": "때 표현(schedule_add일 때)", "task": "할일(schedule_add일 때)", "a1": "1턴 완료 안내(#N 포함)", "q2": "2턴 후속 질문(주의사항/준비물/확인)", "a2": "1턴 내용을 기억한 자연스러운 후속 답변"}
   - clock: {"idx": i, "q": "현재 시간/날짜/요일/다가오는 일정 계산 관련 질문", "a": "주어진 [현재시각]을 정확히 반영한 답변"}
   - ask: {"idx": i, "q": "조건이 모호한 생활 요청", "ask_q": "짧은 확인 질문", "user_reply": "사용자의 구체적 대답", "a": "사용자 대답을 반영한 맞춤형 답변"}
   - tool_neg: {"idx": i, "question": "숫자/시간/일정/메모 단어가 들어가지만 도구 호출이 불필요한 일반 질문·고민", "answer": "도구 없이 바로 답하는 자연스러운 조언"}
2. 한국어 품질:
   - AI 상투어("물론입니다", "도움이 되셨길"), 마크다운(**, ##, -), 이모지, 한자·일본어·불필요한 영단어 금지.
   - 자연스러운 해요체(가끔 반말 질문에도 존댓말로 일관성 있게 응답, tool_memo/schedule의 단 20% 이내만 반말 질문+반말 답변 허용).
   - schedule_add의 `when`은 반드시 한국어 `"오전/오후 N시 [반|M분]"` 또는 `"정오/자정"` 형태로 적을 것("14:00"처럼 콜론 시계 표기 금지)."""

BUCKET_WEIGHTS = [
    ('calc', 0.31),
    ('memo_add', 0.08),
    ('memo_query', 0.06),
    ('schedule_add', 0.08),
    ('schedule_query', 0.04),
    ('tool_org_multi', 0.03),
    ('clock', 0.05),
    ('ask', 0.04),
    ('tool_neg', 0.31),
]

CALC_TOPICS = [
    '친구들과 식사/카페/여행 비용 N분의 1 정산', '마트/쇼핑 할인율(%) 적용 및 부가세 포함 가격',
    '아르바이트 시급 × 시간 + 주휴수당/야근 계산', '자동차/대중교통 거리·속력·소요 시간·연비',
    '자취방 면적·페인트/타일·수납 크기 계산', '요리 1인분→여러 인분 재료 비율 환산',
    '단리 적금/할부 총액·월 납입액 계산', '칼로리/운동 소모량·물 섭취량·목표 달성률',
]

SEED_MEMOS = [
    (12, '세탁소 정장 찾기', '11-28'), (19, '부모님 생신 식당 예약 확인', '12-01'),
    (24, '관리비 자동이체 계좌 잔액 채우기', '12-03'), (31, '치과 스케일링 예약하기', '12-05'),
    (38, '올리브영 선크림 리필 구매', '12-07'), (44, '노트북 백업 외장하드 연결', '12-08'),
    (52, '동생 생일 선물 택배 송장 확인', '12-09'),
]

SEED_EVENTS = [
    (5, 1, 10, 30, '팀 주간 회의'), (8, 2, 19, 0, '대학 동기 저녁 약속'),
    (14, 0, 15, 0, '이비인후과 진료'), (21, 4, 14, 0, '거래처 미팅 자료 제출'),
    (27, 6, 11, 0, '자취방 대청소와 분리수거'), (33, 9, 16, 30, '자동차 정기 점검'),
]

NEG_TOPICS = [
    '수면 시간("4시간밖에 못 잤어")·체력 관리 고민', '퍼센트/횟수 통계가 들어간 생활 고민("성공률이 30%도 안 될 것 같아")',
    '메모 습관·정리 루틴·노트 추천 일반 질문', '일정 관리·시간 배분·미루기 극복 일반 조언',
    '계산기 앱 추천이나 암산 요령 일반 질문', '날짜·계절("10월 일본 여행 옷차림", "주말에 뭐 하지") 추천',
    '가격대/예산 언급된 일상 쇼핑·선물 고민("5만 원대 집들이 선물")', '알람/시계 소리·수면 루틴 관련 일반 대화',
]


def _rand_now(rng):
    base = datetime.datetime(2026, 3, 1, 8, 0) + datetime.timedelta(
        days=rng.randint(0, 360), hours=rng.randint(0, 13), minutes=rng.choice([0, 10, 15, 20, 30, 45])
    )
    return base


def _clip(text, limit=300):
    return text if len(text) <= limit else text[:limit - 1].rstrip() + '…'


def make_spec(idx, rng):
    names = [b[0] for b in BUCKET_WEIGHTS]
    weights = [b[1] for b in BUCKET_WEIGHTS]
    kind = names[idx] if idx < len(names) else rng.choices(names, weights=weights, k=1)[0]
    now_dt = _rand_now(rng)
    now_str = fmt_dt(now_dt)
    item_id = rng.randint(3, 68)

    spec = {
        'idx': idx, 'kind': kind, 'now_dt': now_dt, 'now_str': now_str, 'item_id': item_id,
    }

    if kind == 'calc':
        topic = rng.choice(CALC_TOPICS)
        spec['prompt'] = f'[작업 idx={idx}] kind=calc | 상황={topic} | 자연스러운 실생활 계산 질문과 정확한 수식(expr)·답변(a)'
    elif kind == 'memo_add':
        spec['prompt'] = f'[작업 idx={idx}] kind=memo_add | 할당ID=#{item_id} | 현재={now_str} | 일상 메모 저장 대화'
    elif kind == 'memo_query':
        sub_type = rng.choice(['list', 'find_hit', 'find_miss'])
        picks = rng.sample(SEED_MEMOS, rng.randint(3, 5))
        if sub_type == 'list':
            res = _clip('\n'.join(f'#{i} {t} ({d})' for i, t, d in picks))
            spec.update({'sub': 'list', 'result': res})
            spec['prompt'] = f'[작업 idx={idx}] kind=memo_query | query="list" | [가상메모목록]\n{res}'
        elif sub_type == 'find_hit':
            hit = picks[0]
            kw = hit[1].split()[0]
            res = f'#{hit[0]} {hit[1]} ({hit[2]})'
            spec.update({'sub': 'find', 'kw': kw, 'result': res})
            spec['prompt'] = f'[작업 idx={idx}] kind=memo_query | query="{kw}" (검색어 그대로) | [가상메모목록]\n{res}'
        else:
            kw = rng.choice(['여권', '보험', '헬스', '우산', '전기세'])
            spec.update({'sub': 'find', 'kw': kw, 'result': '메모 없음'})
            spec['prompt'] = f'[작업 idx={idx}] kind=memo_query | query="{kw}" | [가상메모목록]\n메모 없음'
    elif kind in ('schedule_add', 'tool_org_multi'):
        call_kind = 'schedule_add' if kind == 'schedule_add' else rng.choice(['memo_add', 'schedule_add'])
        spec['call_kind'] = call_kind
        spec['prompt'] = (
            f'[작업 idx={idx}] kind={kind} | call_kind={call_kind} | 할당ID=#{item_id} | [현재시각]={now_str}\n'
            f'실제 생활 일정/메모 저장 요청과 #{item_id}이 들어간 자연스러운 응답 작성'
        )
    elif kind == 'schedule_query':
        is_done = rng.random() < 0.35
        if is_done:
            eid, _, _, _, txt = rng.choice(SEED_EVENTS)
            res = f'완료 #{eid} {txt}'
            spec.update({'sub': 'done', 'eid': eid, 'result': res})
            spec['prompt'] = f'[작업 idx={idx}] kind=schedule_query | action="done #{eid}" | [가상일정]\n{res}'
        else:
            rng_name = rng.choice(['오늘', '내일', '이번 주', '다음 주', '이번 달'])
            picks = rng.sample(SEED_EVENTS, rng.randint(2, 4))
            lines = []
            for eid, doff, hh, mm, txt in picks:
                dt = datetime.datetime.combine(now_dt.date() + datetime.timedelta(days=doff), datetime.time(hh, mm))
                lines.append(f'#{eid} {fmt_dt(dt, short=True)} {txt}')
            res = _clip('\n'.join(lines)) if rng.random() > 0.15 else '일정 없음'
            spec.update({'sub': 'list', 'range_name': rng_name, 'result': res})
            spec['prompt'] = f'[작업 idx={idx}] kind=schedule_query | action="list {rng_name}" | [가상일정]\n{res}'
    elif kind == 'clock':
        spec['prompt'] = f'[작업 idx={idx}] kind=clock | [현재시각]={now_str} | 현재 시간·날짜·요일을 묻거나 이를 활용해 답하는 실용 질문'
    elif kind == 'ask':
        ask_topic = rng.choice(['일정 잡기', '메모 정리', '장보기·준비물', '주말 약속 계획', '선물 고르기'])
        spec['prompt'] = f'[작업 idx={idx}] kind=ask | 상황={ask_topic} | 사용자 요청이 모호해 먼저 1가지 되묻고(ask_q) 답을 받아(user_reply) 최종 응답(a)'
    else:
        neg_topic = rng.choice(NEG_TOPICS)
        spec['prompt'] = f'[작업 idx={idx}] kind=tool_neg | 주제={neg_topic} | 숫자·시간·일정 단어가 포함되지만 도구 호출 없이 자연스럽게 조언'

    return spec


def _calc_matches_answer(res_str, answer):
    """calc() 결과 숫자가 답변 안에 정확히 반영됐는지 검사 (쉼표·소수점 표기 변형 허용)."""
    if res_str.startswith('계산 불가'):
        return False
    a_flat = answer.replace(',', '')
    r_flat = res_str.replace(',', '')
    if r_flat in a_flat:
        return True
    try:
        rv = float(r_flat)
    except ValueError:
        return False
    # 소수일 경우 정수 반올림 또는 유효숫자 1자리 표기도 검사
    for m in re.findall(r'-?\d+(?:\.\d+)?', a_flat):
        try:
            av = float(m)
        except ValueError:
            continue
        if abs(av - rv) <= max(1e-4, 0.005 * abs(rv)):
            return True
    return False


def _validate_single_org_add(q, call_kind, item_or_task, when_s, a, spec):
    why_q = check_text_clean(q, is_ai=False)
    if why_q:
        return None, f'q_{why_q}'
    why_a = check_text_clean(a, is_ai=True, allow_list=False, require_polite=False)
    if why_a:
        return None, why_a
    if not (8 <= len(q) <= 220) or not (18 <= len(a) <= 360):
        return None, 'bad_len'

    iid = spec['item_id']
    if f'#{iid}' not in a and f'{iid}번' not in a:
        return None, 'missing_id'

    if call_kind == 'memo_add':
        txt = clean_ws(item_or_task)
        if not (4 <= len(txt) <= 120) or check_text_clean(txt, is_ai=False):
            return None, 'bad_memo_item'
        return {
            'tool': 'memo',
            'call': f'memo add {txt}',
            'result': _clip(f'저장함 #{iid} {txt}'),
        }, None

    w = clean_ws(when_s)
    t = clean_ws(item_or_task)
    if not w or not (2 <= len(t) <= 100) or check_text_clean(w + ' ' + t, is_ai=False):
        return None, 'bad_sched_arg'
    dt = parse_when(w, spec['now_dt'])
    if dt is None:
        return None, 'parse_when_fail'
    return {
        'tool': 'schedule',
        'call': f'schedule add {w} | {t}',
        'result': _clip(f'추가함 #{iid} {fmt_dt(dt)} {t}'),
    }, None


def validate_item(item, spec):
    kind = spec['kind']

    if kind == 'tool_neg':
        q = clean_ws(item.get('question') or item.get('q') or '')
        a = clean_ws(item.get('answer') or item.get('a') or '')
        if not (10 <= len(q) <= 260) or not (35 <= len(a) <= 450):
            return None, 'bad_len'
        why_q = check_text_clean(q, is_ai=False)
        if why_q:
            return None, f'q_{why_q}'
        why_a = check_text_clean(a, is_ai=True, allow_list=False, require_polite=True)
        if why_a:
            return None, why_a
        return {'source': 'ergo_tool_neg', 'src_key': 'et_{id:05d}', 'question': q, 'answer': a}, None

    if kind == 'calc':
        q = clean_ws(item.get('q') or item.get('question') or '')
        expr = clean_ws(item.get('expr') or '')
        if expr.lower().startswith('calc '):
            expr = expr[5:].strip()
        a = clean_ws(item.get('a') or item.get('answer') or '')
        if not (8 <= len(q) <= 260) or not (12 <= len(a) <= 360) or not (3 <= len(expr) <= 120):
            return None, 'bad_len'
        if not re.search(r'[+\-*/×÷^()]', expr) or len(re.findall(r'\d+', expr)) < 2:
            return None, 'trivial_expr'
        why_q = check_text_clean(q, is_ai=False)
        if why_q:
            return None, f'q_{why_q}'
        why_a = check_text_clean(a, is_ai=True, allow_list=False, require_polite=True)
        if why_a:
            return None, why_a
        res = calc(expr)
        if res.startswith('계산 불가') or not _calc_matches_answer(res, a):
            return None, 'calc_mismatch'
        return {
            'source': 'ergo_tool_calc', 'src_key': 'et_{id:05d}', 'kind': 'tool', 'tool': 'calc',
            'q': q, 'call': f'calc {expr}', 'result': res, 'a': a,
        }, None

    if kind == 'memo_add':
        q = clean_ws(item.get('q') or '')
        a = clean_ws(item.get('a') or '')
        built, why = _validate_single_org_add(q, 'memo_add', item.get('item', ''), '', a, spec)
        if why:
            return None, why
        return {
            'source': 'ergo_tool_memo', 'src_key': 'et_{id:05d}', 'kind': 'tool', 'tool': 'memo',
            'now': spec['now_str'], 'q': q, 'call': built['call'], 'result': built['result'], 'a': a,
        }, None

    if kind == 'memo_query':
        q = clean_ws(item.get('q') or '')
        qry = clean_ws(item.get('query') or '')
        a = clean_ws(item.get('a') or '')
        if not (8 <= len(q) <= 220) or not (18 <= len(a) <= 400):
            return None, 'bad_len'
        why_q = check_text_clean(q, is_ai=False)
        if why_q:
            return None, f'q_{why_q}'
        why_a = check_text_clean(a, is_ai=True, allow_list=False, require_polite=False)
        if why_a:
            return None, why_a
        if spec['sub'] == 'list':
            call = 'memo list'
        else:
            kw = spec['kw'] if spec['kw'] in spec['result'] or spec['result'] == '메모 없음' else qry.replace('find ', '').strip()
            if not kw or len(kw) > 30:
                return None, 'bad_memo_find'
            call = f'memo find {kw}'
        return {
            'source': 'ergo_tool_memo', 'src_key': 'et_{id:05d}', 'kind': 'tool', 'tool': 'memo',
            'now': spec['now_str'], 'q': q, 'call': call, 'result': spec['result'], 'a': a,
        }, None

    if kind == 'schedule_add':
        q = clean_ws(item.get('q') or '')
        a = clean_ws(item.get('a') or '')
        built, why = _validate_single_org_add(q, 'schedule_add', item.get('task', ''), item.get('when', ''), a, spec)
        if why:
            return None, why
        return {
            'source': 'ergo_tool_schedule', 'src_key': 'et_{id:05d}', 'kind': 'tool', 'tool': 'schedule',
            'now': spec['now_str'], 'q': q, 'call': built['call'], 'result': built['result'], 'a': a,
        }, None

    if kind == 'schedule_query':
        q = clean_ws(item.get('q') or '')
        a = clean_ws(item.get('a') or '')
        if not (8 <= len(q) <= 220) or not (18 <= len(a) <= 400):
            return None, 'bad_len'
        why_q = check_text_clean(q, is_ai=False)
        if why_q:
            return None, f'q_{why_q}'
        why_a = check_text_clean(a, is_ai=True, allow_list=False, require_polite=False)
        if why_a:
            return None, why_a
        if spec['sub'] == 'done':
            call = f"schedule done #{spec['eid']}"
        else:
            rng_name = spec['range_name']
            if range_of(rng_name, spec['now_dt']) is None:
                return None, 'bad_range'
            call = f'schedule list {rng_name}'
        return {
            'source': 'ergo_tool_schedule', 'src_key': 'et_{id:05d}', 'kind': 'tool', 'tool': 'schedule',
            'now': spec['now_str'], 'q': q, 'call': call, 'result': spec['result'], 'a': a,
        }, None

    if kind == 'tool_org_multi':
        q1 = clean_ws(item.get('q1') or '')
        a1 = clean_ws(item.get('a1') or '')
        q2 = clean_ws(item.get('q2') or '')
        a2 = clean_ws(item.get('a2') or '')
        ck = spec['call_kind']
        txt_arg = item.get('item', '') if ck == 'memo_add' else item.get('task', '')
        built, why = _validate_single_org_add(q1, ck, txt_arg, item.get('when', ''), a1, spec)
        if why:
            return None, why
        if not (6 <= len(q2) <= 200) or not (20 <= len(a2) <= 360):
            return None, 'bad_len'
        why_q2 = check_text_clean(q2, is_ai=False)
        if why_q2:
            return None, f'q2_{why_q2}'
        why_a2 = check_text_clean(a2, is_ai=True, allow_list=False, require_polite=True)
        if why_a2:
            return None, why_a2
        if norm_cmp(q1) == norm_cmp(q2) or norm_cmp(a1) == norm_cmp(a2):
            return None, 'dup_turn'
        return {
            'source': f'ergo_tool_{built["tool"]}_multi',
            'src_key': 'et_{id:05d}',
            'now': spec['now_str'],
            'turns': [
                {'q': q1, 'call': built['call'], 'result': built['result'], 'a': a1},
                {'q': q2, 'a': a2},
            ],
        }, None

    if kind == 'clock':
        q = clean_ws(item.get('q') or '')
        a = clean_ws(item.get('a') or '')
        if not (6 <= len(q) <= 180) or not (12 <= len(a) <= 260):
            return None, 'bad_len'
        why_q = check_text_clean(q, is_ai=False)
        if why_q:
            return None, f'q_{why_q}'
        why_a = check_text_clean(a, is_ai=True, allow_list=False, require_polite=True)
        if why_a:
            return None, why_a
        d = spec['now_dt']
        if str(d.day) not in a and f'{d.hour}' not in a and WEEK[d.weekday()] not in a:
            return None, 'clock_mismatch'
        return {
            'source': 'ergo_tool_clock', 'src_key': 'et_{id:05d}', 'kind': 'tool', 'tool': 'clock',
            'q': q, 'call': 'clock', 'result': spec['now_str'], 'a': a,
        }, None

    if kind == 'ask':
        q = clean_ws(item.get('q') or '')
        ask_q = clean_ws(item.get('ask_q') or '')
        reply = clean_ws(item.get('user_reply') or item.get('result') or '')
        a = clean_ws(item.get('a') or '')
        if not (8 <= len(q) <= 180) or not (8 <= len(ask_q) <= 160) or not (6 <= len(reply) <= 160) or not (25 <= len(a) <= 360):
            return None, 'bad_len'
        if check_text_clean(q + ' ' + reply, is_ai=False):
            return None, 'q_dirty'
        why_ask = check_text_clean(ask_q, is_ai=True, allow_list=False, require_polite=True)
        if why_ask:
            return None, why_ask
        why_a = check_text_clean(a, is_ai=True, allow_list=False, require_polite=True)
        if why_a:
            return None, why_a
        return {
            'source': 'ergo_tool_ask', 'src_key': 'et_{id:05d}', 'kind': 'tool', 'tool': 'ask',
            'q': q, 'call': f'ask {ask_q}', 'result': reply, 'a': a,
        }, None

    return None, 'unknown_kind'


def dedup_key(row):
    if 'turns' in row:
        q = row['turns'][0]['q']
    elif 'q' in row:
        q = row['q']
    else:
        q = row.get('question', '')
    return norm_cmp(q)[:48]


def run_dry_run():
    rng = random.Random(42)
    specs = [make_spec(i, rng) for i in range(len(BUCKET_WEIGHTS))]
    assert {s['kind'] for s in specs} == {b[0] for b in BUCKET_WEIGHTS}

    now_dt = datetime.datetime(2026, 12, 10, 14, 0)
    now_str = fmt_dt(now_dt)

    # 1. calc pass & mismatch rejection
    r_calc, w = validate_item(
        {'q': '네 명이서 밥값 54,000원 나왔는데 똑같이 나누면 얼마씩 내야 해?', 'expr': '54000/4',
         'a': '한 사람당 13,500원씩 내면 됩니다.'},
        {'kind': 'calc'},
    )
    assert r_calc and r_calc['result'] == '13,500' and w is None, (r_calc, w)
    _, w_bad = validate_item(
        {'q': '네 명이서 나누면 한 사람당 얼마인가요?', 'expr': '54000/4', 'a': '한 사람당 12,000원입니다.'},
        {'kind': 'calc'},
    )
    assert w_bad == 'calc_mismatch', w_bad

    # 2. schedule_add + parse_when
    r_sched, w = validate_item(
        {'q': '내일 오후 3시에 치과 예약 추가해 줘.', 'when': '내일 오후 3시', 'task': '치과 예약',
         'a': '#17로 2026년 12월 11일 금요일 15시 치과 예약 추가했습니다.'},
        {'kind': 'schedule_add', 'now_dt': now_dt, 'now_str': now_str, 'item_id': 17},
    )
    assert r_sched and r_sched['result'] == '추가함 #17 2026-12-11 (금) 15:00 치과 예약' and w is None, (r_sched, w)

    # 3. multi-turn memo + followup
    r_multi, w = validate_item(
        {'q1': '여권 재발급 사진 찍기 메모해 줘.', 'item': '여권 재발급 사진 찍기',
         'a1': '#22로 여권 재발급 사진 찍기 메모를 저장했습니다.',
         'q2': '여권 사진 찍을 때 주의할 복장이 있나요?',
         'a2': '흰색 상의는 배경과 겹칠 수 있으니 색상이 있는 깔끔한 옷을 입으시는 편이 좋습니다.'},
        {'kind': 'tool_org_multi', 'call_kind': 'memo_add', 'now_dt': now_dt, 'now_str': now_str, 'item_id': 22},
    )
    assert r_multi and len(r_multi['turns']) == 2 and w is None, (r_multi, w)

    # 4. clock, ask, tool_neg
    r_clk, w = validate_item(
        {'q': '오늘 며칠이고 무슨 요일이야?', 'a': '오늘은 2026년 12월 10일 목요일, 현재 시각은 14시입니다.'},
        {'kind': 'clock', 'now_dt': now_dt, 'now_str': now_str},
    )
    assert r_clk and r_clk['call'] == 'clock' and w is None, (r_clk, w)

    r_ask, w = validate_item(
        {'q': '이번 주말 일정 정리해 줘.', 'ask_q': '토요일과 일요일 중 어떤 약속부터 볼까요?',
         'user_reply': '토요일 오전 약속부터 챙겨 줘.',
         'a': '토요일 오전 약속을 우선 정리해 드리겠습니다. 준비물과 이동 시간도 전날 밤에 확인해 두세요.'},
        {'kind': 'ask'},
    )
    assert r_ask and w is None, (r_ask, w)

    r_neg, w = validate_item(
        {'question': '요즘 4시간밖에 못 자는데 낮에 졸음을 버티는 현실적인 팁이 있을까?',
         'answer': '점심 식사 직후 10분만 바람을 쐬며 걷거나 눈을 감고 짧게 쉬는 것이 좋습니다. 카페인은 오후 늦게 마시면 밤 수면을 방해하니 오전에만 드세요.'},
        {'kind': 'tool_neg'},
    )
    assert r_neg and 'kind' not in r_neg and w is None, (r_neg, w)

    counts = verify_sft_build([r_calc, r_sched, r_multi, r_clk, r_ask, r_neg])
    print(f'[make_ergo_tools dry-run] specs={len(specs)}, calc/organizer/neg PASS, train_sft.build={counts}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', type=int, default=3500)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--model', default=DEFAULT_MODEL)
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--max-budget', type=float, default=0.25)
    ap.add_argument('--seed', type=int, default=20261212)
    ap.add_argument('--temperature', type=float, default=0.75)
    ap.add_argument('--tag', default='ergo-tools')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()

    if a.dry_run:
        run_dry_run()
        return

    run_ergo_batch(
        a,
        system_prompt=SYSTEM_PROMPT,
        make_spec_fn=make_spec,
        validate_item_fn=validate_item,
        key_fn=dedup_key,
        user_batch_header='아래 {n}개의 서로 독립된 하네스 도구/비도구 데이터를 JSON items 배열로 작성하라.',
        max_tokens_per_item=900,
        temperature=a.temperature,
    )


if __name__ == '__main__':
    main()
