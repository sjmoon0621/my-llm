"""Amazon Ergo 1.0 UltraFast — 한국어 실용 편집·요약·구조화·말투변환 SFT 생성기 (목표 4,500건).

    # 드라이런 자체 검증 (API 호출 0회: 프롬프트 · 검증기 · train_sft.build() 확인)
    .venv/bin/python src/distill/make_ergo_edit.py --dry-run

    # 실 실행 (4,500건, 예산 캡 $0.35, 가상 OmO 세션 로깅)
    .venv/bin/python -u src/distill/make_ergo_edit.py --target 4500 --workers 4 --batch 3 --max-budget 0.35

6개 작업 버킷 (원문 지문을 question 안에 자급자족으로 포함 — AI-Hub 미사용 100% 신규 합성):
  1. summarize_3lines (20%): 기사·공지·보고서·안내문 200~550자 원문 → 3문장/1문단 핵심 요약
  2. action_extract   (18%): 산만한 회의록·단톡방·업무 메모 → 결정사항·담당자/기한 할 일 정리
  3. polish_korean    (18%): 비문·번역체·중복 표현 초안 → 자연스럽고 매끄러운 한국어 다듬기
  4. tone_convert     (18%): 거친 메모/반말 초안 ↔ 정중한 비즈니스 메일·고객/팀 공지 변환
  5. compare_extract  (13%): 두 안내/상품/정책 문단 비교 또는 원문에서 특정 조건·예외 추출
  6. multiturn_edit   (13%): 2~3턴 편집 대화 (1턴 초안 요약·변환 → 2~3턴 더 짧게/강조/톤 조정)
"""
import argparse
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
    shingles,
    verify_sft_build,
)

DEFAULT_OUT = os.path.join(ROOT, 'data/sft_v5/ergo_edit_sum.jsonl')

SYSTEM_PROMPT = """너는 한국어 AI 어시스턴트 학습용 실용 문서 편집·요약·구조화 데이터 작가다.
주어진 [작업유형·도메인·원문스타일·변주번호]에 맞춰, 반드시 **길고 사실적인 한국어 원문 지문을 질문(q) 안에 직접 포함**한 학습 데이터를 JSON 하나로만 작성하라.

[엄수 규칙]
1. 출력 형식: 반드시 JSON 객체 하나만 출력(코드블록·해설 금지).
   - 단일 턴 작업(summarize_3lines, action_extract, polish_korean, tone_convert, compare_extract):
     {"items": [{"idx": 0, "question": "요청 + 원문 전체(220~600자)", "answer": "정확하고 간결한 결과"}, ...]}
   - 다중 턴 작업(multiturn_edit):
     {"items": [{"idx": 0, "turns": [{"q": "요청 + 원문 전체(220~600자)", "a": "1차 결과"}, {"q": "후속 수정 요청", "a": "수정 결과"}, ...]}, ...]}
2. 원문 자급자족 & 환각 금지:
   - 질문(question 또는 turns[0].q) 안에 반드시 실제 한국어 원문(200~550자 이상, 날짜·수치·인물/부서·구체적 내용 포함)을 직접 써 넣을 것. "위 글을 요약해줘"처럼 원문 없이 지시만 쓰면 무조건 불합격이다.
   - 답변(answer / a)은 **오직 질문 안 원문에 있는 사실·날짜·수치만** 사용할 것. 원문에 없는 수치·시간·인명·예산을 절대 지어내지 말 것.
   - 아라비아 숫자(2026년, 15%, 3만 원 등)는 원문 표기를 그대로 유지할 것.
3. 한국어 품질:
   - 영어 번역체·AI 상투어("물론입니다", "요청하신 내용을 정리해 드립니다:", "도움이 되셨길 바랍니다", "더 궁금한 점이 있으시면") 금지.
   - 마크다운 굵게(**), 제목(##), 코드블록(```), 이모지, 한자·일본어·불필요한 소문자 영단어 절대 금지.
   - 존댓말(해요체/합니다체)로 군더더기 인사 없이 바로 결과 본론을 제시할 것.
   - action_extract에 한해 깔끔한 "- " 또는 "1. " 줄 구분을 써도 좋고, 나머지 요약·다듬기·말투변환·비교는 읽기 좋은 자연 문장/문단으로 작성할 것."""

TASKS = [
    ('summarize_3lines', 0.20,
     '질문(q)에 현실적인 한국어 기사·사내 공지·정책 안내·제품 설명·블로그 글(220~550자)을 넣고 3문장 또는 1문단 핵심 요약을 요청. 답변은 원문 핵심과 수치·조건을 빠짐없이 압축.'),
    ('action_extract', 0.18,
     '질문(q)에 어수선한 회의 메모·단톡방 대화·음성 메모 전사(220~550자)를 넣고 결정사항과 담당자/일정별 할 일만 추려달라고 요청. 답변은 확인된 결정과 할 일·기한만 간결히 정리("- " 줄바꿈 허용, ** 등 금지).'),
    ('polish_korean', 0.18,
     '질문(q)에 주어 호응이 꼬이거나 번역투·중복 표현·오탈자가 섞인 한국어 초안(180~450자)을 넣고, 뜻은 바꾸지 말고 매끄럽고 읽기 쉬운 한국어로 다듬어 달라고 요청.'),
    ('tone_convert', 0.18,
     '질문(q)에 거친 메모·반말 초안(또는 너무 딱딱한 공문 초안)(150~400자)을 넣고, 상황(상사 보고 메일·고객 안내 카톡·학부모/입주민 공지·동료 협조 요청 등)에 맞는 자연스러운 말투로 바꿔 달라고 요청.'),
    ('compare_extract', 0.13,
     '질문(q)에 A안 vs B안(요금제·지원사업·보험/구독·행사 안내 두 가지 또는 조건이 복잡한 공고문 250~600자)을 넣고, 차이점·예외 조건·특정 대상 해당 여부만 골라 답해 달라고 요청.'),
    ('multiturn_edit', 0.13,
     '2~3턴 편집 대화. 1턴 질문에 220~520자 원문을 넣어 요약·메일·안내문 작성을 요청 → 2턴(및 3턴)에서 "30% 더 짧게", "금액/마감일만 강조해서", "너무 딱딱해서 부드럽게"처럼 구체적 수정 요청을 하고 답변이 실제로 달라지게 고침.'),
]

DOMAINS = [
    'IT 서비스 업데이트·장애 공지', '사내 회의록·프로젝트 일정 조율', '동네 커뮤니티·아파트/학교 안내문',
    '소상공인·매장 운영·예약 정책 안내', '지원사업·장학금·복지 신청 공고', '구독 요금제·환불 규정 비교',
    '거래처 협조·견적·일정 변경 메일', '블로그·뉴스레터·제품 소개 초안', '동아리·스터디·모임 공지와 회계 메모',
    '고객 문의 응대·AS 안내 문자', '자취·이사·관리비·계약 확인 메모', '건강검진·병원·보건 안내 요약',
    '독서·강연·세미나 필기 정리', '채용·지원서·포트폴리오 자기소개 문장 다듬기',
]

STYLES = [
    '원문에 날짜·시간·금액·비율 수치가 2~4개 이상 구체적으로 들어감',
    '원문이 두서없는 구어체 메모 또는 단톡방 여러 줄 형태',
    '원문에 예외 조항이나 조건("단, ~인 경우 제외")이 꼭 포함됨',
    '질문자가 바빠서 핵심/결과물만 바로 받기를 원하는 실무 톤',
]

# 원문 대비 사실 숫자 검증용 (줄 앞 번호 목록 1. 2. 3. 제외)
LEAD_NUM_RE = re.compile(r'(?m)^\d+\.\s+')
NUM_TOKEN_RE = re.compile(r'(?<!\d)\d+(?:,\d{3})*(?:\.\d+)?')
SINGLE_TURN_TASKS = {t[0] for t in TASKS if t[0] != 'multiturn_edit'}


def _extract_ground_nums(text):
    stripped = LEAD_NUM_RE.sub('', text)
    out = []
    for raw in NUM_TOKEN_RE.findall(stripped):
        clean = raw.replace(',', '')
        try:
            val = float(clean)
        except ValueError:
            continue
        is_dec = '.' in clean
        norm_str = clean if is_dec else str(int(val))
        out.append((norm_str, val, is_dec, len(clean.split('.')[0])))
    return out


def numbers_grounded(answer, context):
    """답변 속 6 이상의 숫자·소수점·4자리 연도/금액이 원문 맥락에 존재하는지 검사한다."""
    ctx_clean = LEAD_NUM_RE.sub('', context)
    ctx_nums = {ns for ns, _, _, _ in _extract_ground_nums(ctx_clean)}
    # 작은 수(1~5)는 문장 count/줄 수 등 표현 때문에 제외하고, 구체 수치만 검사
    for ns, val, is_dec, int_len in _extract_ground_nums(answer):
        if is_dec or int_len >= 4 or val >= 6:
            if ns not in ctx_nums:
                return False
    return True


def make_spec(idx, rng):
    weights = [t[1] for t in TASKS]
    task_name, _, task_desc = (TASKS[idx % len(TASKS)] if idx < len(TASKS)
                               else rng.choices(TASKS, weights=weights, k=1)[0])
    domain = rng.choice(DOMAINS)
    style = rng.choice(STYLES)
    n_turns = 1 if task_name != 'multiturn_edit' else rng.choice([2, 3])
    turn_guide = '단일 턴(question, answer)' if n_turns == 1 else f'{n_turns}턴 대화(turns)'
    prompt = (
        f'[작업 idx={idx}]\n'
        f'- 작업유형: {task_name}\n'
        f'- 설명: {task_desc}\n'
        f'- 도메인: {domain}\n'
        f'- 원문특징: {style}\n'
        f'- 형식: {turn_guide}\n'
        f'- 변주번호: #{idx} (직전 예시와 다른 소재·고유명사·상황으로 작성)'
    )
    return {'idx': idx, 'task': task_name, 'domain': domain, 'n_turns': n_turns, 'prompt': prompt}


def validate_item(item, spec):
    task = spec['task']
    allow_list = (task == 'action_extract')

    if task == 'multiturn_edit':
        raw_turns = item.get('turns')
        if not isinstance(raw_turns, list) or not (2 <= len(raw_turns) <= 3):
            return None, 'bad_turn_count'
        turns = []
        ctx_acc = []
        for ti, t in enumerate(raw_turns):
            if not isinstance(t, dict):
                return None, 'bad_turn_obj'
            q = clean_ws(t.get('q', ''), preserve_newlines=True)
            a = clean_ws(t.get('a', ''), preserve_newlines=True)
            min_q = 80 if ti == 0 else 8
            if not (min_q <= len(q) <= 1400) or not (30 <= len(a) <= 700):
                return None, 'bad_len'
            why_q = check_text_clean(q, is_ai=False)
            if why_q:
                return None, f'q_{why_q}'
            why_a = check_text_clean(a, is_ai=True, allow_list=True, require_polite=True)
            if why_a:
                return None, why_a
            ctx_acc.append(q)
            if not numbers_grounded(a, '\n'.join(ctx_acc)):
                return None, 'ungrounded_num'
            ctx_acc.append(a)
            turns.append({'q': q, 'a': a})
        q_norms = [norm_cmp(t['q']) for t in turns]
        a_norms = [norm_cmp(t['a']) for t in turns]
        if len(set(q_norms)) != len(q_norms) or len(set(a_norms)) != len(a_norms):
            return None, 'dup_turn'
        for i in range(len(turns)):
            for j in range(i + 1, len(turns)):
                si, sj = shingles(turns[i]['a']), shingles(turns[j]['a'])
                u = si | sj
                if u and len(si & sj) / len(u) > 0.78:
                    return None, 'near_dup_a'
        return {'source': 'ergo_edit_sum', 'src_key': 'ee_{id:05d}', 'task': task, 'turns': turns}, None

    q = clean_ws(item.get('question') or item.get('q') or '', preserve_newlines=True)
    a = clean_ws(item.get('answer') or item.get('a') or '', preserve_newlines=True)
    min_q = 120 if task in ('summarize_3lines', 'action_extract', 'compare_extract') else 80
    if not (min_q <= len(q) <= 1400) or not (35 <= len(a) <= 700):
        return None, 'bad_len'
    why_q = check_text_clean(q, is_ai=False)
    if why_q:
        return None, f'q_{why_q}'
    why_a = check_text_clean(a, is_ai=True, allow_list=allow_list, require_polite=True)
    if why_a:
        return None, why_a
    if norm_cmp(q) == norm_cmp(a):
        return None, 'echo_qa'
    if not numbers_grounded(a, q):
        return None, 'ungrounded_num'
    return {'source': 'ergo_edit_sum', 'src_key': 'ee_{id:05d}', 'task': task, 'question': q, 'answer': a}, None


def dedup_key(row):
    txt = row['turns'][0]['q'] if 'turns' in row else row.get('question', '')
    return norm_cmp(txt)[-48:]  # 지시문 뒤 원문 꼬리 기준 중복 방지


def run_dry_run():
    rng = random.Random(42)
    specs = [make_spec(i, rng) for i in range(6)]
    assert {s['task'] for s in specs} == set(t[0] for t in TASKS)

    long_src = (
        '다음 공지문을 핵심만 3문장으로 요약해 주세요.\n\n'
        '사내 메신저 시스템 정기 점검이 2026년 12월 18일 금요일 밤 23시부터 다음 날 03시까지 4시간 동안 진행됩니다. '
        '점검 중에는 PC와 모바일 접속이 모두 중단되며 예약 발송된 메시지는 점검 종료 후 순차 처리됩니다. '
        '긴급 장애 문의는 내선 4020번 당직실로 연락해 주시기 바랍니다. 자료 백업은 반드시 18일 18시 이전까지 완료해야 합니다.'
    )
    ok_single = {
        'question': long_src,
        'answer': '사내 메신저 점검이 2026년 12월 18일 23시부터 다음 날 03시까지 진행되어 PC·모바일 접속이 모두 중단됩니다. 예약 메시지는 점검 후 순차 발송되며, 자료 백업은 18일 18시 전에 마쳐야 합니다. 긴급 장애 문의는 내선 4020번 당직실로 연락하면 됩니다.',
    }
    row_s, why_s = validate_item(ok_single, {'task': 'summarize_3lines'})
    assert row_s and why_s is None, why_s

    bad_hallucinated = {
        'question': long_src,
        'answer': '점검은 12월 18일 23시에 시작하며 약 500명의 직원이 영향을 받습니다. 내선 4020번으로 문의하세요.',
    }
    _, why_h = validate_item(bad_hallucinated, {'task': 'summarize_3lines'})
    assert why_h == 'ungrounded_num', why_h

    bad_short_q = {'question': '위 글 좀 요약해줘.', 'answer': '핵심 내용을 요약하면 점검이 진행될 예정입니다.'}
    _, why_sq = validate_item(bad_short_q, {'task': 'summarize_3lines'})
    assert why_sq == 'bad_len', why_sq

    bad_cliche = {
        'question': long_src,
        'answer': '물론입니다! 점검은 12월 18일 23시부터 진행됩니다. 더 궁금한 점이 있으시면 언제든 물어보세요.',
    }
    _, why_cl = validate_item(bad_cliche, {'task': 'summarize_3lines'})
    assert why_cl == 'cliche', why_cl

    ok_multi = {
        'turns': [
            {
                'q': '아래 메모를 거래처에 보낼 정중한 메일로 바꿔 주세요.\n\n박대리님 납품 일정 12월 20일에서 24일로 밀릴 것 같음. 자재 입고가 3일 늦어짐. 미안하고 확정되면 다시 연락주기로.',
                'a': '안녕하세요, 박 대리님. 다름이 아니라 12월 20일로 예정되어 있던 납품 일정 관련하여 말씀드립니다. 자재 입고가 다소 지연되어 부득이하게 납품일을 12월 24일로 조율해야 할 상황입니다. 일정 변경으로 불편을 드려 죄송하며, 세부 일정이 확정되는 대로 바로 다시 연락드리겠습니다.',
            },
            {
                'q': '조금만 더 짧고 담백하게 줄여 주세요.',
                'a': '안녕하세요, 박 대리님. 자재 입고가 늦어져 12월 20일 예정이던 납품이 24일로 미뤄질 예정입니다. 일정 변경에 양해 부탁드리며, 확정 시 바로 연락드리겠습니다.',
            },
        ]
    }
    row_m, why_m = validate_item(ok_multi, {'task': 'multiturn_edit'})
    assert row_m and why_m is None, why_m

    counts = verify_sft_build([row_s, row_m])
    print(f'[make_ergo_edit dry-run] specs=6, validator checks PASS, train_sft.build={counts}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', type=int, default=4500)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--batch', type=int, default=3)
    ap.add_argument('--model', default=DEFAULT_MODEL)
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--max-budget', type=float, default=0.35)
    ap.add_argument('--seed', type=int, default=20261211)
    ap.add_argument('--temperature', type=float, default=0.80)
    ap.add_argument('--tag', default='ergo-edit')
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
        user_batch_header='아래 {n}개의 서로 독립된 실용 편집·요약 작업을 각각 JSON items 배열로 출력하라.',
        max_tokens_per_item=1400,
        temperature=a.temperature,
    )


if __name__ == '__main__':
    main()
