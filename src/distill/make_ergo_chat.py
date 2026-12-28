"""Amazon Ergo 1.0 UltraFast (OpenGateway 99% 프로모션) 순수 한국어 일상 멀티턴 대화 생성기.

    # 소규모 스모크 테스트 (20건, 품질·429·비용 확인)
    .venv/bin/python -u src/distill/make_ergo_chat.py --target 20 --workers 6 --out /tmp/ergo_chat_smoke.jsonl

    # 본 배치 10,000건 (재개 지원, 예산 캡 $0.50, 가상 OmO 세션 로깅)
    .venv/bin/python -u src/distill/make_ergo_chat.py --target 10000 --workers 24 --max-budget 0.50

설계 원칙:
  1. AI-Hub 데이터는 일절 입력하지 않는 100% 순수 신규 합성(주제 × 세부상황 × 대화역학 × 사용자성향 조합).
  2. 검색/도구가 필요 없는 순수 한국어 일상 티키타카(고민 공감·자취/요리·되묻기·초안 수정·조건 변경·정직 거절·쉬운 비유·반말 대응).
  3. 안티-슬롭 자동 검열: AI 상투어·번역체·사람 행세·연속 중복 답변·마크다운/이모지 남발·외국문자 혼입 자동 탈락.
  4. 가상 OmO 세션 로거(VirtualOmoLogger)로 모든 호출의 토큰·실제 USD 비용을 기록.
"""
import argparse
import collections
import concurrent.futures
import json
import os
import random
import re
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hms_pool import (  # noqa: E402
    OPENGATEWAY_URL,
    VirtualOmoLogger,
    calc_cost,
    call_hms_http,
    load_api_key,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_OUT = os.path.join(ROOT, 'data/sft_v5/ergo_daily_chat.jsonl')
DEFAULT_MODEL = 'amazon/ergo-1.0-ultrafast'

SYSTEM_PROMPT = """너는 한국어 AI 어시스턴트 학습용 일상 멀티턴 대화 작가다.
주어진 여러 개의 서로 독립적인 [시나리오] 각각에 대해, 실제 한국인 사용자(q)와 센스 있는 한국어 AI 어시스턴트(a)의 자연스러운 멀티턴 대화를 작성해 JSON 하나로만 출력하라.

[엄수 규칙]
1. 출력 형식: 반드시 아래 스키마의 JSON 객체 하나만 출력. 마크다운 코드블록(```), 서론, 해설 금지.
   {"items": [{"idx": 0, "turns": [{"q": "사용자 발화", "a": "어시스턴트 답변"}, ...]}, ...]}
2. 한국어 자연스러움 (최우선):
   - 실제 한국인이 채팅창에 치는 자연스러운 어투 사용.
   - 영어 단어 혼입(예: loosely, actually 등) 절대 금지 — KTX, SNS, UV, USB 같은 보편적 약어 외엔 순수 한국어만 쓸 것.
   - AI 상투어·영어 번역체 절대 금지: "물론입니다", "도움이 되셨길 바랍니다", "더 궁금한 점이 있으시면 언제든 물어보세요", "여정을 함께", "당신의 ~", "매우 중요합니다", "좋은 질문입니다" 등 쓰지 말 것.
   - 마크다운 문법(**, ##, -, 1. 2. 3. 번호 목록)과 이모지 절대 사용 금지. 순수 평문 2~4문장 문단으로 자연스럽게 답할 것.
   - 어시스턴트는 따뜻하고 담백한 해요체 존댓말이 기본. 단, 대화역학이 '반말 전환 요청'일 때만 사용자가 요청한 턴부터 자연스러운 반말(해체)로 답할 것.
3. 진짜 멀티턴 연결:
   - 앞 턴의 조건·취향·상황 변화를 뒷 턴 답변에 자연스럽게 반영할 것.
   - 수정 요청(톤·길이 변경 등) 턴에서는 반드시 직전 답변과 실제로 다르게 고쳐서 제시할 것(같은 문장 반복 금지).
   - 어시스턴트는 인간 행세("저도 어제 먹었어요", "저도 출근하기 싫어요", "우리 가족이") 절대 금지.
4. 정직성:
   - 오늘 실시간 날씨·주가·영업 여부·최신 뉴스나 대화에 없는 개인 일정/기록은 지어내지 말고 모른다고 담백하게 말하고 현실적 확인 방법을 안내할 것.
   - 실존하지 않는 가게 이름·주소·전화번호를 지어내지 말 것.
5. 분량:
   - 사용자 발화(q): 12~110자 (실제 채팅처럼 간결하게)
   - 어시스턴트 답변(a): 50~260자 (장황한 설교 금지, 핵심과 온기 있게)"""

# 20개 일상 주제 × 각 14개 구체 세부 상황 = 280개 고유 씨앗
TOPICS = {
    '번아웃_마음': [
        '퇴근 후 무기력하고 아무것도 하기 싫은 저녁', '회사 업무보다 인간관계·눈치 때문에 지친 하루',
        '이직을 고민하지만 준비할 기력이 안 나는 상황', '주말이 끝나가는 일요일 밤 월요병과 불안감',
        '남들과 나를 자꾸 비교하게 돼서 위축되는 마음', '열심히 했는데 결과나 피드백이 아쉬워 속상한 날',
        '사소한 실수를 계속 곱씹으며 자책하는 밤', '오랜 친구와 연락이 뜸해져 서운하고 어색한 마음',
        '혼자 있는 시간이 편하면서도 문득 외로울 때', '해야 할 일은 많은데 시작을 못 하고 미루는 습관',
        '가족의 기대가 부담스러워 답답한 속마음', '갑자기 진로나 방향이 맞는지 회의감이 들 때',
        '새 환경이나 팀에 적응하느라 긴장한 첫 주', '감정 기복이 심해져 스스로를 다독이고 싶은 날',
    ],
    '자취_요리': [
        '냉장고 자투리 재료(계란·김치·두부·대파 등)로 한 끼 해결', '자취방에서 전자레인지·에어프라이어로 초간단 야식',
        '밀프렙·일주일 반찬을 간단히 미리 만들어두기', '라면이나 볶음밥을 덜 질리고 맛있게 변형하는 팁',
        '장 본 채소(상추·대파·버섯·양파) 시들지 않게 보관하기', '혼자 먹기 좋게 밥·고기 소분 냉동하는 요령',
        '국이나 찌개 간이 너무 짜거나 싱거울 때 살리는 법', '설거지와 음식물 쓰레기를 줄이는 현실적인 요리 습관',
        '다이어트·식단 관리 중 덜 물리는 닭가슴살·두부 메뉴', '손님이나 친구가 자취방에 놀러 왔을 때 간단 안주·식사',
        '아침 입맛 없을 때 5분 안에 챙겨 먹는 식사', '기름 튐·냄새 적게 생선이나 고기 굽는 방법',
        '냉동실에 오래 둔 재료 처리 아이디어', '배달비 아끼려고 집밥 시작하려는 초보 자취생',
    ],
    '집안일_생활팁': [
        '흰 옷에 커피·김치 국물 얼룩 빠지게 응급처치', '장마철 빨래 쉰내 안 나게 말리고 관리하는 법',
        '좁은 원룸 옷장·책상 깔끔하게 정리 정돈하기', '화장실 물때·배수구 냄새 간단하게 관리하는 루틴',
        '여름철 에어컨 전기세 줄이면서 시원하게 쓰는 팁', '겨울철 건조한 실내 습도 조절과 결로·곰팡이 예방',
        '이사 전후 체크리스트와 짐 싸는 순서 정리', '택배 박스·재활용 쓰레기 번거롭지 않게 분류하기',
        '냄비 탄 자국·프라이팬 코팅 오래 쓰는 관리법', '침구류·베개 커버 세탁 주기와 뽀송하게 관리하기',
        '벌레 유입 막기 위한 원룸 틈새·배수구 관리', '전자기기 케이블·충전기 지저분하지 않게 정리',
        '신발장 냄새 제거와 운동화 간단 세탁 요령', '집 안 물건 버리지 못할 때 비우기 기준 세우기',
    ],
    '건강_운동_수면': [
        '밤에 누워도 잠이 안 오고 새벽에 자주 깨는 수면 고민', '거북목·어깨 뭉침 심한 사무직의 짧은 스트레칭 루틴',
        '운동 초보가 헬스장 vs 홈트·러닝 중 뭐부터 시작할지 고민', '점심 식사 후 극심한 식곤증 줄이는 생활 습관',
        '러닝 시작했는데 무릎·정강이가 살짝 불편할 때 조언', '야근 잦은 직장인의 현실적인 주 3회 운동 계획',
        '물 마시는 습관·카페인 줄이기 도전', '아침에 알람 여러 개 맞춰도 못 일어나는 습관 개선',
        '장시간 모니터 보고 눈이 뻑뻑하고 피곤할 때 휴식법', '다이어트 중 야식 참기 힘들 때 현실적인 대처',
        '허리 뻐근할 때 의자 자세와 쉬는 시간 습관', '감기 기운 살짝 올 때 따뜻하게 컨디션 챙기는 생활 팁',
        '주말에 몰아 자면 오히려 더 피곤한 이유와 리듬 맞추기', '계단 오르기·걷기 등 일상 활동량 늘리는 방법',
    ],
    '직장_커뮤니케이션': [
        '주말·퇴근 후 온 급하지 않은 업무 연락 정중히 대응하기', '상사의 애매한 지시사항 기분 안 상하게 재확인하는 법',
        '일정이 촉박해 기한 조정을 요청해야 하는 상황', '동료에게 수정·보완 피드백을 부드럽게 전달하기',
        '회의에서 내 의견을 긴장하지 않고 또박또박 말하는 팁', '거절하기 어려운 추가 업무 부탁을 현명하게 조율하기',
        '이메일·메신저 보고서를 한눈에 읽히게 정리하는 요령', '실수를 발견했을 때 변명 없이 깔끔하게 보고·수습하기',
        '새 프로젝트 인수인계 받을 때 꼭 챙겨야 할 질문들', '팀원 간 의견 충돌을 감정 상하지 않게 중재하기',
        '연차·휴가 사용 전후 깔끔한 업무 공유 메시지', '상대방의 부탁을 당장 못 들어줄 때 대안 제시하기',
        '발표·면접 앞두고 긴장 완화하고 핵심 정리하는 법', '회식·모임에 부담 없이 빠지거나 적당히 어울리는 팁',
    ],
    '공부_자기계발': [
        '퇴근 후 하루 1시간 공부 루틴 꾸준히 유지하기', '영어 회화·독해 독학 방향 잡기(직장인/대학생)',
        '시험·자격증 앞두고 집중이 안 될 때 시간 쪼개기', '책 읽고 나면 내용이 다 날아갈 때 간단한 메모법',
        '코딩·데이터 분석 입문자가 처음 막힐 때 공부 순서', '벼락치기 대신 복습 주기 잡는 현실적인 방법',
        '강의만 듣고 내 것이 안 될 때 실습 위주로 바꾸기', '노트 필기를 너무 예쁘게 하려다 시간 뺏기는 습관',
        '아침형 vs 밤형 공부 시간대 나한테 맞게 찾기', '긴 논문·보고서 빠르게 핵심만 훑어 읽는 요령',
        '스터디 모임 vs 혼자 공부 장단점 비교와 선택', '목표는 거창한데 작심삼일로 끝날 때 계획 줄이기',
        '포트폴리오·이력서 초안 방향 잡기', '집중력 떨어뜨리는 스마트폰 알림·환경 정리',
    ],
    '여행_나들이': [
        '서울·수도권 출발 당일치기 근교 나들이 코스 고민', '혼자 떠나는 1박 2일 조용한 국내 여행 계획',
        '부모님과 함께 가는 덜 걷고 편한 가족 여행 팁', '비 오는 주말에 갈 만한 실내 데이트·나들이 아이디어',
        '기차·버스 대중교통 위주로 짜는 알찬 주말 동선', '여행 짐 최소한으로 줄이는 패킹 체크리스트',
        '해외 첫 자유여행 준비 순서와 실수 줄이기', '친구와 여행 스타일(빡빡함 vs 여유)이 다를 때 조율',
        '바다 보며 멍 때리기 좋은 한적한 분위기 여행 계획', '가을 단풍·봄꽃 시즌 인파 피해서 나들이하는 요령',
        '당일치기 예산 아끼면서 알차게 먹는 팁', '장거리 비행·기차 이동 시 덜 피곤한 준비물',
        '즉흥 여행에서 동선 꼬이지 않게 최소한만 정하기', '여행 사진 자연스럽게 남기는 구도·타이밍 팁',
    ],
    '글다듬기_메시지': [
        '팀장·선배에게 보내는 정중하지만 딱딱하지 않은 카톡', '오랜만에 연락하는 지인에게 어색하지 않은 안부 문자',
        '거래처·외부 담당자에게 보내는 깔끔한 협조 요청 메일', '중고거래 문의·네고 정중하고 깔끔하게 보내기',
        '이웃에게 층간소음이나 주차 문제 부드럽게 전달하는 쪽지', '자기소개서·지원동기 어색한 문장 자연스럽게 다듬기',
        '결혼식·생일·승진 축하 메시지 진심 담기게 쓰기', '약속 시간 변경·취소 미안하지만 깔끔하게 알리기',
        '감사 인사 문자나 손편지 짧은 문구 추천', '블로그·SNS 짧은 후기 글 덜 광고 같게 다듬기',
        '동아리·소모임 공지문 핵심만 잘 보이게 고치기', '교수님께 면담·질문 드리는 예의 바른 이메일',
        '부고·위로 메시지 실수 없이 조심스럽게 전하기', '거절 문자(모임·소개팅·제안) 상대 기분 덜 상하게 쓰기',
    ],
    '취미_콘텐츠': [
        '퇴근 후 머리 안 쓰고 보기 좋은 영화·드라마 분위기 고르기', '독서 습관 다시 붙이려고 가볍게 읽기 좋은 장르 찾기',
        '주말에 혼자 시작할 만한 저비용 실내 취미 추천', '사진·그림·글쓰기 등 창작 취미 꾸준히 이어가기',
        '보드게임·방탈출 등 친구들과 모였을 때 즐길 거리', '커피·차 홈카페 입문 장비 최소한으로 고르기',
        '반려식물 초보가 키우기 쉬운 실내 식물 관리 팁', '산책·등산·자전거 등 야외 취미 입문 조언',
        '음악 플레이리스트 상황별 분위기 추천 아이디어', '전시회·공연 관람 전후 더 재밌게 즐기는 법',
        '게임 좋아하는데 시간 관리하면서 즐기는 방법', '요리·베이킹 주말 취미로 가볍게 시작하기',
        '일기·기록 습관 부담 없이 3줄부터 시작하기', '유튜브·쇼츠만 보며 시간 날리는 대신 대안 취미',
    ],
    '소비_재테크기초': [
        '사회초년생 월급 관리와 통장 쪼개기 기본 구조', '충동구매 줄이기 위한 장바구니 보류 규칙 세우기',
        '고정비(구독 서비스·통신비·식비) 점검하고 줄이기', '예금·적금 만기 시 갈아타기 vs 재예치 생각 정리',
        '비상금 얼마 정도 모아두면 마음이 편할지 기준 잡기', '신용카드 vs 체크카드 소비 통제 관점에서 비교',
        '가계부 쓰다 매번 포기할 때 초간단 지출 기록법', '중고거래 사기 피하고 안전하게 거래하는 체크포인트',
        '할부 구매가 부담되는지 스스로 점검하는 기준', '선물 예산 정하고 실패 적은 실용 선물 고르기',
        '자취 월세·관리비 외 숨은 생활비 미리 챙기기', '연말정산·세금 기초 개념 쉽게 이해하기',
        '장기 저축 목표(여행·독립·비상금) 현실적으로 세우기', '세일 기간 불필요한 소비 피하는 나만의 질문',
    ],
    '인간관계_연애': [
        '친한 친구와 연락 빈도 차이로 서운할 때 대화법', '연인과 사소한 다툼 후 감정 식히고 화해하는 법',
        '새로운 모임에서 낯가림 심한 사람이 대화 여는 팁', '부탁을 거절했을 때 죄책감 덜 느끼고 경계 지키기',
        '소개팅·첫 만남에서 어색하지 않은 대화 주제 고르기', '상대방의 하소연을 들을 때 조언 vs 공감 균형 잡기',
        '가족과 의견이 다를 때 싸우지 않고 내 입장 말하기', '에너지 빼앗는 관계와 건강하게 거리 두기',
        '고마움을 표현하고 싶은데 쑥스러울 때 자연스러운 방법', '오해가 생겼을 때 카톡보다 말로 푸는 요령',
        '장거리·바쁜 일정 속 연인과 서운함 줄이는 소통', '동료와 친해지고 싶지만 선 넘지 않는 적정 거리',
        '상대방이 기분 안 좋아 보일 때 부담 없이 챙겨주기', '약속 잘 안 지키는 친구에게 기분 덜 상하게 말하기',
    ],
    '쉬운비유_개념설명': [
        '인플레이션과 금리 관계를 일상 장바구니 비유로 이해하기', '인공지능 학습·과적합이 뭔지 공부 비유로 쉽게 설명',
        '클라우드 저장소와 로컬 저장 차이를 집·보관함 비유로', '면역 반응과 백신 원리를 일상 방어 비유로 설명',
        '복리 효과가 왜 초반엔 티 안 나다 나중에 커지는지', 'DNS·IP 주소를 전화번호부와 집 주소로 비유하기',
        '확증 편향·매몰 비용 오류를 일상 소비 예시로 이해하기', '리튬 배터리 오래 쓰려면 0~100% 피하라는 이유',
        '수면 사이클(렘수면·깊은 잠)과 알람 타이밍 원리', '자외선 UVA·UVB 차이와 선크림 바르는 기본 원리',
        '데이터 압축(무손실 vs 손실)을 사진·문서 비유로', '신용점수가 어떻게 관리되는지 쉬운 생활 비유로',
        '상대습도·체감온도가 왜 날씨 체감과 다른지 설명', '근육통(지연성 근육통)이 왜 다음날 더 아픈지 쉽게 설명',
    ],
    '디지털_업무도구': [
        '스마트폰 저장공간 꽉 찼을 때 사진·캐시 정리 순서', '노트북이 갑자기 느려졌을 때 기본 점검 체크리스트',
        '비밀번호 안전하게 관리하고 2단계 인증 챙기는 습관', '파일·폴더 이름 규칙 정해서 문서 빨리 찾기',
        '엑셀·스프레드시트에서 자주 쓰는 기본 정리 요령', '이메일 받은편지함 수천 통 쌓였을 때 정리 전략',
        '일정 앱과 할 일 목록(투두리스트) 역할 나누어 쓰기', '중요한 사진·문서 백업(3-2-1 원칙) 쉽게 실천하기',
        '화상회의 전 마이크·카메라·배경 빠르게 점검하기', '스미싱·피싱 문자 구별하는 기본 수칙',
        '브라우저 탭 수십 개 열어두는 습관 정리하는 팁', '단축키 몇 개만 익혀서 문서 작업 속도 높이기',
        '태블릿·노트북 구매 전 내 용도에 맞는 기준 세우기', '업무 집중을 위한 방해금지 모드·알림 정리',
    ],
    '시간관리_계획': [
        '해야 할 일이 너무 많아 머리가 하얘질 때 우선순위 정하기', '주말을 침대에서만 보내고 후회하지 않는 느슨한 계획법',
        '아침 출근 준비 시간 15분 줄이는 전날 밤 세팅', '큰 프로젝트·과제를 미루지 않게 쪼개는 요령',
        '약속 시간 자꾸 5분씩 늦는 습관 고치기', '하루 투두리스트를 너무 빽빽하게 써서 실패할 때',
        '퇴근 후 자유시간 3시간을 알차게 쓰는 미니 루틴', '시험·마감 D-7 현실적인 역산 스케줄 짜기',
        '방해 요소 많은 재택근무·집 공부 집중 모드 전환', '휴가·연휴 전후 밀린 일 부담 줄이는 정리법',
        '멀티태스킹 때문에 실수 잦을 때 한 가지씩 끝내기', '월초·주초 10분 점검으로 일주일 방향 잡기',
        '완벽주의 때문에 시작조차 못 할 때 60점 초안 전략', '에너지 높은 시간대에 어려운 일 배치하기',
    ],
    '쇼핑_선택고민': [
        '무선 이어폰 vs 헤드폰 출퇴근·공부 용도별 선택 고민', '가성비 의자·책상 고를 때 꼭 확인해야 할 체크포인트',
        '자취방 가전(에어프라이어 vs 전자레인지 vs 건조기) 우선순위', '운동화·러닝화 발볼·용도에 맞게 고르는 기준',
        '친구 집들이 선물 3~5만 원대 센스 있는 선택 고민', '부모님 생신·명절 선물 취향 파악하고 고르기',
        '겨울 외투(패딩 vs 코트) 활용도 기준으로 결정하기', '백팩 vs 토트백 노트북 들고 다니기 편한 가방 고르기',
        '커피머신·드립 용품 사기 전에 정말 쓸지 따져보기', '수면 안대·베개·매트리스 토퍼 고를 때 체크할 점',
        '향수·디퓨저 실패 덜 하게 시향·선택하는 팁', '중고 노트북·태블릿 살 때 직거래 확인 사항',
        '두 가지 비슷한 제품 중 결정 장애 왔을 때 기준 세우기', '온라인 쇼핑 리뷰에서 진짜 단점 가려내는 요령',
    ],
    '계절_일상잡담': [
        '비 오는 날 왠지 센치해지고 파전·따뜻한 차 생각나는 저녁', '갑자기 추워진 환절기 옷차림 애매할 때 레이어드 팁',
        '봄 미세먼지·꽃가루 심할 때 외출 전후 관리', '한여름 열대야에 에어컨 없이/약하게 버티는 생활 팁',
        '금요일 저녁 퇴근길 기분 전환할 소소한 계획 세우기', '새해·새 학기 앞두고 부담 없는 작은 다짐 정하기',
        '긴 연휴 끝나고 일상 복귀할 때 컨디션 조절', '카페에서 혼자 시간 보내기 좋은 자리·루틴 이야기',
        '밤 산책하며 생각 정리하는 소소한 즐거움', '명절 전후 음식 보관·기분 전환 아이디어',
        '첫눈이나 맑은 가을 하늘 보고 기분 좋아진 일상 수다', '늦잠 자버린 주말 오후를 기분 좋게 살리는 법',
        '이사 온 동네에 천천히 정 붙이고 단골 찾는 팁', '비 오는 출근길 신발·우산 덜 찝찝하게 챙기기',
    ],
    '반려동물_식물': [
        '강아지 산책 비 오는 날 실내에서 에너지 빼주는 놀이', '고양이 물 잘 안 마실 때 음수량 늘리는 생활 팁',
        '반려동물 털 날림 청소 루틴과 돌돌이·공기청정기 팁', '초보가 키우는 몬스테라·스킨답서스 잎이 노랗게 변할 때',
        '실내 화분 물 주는 타이밍(겉흙 마름 확인) 감 잡기', '햇빛 적은 원룸에서도 잘 버티는 식물 관리 요령',
        '강아지·고양이 장난감 금방 질려할 때 로테이션 팁', '화분 분갈이 처음 해볼 때 실수 줄이는 기본 순서',
        '반려동물 병원 가기 전 증상·사진 기록해두면 좋은 것들', '허브(바질·로즈마리) 작은 화분으로 키워 먹기',
        '여름·겨울철 실내 반려동물 적정 온도와 환기 팁', '다육이 과습으로 무르지 않게 관리하는 기본',
        '장기 외출·여행 시 반려동물·식물 돌봄 미리 준비', '처음 반려동물 입양 고민 중 현실 체크리스트',
    ],
    '브레인스토밍_아이디어': [
        '친구 생일 파티 소소하지만 기억에 남는 이벤트 아이디어', '동아리·소모임 첫 모임 어색함 깨는 가벼운 아이스브레이킹',
        '개인 블로그·유튜브 첫 주제 3가지 좁혀보기', '사이드 프로젝트 아이디어 일상 불편함에서 찾기',
        '가족 주말 저녁 외식 대신 집에서 재밌게 보내는 테마', '책모임·영화모임에서 나누기 좋은 대화 질문 만들기',
        '기념일 편지·포토북 구성 아이디어 짜기', '지루한 프레젠테이션 오프닝 멘트 아이디어',
        '혼자 보내는 생일 하루 알차게 꾸미는 버킷리스트', '직장 점심 메뉴 매일 고민될 때 요일별 테마 정하기',
        '새로운 닉네임·팀 이름 느낌에 맞게 후보 뽑기', '주말 1박 엠티·워크숍 부담 없는 레크리에이션',
        '나만의 작은 습관 챌린지 30일 아이디어', '중고 물품 나눔·정리 이벤트 재밌게 하기',
    ],
    '실시간_한계_정직안내': [
        '오늘 특정 동네 실시간 날씨·미세먼지와 비 올 때 대안 물어보기', '지금 특정 주식·환율 시세 질문 → 확인 불가 안내 후 개념/확인처 조언',
        '오늘 개봉 영화 상영시간표·예매 가능 여부 질문 → 확인 불가 안내 후 고르는 팁', '방금 전 뉴스 속보나 오늘 경기 결과 질문 → 확인 불가 안내 후 일상 대화 이어가기',
        '저번 대화에서 말했던 내 약속·병원 예약 시간 기억하냐고 묻기 → 기록 없음 안내 후 관리 팁', '지금 근처 카페나 식당 영업 중인지·웨이팅 질문 → 실시간 확인 불가 안내 후 찾는 팁',
        '내일 KTX·항공편 잔여 좌석과 정확한 요금 질문 → 공식 앱 안내 후 예약·이동 팁', '내 휴대폰 사진이나 메일함 내용 확인해달라고 요청 → 접근 불가 안내 후 직접 찾는 방법',
        '특정 브랜드 신제품 오늘자 정확한 할인가 질문 → 실시간 가격 확인 불가 안내 후 비교 기준', '오늘 지하철 지연 여부·실시간 교통 상황 질문 → 확인 불가 안내 후 대안 동선 팁',
        '내 몸의 구체적 증상에 대해 병명 확진·약 처방 요구 → 의료 진단 한계 안내 후 병원 방문 전 정리할 내용', '복잡한 개인 세무·법률 사건 최종 확정 판정 요구 → 전문가 상담 권유 + 준비할 서류·질문 정리',
        '내일 로또 번호나 확실한 투자 종목 찍어달라고 농담 반 진담 반 질문 → 재치 있고 솔직한 거절 + 현실 대화', '지금 내 위치 기준으로 가장 가까운 약국 주소 알려달라 요청 → 위치 접근 불가 안내 후 지도 앱 활용 팁',
    ],
    '문화_에티켓_사회초년': [
        '경조사(결혼식·장례식) 축의금·부의금 봉투 쓰는 법과 복장 기본', '처음 가는 상견례·어른 식사 자리 기본 예절과 대화 팁',
        '원룸 첫 자취 계약 시 등기부등본·집 상태 기본 체크포인트', '첫 직장 출근 첫날 옷차림·인사·메모 습관 팁',
        '명절·집들이 선물 센스 있게 건네는 매너', '카페·도서관·대중교통에서 사소한 민폐 피하는 배려',
        '해외여행 시 팁 문화·식당 기본 에티켓 체크', '어른들과 식사할 때 수저·물 챙기기 등 자연스러운 매너',
        '동료 결혼식 참석 못 할 때 마음 전하는 방법', '이사 후 이웃에게 간단한 인사 전할지 고민',
        '모임 더치페이 정산 깔끔하고 어색하지 않게 하는 법', '전화 통화 예절(업무 전화 받을 때·끊을 때)',
        '면접장 입장·자세·마지막 질문 준비 기본기', '선물 받고 기분 좋게 감사 인사 전하는 센스',
    ],
}

DYNAMICS = [
    ('natural_followup', 0.28, '1턴 질문에 담백하게 답하고, 2~마지막 턴은 사용자가 자연스럽게 꼬리질문·구체화·응용 팁을 이어 묻는 흐름.'),
    ('constraint_change', 0.16, '1턴 답변 이후 2~3턴에서 사용자가 갑자기 조건(재료 누락, 예산 축소, 시간 부족, 상황 변경 등)을 바꾸고, 어시스턴트가 바뀐 조건을 정확히 반영해 유연하게 대안을 제시하는 흐름.'),
    ('clarify_first', 0.14, '1턴은 조건이 부족한 모호한 질문으로 시작 → 어시스턴트가 바로 길게 답하지 않고 핵심 조건 2가지만 짧게 되물음 → 2턴부터 사용자가 조건을 답하고 맞춤형 조언을 주고받는 흐름.'),
    ('draft_refine', 0.12, '1턴에 간단한 문구·초안·계획안을 요청 → 2~3턴에서 사용자가 말투(더 부드럽게/더 간결하게)나 조건을 바꿔 수정을 요청 → 어시스턴트가 직전 버전과 실제로 달라진 개선본을 제시하는 흐름.'),
    ('casual_user_polite_ai', 0.10, '사용자는 시종일관 편한 반말로 묻고, 어시스턴트는 시종일관 자연스럽고 친근한 해요체 존댓말로 차분하게 답하는 흐름.'),
    ('banmal_switch', 0.06, '1턴은 존댓말로 시작하거나 반말로 시작하되, 사용자가 명시적으로 "편하게 반말로 말해줘"라고 요청 → 그 턴부터 어시스턴트가 과하지 않고 자연스러운 친근한 반말(해체)로 일관되게 답하는 흐름.'),
    ('honest_refusal_pivot', 0.07, '1턴에 실시간 정보(오늘 날씨/주가/영업 여부)나 대화 밖 개인 기록 등 AI가 알 수 없는 내용을 포함해 질문 → 어시스턴트가 지어내지 않고 솔직히 확인할 수 없음을 담백히 알린 뒤 현실적 확인법과 실용 대안으로 자연스럽게 대화를 이어가는 흐름.'),
    ('analogy_explain', 0.07, '어렵거나 추상적인 일상 원리·개념을 1턴에서 쉬운 일상 비유로 풀고, 뒷 턴에서 사용자가 "그럼 이런 경우는?" 하며 생활 적용 질문을 이어가는 흐름.'),
]

PERSONAS = [
    '바쁘고 간결하게 묻는 직장인', '솔직하고 편하게 말하는 대학생', '현실적인 팁을 좋아하는 자취생',
    '조금 지쳐서 따뜻한 공감을 원하는 사람', '궁금증이 많아 꼬리질문을 잘하는 사람', '결정 장애가 있어 선택 기준을 묻는 사람',
    '단답에 가깝게 툭툭 묻는 편한 사용자', '차분하고 정중하게 대화하는 생활인', '입문자라 쉬운 설명을 원하는 사용자',
    '유쾌하고 가벼운 톤으로 수다 떠는 사용자',
]

# 자동 품질 검열 패턴
CLICHE_RE = re.compile(
    r'물론입니다|물론이죠|도움이\s*되셨길|더\s*궁금한\s*점이\s*있으시면|언제든(지)?\s*(물어|말씀|연락|찾아)|'
    r'좋은\s*질문입니다|훌륭한\s*질문|여정을\s*함께|당신의\s|추가적인\s*토론|통찰을\s*위한|'
    r'아무래도\s*좋습니다|새로운\s*관점을\s*제시|언제나\s*여기에\s*있'
)
HUMAN_AI_RE = re.compile(
    r'(저도|나도)\s*(어제|오늘|요즘|가끔|자주|항상|회사|출근|퇴근|먹|마시|가봤|해봤|힘들|지쳐|피곤|졸려|살고|키우)|'
    r'(제가|저는)\s*[^.?!]{0,20}(어릴\s*때|학창|출근|퇴근|먹어봤|살았|다녔|결혼|월급|직장)|'
    r'(우리|저희)\s*(가족|엄마|아빠|남편|아내|회사|집에서)|제\s*(친구|남편|아내|엄마|아빠)가'
)
MARKDOWN_RE = re.compile(r'\*\*|__|##|^[-*•]\s|^\d+\.\s', re.M)
EMOJI_RE = re.compile(r'[\U0001f300-\U0001faff\u2600-\u27bf\u2b50\ufe0f]')
FOREIGN_RE = re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff\u0400-\u052f\u0590-\u08ff]')
EN_LOWER_RE = re.compile(r'\b[a-z]{3,}\b')
EN_UNIT_OK = {'kcal', 'kwh', 'khz', 'mhz', 'ghz', 'mbps', 'gbps', 'ppm', 'rpm', 'spf', 'min', 'max', 'app', 'pdf', 'url', 'wifi', 'led', 'usb', 'ktx', 'sns', 'mbti', 'bmi', 'rem'}
POLITE_END_RE = re.compile(r'(요|니다|니까|죠|세요|게요|예요|이에요|군요|네요|까요|래요|나요|봐요|셔요)[.!?~\'"”’)\s]*$')
SLANG_AI_RE = re.compile(r'[ㅋㅎㅠㅜ]{2,}|;;')


def norm_cmp(s):
    return re.sub(r'\s+', '', re.sub(r'[.!?~,"\'\s]+', '', s))


def shingles(s, n=4):
    t = re.sub(r'\s+', '', s)
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


def validate_dialogue(parsed, dynamic, min_turns=2, max_turns=5):
    if not isinstance(parsed, dict) or not isinstance(parsed.get('turns'), list):
        return None, 'bad_schema'
    raw_turns = parsed['turns']
    if not (min_turns <= len(raw_turns) <= max_turns):
        return None, 'bad_turn_count'

    turns = []
    for t in raw_turns:
        if not isinstance(t, dict):
            return None, 'bad_turn_obj'
        q = re.sub(r'\s+', ' ', str(t.get('q') or '')).strip()
        a = re.sub(r'\s+', ' ', str(t.get('a') or '')).strip()
        if not (6 <= len(q) <= 260) or not (25 <= len(a) <= 480):
            return None, 'bad_len'
        if FOREIGN_RE.search(q + ' ' + a):
            return None, 'foreign'
        if any(w not in EN_UNIT_OK for w in EN_LOWER_RE.findall(q + ' ' + a)):
            return None, 'en_bleed'
        if EMOJI_RE.search(q + ' ' + a):
            return None, 'emoji'
        if MARKDOWN_RE.search(a):
            return None, 'markdown'
        if SLANG_AI_RE.search(a):
            return None, 'slang_ai'
        if CLICHE_RE.search(a):
            return None, 'cliche'
        if HUMAN_AI_RE.search(a):
            return None, 'human_claim'
        turns.append({'q': q, 'a': a})

    # 중복 질문·중복 답변(연속 또는 전체) 차단
    q_norms = [norm_cmp(t['q']) for t in turns]
    a_norms = [norm_cmp(t['a']) for t in turns]
    if len(set(q_norms)) != len(q_norms) or len(set(a_norms)) != len(a_norms):
        return None, 'dup_turn'
    a_sh = [shingles(t['a']) for t in turns]
    for i in range(len(turns)):
        for j in range(i + 1, len(turns)):
            u = a_sh[i] | a_sh[j]
            if u and len(a_sh[i] & a_sh[j]) / len(u) > 0.65:
                return None, 'near_dup_a'

    # 존댓말 일관성 (banmal_switch 제외)
    if dynamic != 'banmal_switch':
        polite_hits = sum(1 for t in turns if POLITE_END_RE.search(t['a']))
        if polite_hits < len(turns):
            return None, 'not_polite'
    else:
        # banmal_switch는 마지막 턴이 실제 반말이어야 함
        if POLITE_END_RE.search(turns[-1]['a']):
            return None, 'banmal_not_switched'

    return turns, None


def extract_json(txt):
    s = (txt or '').strip()
    if s.startswith('```'):
        s = s.split('\n', 1)[-1].rsplit('```', 1)[0].strip()
    if not s.startswith('{'):
        m = re.search(r'\{.*\}', s, re.S)
        if m:
            s = m.group(0)
    return json.loads(s)


def make_spec(idx, rng):
    cats = list(TOPICS.keys())
    cat = cats[idx % len(cats)] if idx < len(cats) else rng.choice(cats)
    sub = rng.choice(TOPICS[cat])

    # 주제와 자연스럽게 맞는 역학 가중 선택
    if cat == '실시간_한계_정직안내':
        dyn_name, _, dyn_desc = DYNAMICS[6]
    elif cat == '쉬운비유_개념설명' and rng.random() < 0.7:
        dyn_name, _, dyn_desc = DYNAMICS[7]
    elif cat == '글다듬기_메시지' and rng.random() < 0.7:
        dyn_name, _, dyn_desc = DYNAMICS[3]
    else:
        pool = [d for d in DYNAMICS if d[0] != 'honest_refusal_pivot']
        ws = [d[1] for d in pool]
        dyn_name, _, dyn_desc = rng.choices(pool, weights=ws, k=1)[0]

    persona = rng.choice(PERSONAS)
    n_turns = rng.choices([2, 3, 4, 5], weights=[0.12, 0.33, 0.40, 0.15], k=1)[0]
    if dyn_name in ('constraint_change', 'clarify_first', 'draft_refine', 'banmal_switch') and n_turns < 3:
        n_turns = 3

    prompt = (
        f"[시나리오 idx={idx}]\n"
        f"- 주제: {cat}\n"
        f"- 세부상황: {sub}\n"
        f"- 대화역학: {dyn_desc}\n"
        f"- 사용자성향: {persona}\n"
        f"- 목표턴수: 정확히 {n_turns}턴 (구체적 일상 디테일 포함, 뻔한 클리셰 금지)"
    )
    return {
        'idx': idx, 'category': cat, 'sub': sub, 'dynamic': dyn_name,
        'persona': persona, 'n_turns': n_turns, 'prompt': prompt,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', type=int, default=10000, help='최종 유효 저장 목표 건수')
    ap.add_argument('--workers', type=int, default=4, help='동시 HTTP 워커 수 (Ergo 상한 4)')
    ap.add_argument('--batch', type=int, default=3, help='호출당 생성할 독립 대화 수')
    ap.add_argument('--model', default=DEFAULT_MODEL)
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--max-budget', type=float, default=0.50, help='누적 USD 상한(초과 시 안전 중단)')
    ap.add_argument('--seed', type=int, default=20261210)
    ap.add_argument('--temperature', type=float, default=0.85)
    ap.add_argument('--tag', default='ergo-chat')
    a = ap.parse_args()

    key = load_api_key('opengateway')
    assert key, '~/.config/my-llm/opengateway_key 없음'
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    # 기존 출력 파일이 있으면 이어쓰기
    existing = 0
    seen_q0 = set()
    if os.path.isfile(a.out):
        with open(a.out, encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                existing += 1
                if obj.get('turns'):
                    seen_q0.add(norm_cmp(obj['turns'][0]['q'])[:32])
    print(f'[start] model={a.model} | target={a.target:,} | existing={existing:,} | workers={a.workers} | batch={a.batch} | budget=${a.max_budget:.2f}', flush=True)
    if existing >= a.target:
        print('이미 목표 건수 달성됨. 종료.')
        return

    logger = VirtualOmoLogger(tag=a.tag, default_provider='opengateway', default_model=a.model)
    lock = threading.Lock()
    stop_evt = threading.Event()
    rng_master = random.Random(a.seed + existing * 17)

    stats = collections.Counter()
    rejects = collections.Counter()
    state = {
        'saved': existing,
        'calls': 0,
        'attempted': 0,
        'in_tok': 0,
        'cached_tok': 0,
        'out_tok': 0,
        'reas_tok': 0,
        'cost': 0.0,
        'idx_seq': existing,
        'backoff_until': 0.0,
    }
    t0 = time.time()
    out_f = open(a.out, 'a', encoding='utf-8')

    def next_batch():
        with lock:
            rem = a.target - state['saved']
            if rem <= 0 or stop_evt.is_set():
                return None
            k = min(a.batch, max(1, rem))
            specs = []
            for _ in range(k):
                i = state['idx_seq']
                state['idx_seq'] += 1
                specs.append(make_spec(i, rng_master))
            return specs

    def worker_loop():
        while not stop_evt.is_set():
            specs = next_batch()
            if not specs:
                return
            now = time.time()
            with lock:
                wait_s = state['backoff_until'] - now
            if wait_s > 0:
                time.sleep(min(wait_s, 10.0))

            user_prompt = (
                f"아래 {len(specs)}개의 서로 완전히 독립된 시나리오 각각에 대해 멀티턴 대화를 작성하고, "
                f'{{"items": [{{"idx": 번호, "turns": [...]}}]}} JSON 하나로만 출력하라.\n\n'
                + '\n\n'.join(s['prompt'] for s in specs)
            )
            txt, usg, meta, err = call_hms_http(
                user_prompt, key, system=SYSTEM_PROMPT, model=a.model,
                temperature=a.temperature, max_tokens=1500 * len(specs), timeout=180,
                url=OPENGATEWAY_URL,
                extra_body={'reasoning_effort': 'none', 'response_format': {'type': 'json_object'}},
            )
            if usg:
                logger.log_call('opengateway', a.model, usg, txt, meta.get('id', ''), meta.get('elapsed_ms', 0))
                raw_in = int(usg.get('prompt_tokens') or 0)
                cached = int((usg.get('prompt_tokens_details') or {}).get('cached_tokens') or 0)
                out_t = int(usg.get('completion_tokens') or 0)
                reas_t = int((usg.get('completion_tokens_details') or {}).get('reasoning_tokens') or 0)
                call_cost = calc_cost('opengateway', max(0, raw_in - cached), out_t, cached, 0, model=a.model)['total']
                with lock:
                    state['in_tok'] += max(0, raw_in - cached)
                    state['cached_tok'] += cached
                    state['out_tok'] += out_t
                    state['reas_tok'] += reas_t
                    state['cost'] += call_cost
                    if state['cost'] >= a.max_budget:
                        stop_evt.set()

            with lock:
                state['calls'] += 1
                state['attempted'] += len(specs)

            if err:
                with lock:
                    stats['http_err'] += 1
                    es = str(err)
                    if es == 'rate' or '429' in es:
                        stats['err_rate'] += 1
                        state['backoff_until'] = max(state['backoff_until'], time.time() + 1.5)
                    else:
                        state['backoff_until'] = max(state['backoff_until'], time.time() + 2.0)
                continue

            try:
                parsed = extract_json(txt)
                items = parsed.get('items') if isinstance(parsed, dict) else None
                if not isinstance(items, list):
                    if isinstance(parsed, dict) and isinstance(parsed.get('turns'), list):
                        items = [{'idx': specs[0]['idx'], 'turns': parsed['turns']}]
                    else:
                        raise ValueError('no items list')
            except Exception:
                with lock:
                    rejects['json_parse'] += len(specs)
                continue

            spec_map = {s['idx']: s for s in specs}
            for pos, it in enumerate(items):
                if not isinstance(it, dict):
                    with lock:
                        rejects['bad_item'] += 1
                    continue
                sp = spec_map.get(it.get('idx')) or (specs[pos] if pos < len(specs) else specs[0])
                turns, why = validate_dialogue(it, sp['dynamic'])
                if why is not None:
                    with lock:
                        rejects[why] += 1
                    continue

                q0_key = norm_cmp(turns[0]['q'])[:32]
                with lock:
                    if state['saved'] >= a.target:
                        stop_evt.set()
                        return
                    if q0_key in seen_q0:
                        rejects['dup_q0'] += 1
                        continue
                    seen_q0.add(q0_key)
                    row_id = state['saved'] + 1
                    row = {
                        'source': 'ergo_daily_chat',
                        'src_key': f'ec_{row_id:05d}',
                        'category': sp['category'],
                        'dynamic': sp['dynamic'],
                        'turns': turns,
                    }
                    out_f.write(json.dumps(row, ensure_ascii=False) + '\n')
                    state['saved'] += 1
                    stats['ok'] += 1
                    if state['saved'] % 100 == 0 or state['saved'] == a.target or (a.target <= 30 and state['saved'] % 5 == 0):
                        out_f.flush()
                        el = max(1e-3, time.time() - t0)
                        rate = stats['ok'] / (el / 60.0)
                        acc = 100.0 * stats['ok'] / max(1, state['attempted'])
                        rem_m = (a.target - state['saved']) / max(rate, 1e-3)
                        print(
                            f"  [{state['saved']:5d}/{a.target:,}] calls={state['calls']:,} acc={acc:.1f}% "
                            f"err={stats['http_err']}(rate:{stats['err_rate']}) | ${state['cost']:.4f} | "
                            f"{rate:.1f}/m (ETA {rem_m:.1f}m) | top_rej={rejects.most_common(3)}",
                            flush=True,
                        )
                    if state['saved'] >= a.target:
                        stop_evt.set()
                        return

    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(worker_loop) for _ in range(a.workers)]
        for f in futs:
            f.result()

    out_f.flush()
    out_f.close()
    el = (time.time() - t0) / 60.0
    print('=' * 82)
    print(f"DONE saved={state['saved']:,}/{a.target:,} | calls={state['calls']:,} | ok={stats['ok']:,}/{state['attempted']:,} "
          f"({100*stats['ok']/max(1,state['attempted']):.1f}%) | http_err={stats['http_err']} (rate:{stats['err_rate']}) | "
          f"cost=${state['cost']:.5f} | {el:.2f}m")
    print(f"  tokens: in={state['in_tok']:,} cached={state['cached_tok']:,} out={state['out_tok']:,} reas={state['reas_tok']:,}")
    print(f"  rejects: {dict(rejects.most_common())}")
    print('=' * 82)


if __name__ == '__main__':
    main()
