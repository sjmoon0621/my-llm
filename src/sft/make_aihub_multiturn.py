"""AI-Hub 멀티세션 대화(009·010·011) → SFT v5 편입 후보 JSONL (순수 로컬 정제, 2차).

    .venv/bin/python src/sft/make_aihub_multiturn.py --seed 42
    .venv/bin/python src/sft/make_aihub_multiturn.py --seed 42 --limit-files 300 --out-dir /tmp/aihub_smoke   # 소규모 검증

입력 (data/ai hub/ 읽기 전용, Training 라벨링 `TL_*.zip` 만 — TS_/VL_/VS_ 는 열지 않는다)
    009 기술과학 · 010 사회과학 · 011 일상대화   02.라벨링데이터/TL_session{2,3,4}.zip
        JSON 1개 = 세션 2개(이전 세션 포함). speaker1(사용자) → speaker2(어시스턴트) 교대.
        speaker2 턴에만 context(검색어·문서)와 selectedContents(문서 문장별 True/False)가 붙는다.
    평가셋 누수 점검: data/bench/v2_*.jsonl · data/eval/csat_reading.jsonl (읽기만)

출력 (기본 data/sft_v5/ — 이미 있으면 --overwrite 없이는 멈춘다)
    aihub_multiturn_rag.jsonl   {source, src_key, origin, turns:[{q,a} | {q,call,result,a}]}
    aihub_clean_report.md       단계별 탈락(funnel)·세부 사유 · 인간/합성 비율 · 분포 · 결함 6종 정량 스캔 · 샘플 15건

라이선스: AI-Hub 원문은 외부 LLM API로 보내지 않는다. 이 파일은 표준 라이브러리와 src/bpe.py 만 쓰고
네트워크·하위 프로세스를 쓰지 않는다. 모든 정제는 아래의 규칙·휴리스틱이다.

세션이 한 단계에서 탈락하면 그 뒤 단계는 보지 않는다(funnel 은 이 순서 그대로).

┌──────────────────┬────────────────────────────────────────────────────────────────────────┐
│ 단계             │ 규칙                                                                    │
├──────────────────┼────────────────────────────────────────────────────────────────────────┤
│ dup_sid · alt    │ sessionID 중복 제거 · speaker1→speaker2 엄격 교대(끝의 짝 없는 발화만 자름)  │
│ 오프너 트리밍      │ 앞 3턴 중 인사·챗봇 소개·페르소나 선언이 있는 마지막 턴까지 앞을 자르고,      │
│                  │ 첫 질문이 앞 맥락에 기대면(그렇군요·맞아요·이 영화…) 그 턴도 자른다          │
│ farewell         │ 감사·작별·끝인사 턴에서 뒤를, 합성은 말미 맞장구도 잘라낸다(최소 2턴·검색 1턴)      │
│ call_fix         │ 검색어가 잘렸거나 문장 파편이면 깨끗한 문서 제목으로 바꾸고, 검색어가 질문·앞  │
│                  │ 맥락에 없으면(텔레파시 검색) 탈락                                         │
│ dup_call         │ 같은 call 이 되풀이되면 앞 result 에 True 문장이 다 있을 때만 일반 후속 턴으로 │
│                  │ 바꾸고, 아니면 세션 탈락 → 세션 안 call 중복 0                            │
│ direct_answer    │ 첫 검색 전에 지식 질문을 도구 없이 40자 이상 직답하면 탈락                  │
│ grounding·encyclo│ 검색 턴은 True 문장과 겹쳐야 하고, 일반 턴은 앞 맥락에 없는 사실 숫자·새 사실  │
│                  │ 을 단정하면 탈락                                                        │
│ eval_leak        │ 평가셋 질문·문서 제목·수능 지문과 겹치면 탈락                             │
│ 나머지           │ 역질문 · 정체성 · 인간 행세 · 번역체 · 영어 · 위키 깨짐 · 존댓말 · 슬랭 ·    │
│                  │ 단답·반복 · BPE v6 토큰 ≤ 3,072 (build() 와 같은 시퀀스 길이)              │
└──────────────────┴────────────────────────────────────────────────────────────────────────┘

10차 보강: 첫 턴이 질문 없는 진술이거나 반응·접속어(저도·아직은·…겠죠)로 시작하면 그 턴을 자르고, 지문 문장 중 한글 없는 영어 문장(소제목 잔재)은
      건너뛰며, 답변 끝의 짧은 감탄 문장(정말 멋지네요!)은 떼어 낸다.
origin: 참가자 ID가 G로 시작(GA/GC/GE)하면 LLM 합성(synth), 아니면 인간 작성(human).
선택: 009·010·011 에 균등 상한을 두고(--max-rag 15,000 / 3), 데이터셋마다 human 을 먼저 전부 넣은 뒤
      남는 자리만 깨끗한 synth 를 seed 로 무작위 선택한다. 통과 수가 모자라면 채우지 않는다(10,000 미만이면 경고).

⚠️ 병합 전 확인: train_sft.turns_of() 는 turns 에서 q,a 만 읽는다. 이 파일의 call/result 는
   혼합 턴을 지원하도록 학습 코드를 고치기 전까지 무시된다 (이 스크립트는 train_sft.py 를 건드리지 않는다).
"""
import argparse
import collections
import html
import json
import multiprocessing as mp
import os
import random
import re
import sys
import unicodedata
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from bpe import BPE  # noqa: E402

AIHUB = ROOT / "data" / "ai hub"
TOKENIZER = ROOT / "data" / "tokenizer" / "bpe_v6_32k.json"
RAG_SETS = {
    "009": ("009.전문분야_기술과학_한국어 멀티세션 데이터", "aihub_009_mtrag"),
    "010": ("010.전문분야_사회과학_한국어 멀티세션 데이터", "aihub_010_mtrag"),
    "011": ("011.일상대화 한국어 멀티세션 데이터", "aihub_011_mtrag"),
}
RAG_ZIP_DIR = "3.개방데이터/1.데이터/Training/02.라벨링데이터"
EVAL_Q_FILES = ("data/bench/v2_keys_AC.jsonl", "data/bench/v2_setB_L.jsonl", "data/bench/v2_setB_S.jsonl")
EVAL_DOC_FILES = ("data/bench/v2_candidates.jsonl", "data/bench/v2_setB_L.jsonl", "data/bench/v2_setB_S.jsonl")
EVAL_CSAT = "data/eval/csat_reading.jsonl"

RES_MIN, RES_TARGET, RES_MAX = 250, 450, 900     # 검색 결과(《제목》 포함) 길이 — 하네스 상한은 1,000자
MIN_TURNS, MAX_TURNS = 2, 6
DIRECT_MIN = 40                                  # 검색 전 지식 질문에 도구 없이 이 길이 이상 직답하면 탈락
MAX_TOKENS = 3072                                # block 4096 에 여유
A_MIN, Q_MIN = 15, 5                             # 답변 최소 15자, 질문 최소 5자
CHUNK = 400                                      # 워커 한 번에 읽을 JSON 수
PAIRS_CAP = 20000                                # 근거성 대조실험에 쓸 (문서, 답변) 쌍의 메모리 상한
TARGET_MIN = 10000                               # 목표 하한 — 미달이면 채우지 않고 경고


# ───────────────────────────────────────────────────────── 1. 텍스트 규칙
def norm(s):
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFC", s).replace("（", "(").replace("）", ")")
    return re.sub(r"\s+", " ", s.replace("\u200b", "").replace("\ufeff", "")).strip()


def squash(t):
    return re.sub(r"[^가-힣A-Za-z0-9]", "", t).lower()


# 한국어 대화에 있을 이유가 없는 문자: 한자·가나·키릴·히브리·아랍(파슈토어 포함)·인도계·태국
FOREIGN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff\u31f0-\u31ff"
                     r"\u0400-\u052f\u0590-\u08ff\ufb1d-\ufdff\ufe70-\ufeff\u0900-\u0eff\u1100-\u11ff\ua960-\ua97f\ud7b0-\ud7ff]")
PAREN = re.compile(r"\(([^()]*)\)")
BRACKET = re.compile(r"\[[^\]\n]{0,40}\]")
CORNER = re.compile(r"[『』「」〈〉《》【】]")
MASK = re.compile(r"#@[^#\n]*#|@[^@\s]{1,12}@|#[가-힣A-Za-z0-9]{1,10}#|\*{2,}"
                  r"|(?<![A-Za-z])[O○◯]{2,}(?![A-Za-z])|[Xx×]{3,}|[○◯□■]{2,}")
SLANG = re.compile(r"[\u3131-\u318e]|웅웅|응응|엉엉|으앙|꺄|꺅|히히|헤헤|호호호|하하하|흑흑|킥킥|푸하"
                   r"|[!?]{3,}|\.{4,}|~{2,}|[\U0001f300-\U0001faff\u2600-\u27bf\u2b50\ufe0f]")
TYPO = re.compile(r"나뉜니다|찾어|됬|되요|뵈요|몇일|웬지|어떻해|[갈올할줄될]께|드릴께|않되|안되요|바램|설레임"
                  r"|금새|오랫만|역활|희안|되\s?\?")
BROKEN_PAREN = re.compile(r"\(\s*[,，、]|[,，、]\s*\)|\(\s*\)")
IDENTITY = re.compile(r"챗봇|채팅봇|AI\s?도우미|인공지능\s?도우미|사용자\s?님|어시스턴트|저는\s?(AI|인공지능)"
                      r"|(AI|인공지능)(로서|으로서|입니다|이에요|예요)")
# 어시스턴트가 사람 행세를 하는 표현 (저도 …, 제가 …먹/가봤/출근, 우리 가족 …)
HUMAN_CLAIMS = [
    ("also", re.compile(r"저도|나도|저\s?역시|저\s?또한|나\s?역시")),
    ("first_person", re.compile(
        r"(제가|저는|저의|저한테|저에게)\s?[^.?!]{0,30}(먹|마시|가봤|가 봤|해봤|해 봤|본 적|살았|다녔|출근|퇴근|어릴|어렸"
        r"|학창|졸업|결혼|가족|부모|엄마|아빠|친구|여행|휴가|주말|좋아하|좋아해|즐겨|싫어하|취미|배고|졸리|피곤|아프"
        r"|감기|꿈|울었|웃었|느꼈|기억나|월급|직장|집에서|산책|운동|요리|키우|반려|강아지|고양이)")),
    ("time_place", re.compile(r"퇴근|출근길|어릴 때|어렸을 때|학창 시절")),
    ("possessive", re.compile(r"(저희|우리)\s?(가족|집|엄마|아빠|부모|애|아이|회사)|(내|제)\s?(친구|가족|남편|아내|엄마|아빠|아들|딸)")),
]
CURIOUS = re.compile(r"궁금(해요|합니다|하네요|해서요|한데요|하군요|한걸요|하죠)")
WH_Q = re.compile(r"\?|무엇|뭐|어떤|어떻게|왜|언제|어디|누구|몇|얼마|알려|설명|특징|이유|원인|방법|차이|의미|뜻|궁금")
KNOW_Q = re.compile(r"알려|설명|무엇|뭐예요|뭔가요|뭐야|뭐죠|특징|크기|높이|무게|규정|역사|유래|언제|어디|종류|누구|몇|얼마"
                    r"|이유|원인|방법|차이|의미|뜻|어떤|무슨|어느|어떻게|구성|알고\s?싶|궁금")

# 오프너·메타: 인사/재방문, 챗봇 자기소개, 첫 사람 페르소나 선언
GREETS = [
    ("hello", re.compile(r"안녕(하세요|하십니까|\s|[,?!~.]|$)")),
    ("glad", re.compile(r"반갑|반가워|처음 뵙|환영합니다")),
    ("revisit", re.compile(r"오랜만|다시 (들어|왔|만나|뵙)|들어왔|접속했|(\d+|이|삼|사|며칠|몇|한|두|세|네)\s?(주일|주|달|개월|년)\s?(만에|만이)")),
    ("offer", re.compile(r"무엇을 도와|어떤 도움")),
]
SELF_INTRO = re.compile(r"(저는|제가|나는)\s?[^.?!]{0,25}(챗봇|AI|인공지능|도우미|봇\b|전문가|상담사|안내원|잘\s?아는|알려\s?드리는)")
DECL_PERSONA = re.compile(r"(^|[.!~]\s)(나는|저는|난|전|나|저|제가|내가)\s")
REQUEST = re.compile(r"주세요|줄래|주실|해줘|주겠|부탁|알려|찾아|보여|설명|궁금|알고\s?싶|뭐|무엇")
# 첫 질문이 잘려 나간 앞 맥락에 기대는 말: 맞장구·접속어로 시작하거나, 앞 대화의 대상을 가리키는 지시어
DEPEND_START = re.compile(
    r"^(그렇군요|그렇구나|그렇네요?|그렇죠|그렇다면|그렇지만|그렇게|그래요|그래서|그래|그럼|그러면|그러니까|그러나|그런데|그나저나|그리고|근데|하지만"
    r"|또|맞습니다|맞아요|맞아|맞네요|그렇습니다|좋습니다|좋아요|물론이죠|그러게|아하|아|오호|오|와|헉|역시|정말요|진짜요|신기하네요|신기하다|흥미롭네요|흥미롭다|알겠습니다|알겠어요|알겠네요|알았어요|알았습니다|이해가 (?:되네요|됩니다|돼요)|이해했어요|이해했습니다|이번은|이번에는|이번엔"
    r"|생각해보니|저도|나도|저두|저 역시|나 역시|저는 그렇게|아직은|또한|처음 ?들어(봐요|봤어요|보네요|봅니다)|나중에[^.?!]{0,20}(빌게|바랄게|볼게|할게)요?|아뇨|아니요|아니에요|아닙니다|그러시군요|그러셨군요|그러세요|그러십니까|그렇습니까|고마워요|고마워|고맙습니다|고맙|감사합니다|감사해요|감사|네|예|응|음|어|저번에는?|지난번|예전에)(?![가-힣])")
DEPEND_REF = re.compile(
    r"(이|그|저)\s?(존재|동물|인물|사람|분|카메라|역|표준|학교|대학교?|게임|작품|분야|기술|사건|영화|책|곡|노래|나라|도시|지역|회사|기업|단체|제품|식물|곤충|새|물고기|섬|산|강|호수"
    r"|건물|절|탑|언어|이론|법칙|개념|현상|방법|시스템|프로그램|사이트|앱|제도|법|규정|병|질병|약|음식|요리|장소|시기|시대|때|점|부분|내용|이야기|주제|문제|것|건|게|거)"
    r"|그것|그게|그건|그걸|이것|이게|이건|이걸|아까|방금|앞서|위에서|말한|말씀하신|언급한|그 사람|그분|그때|거기|저번에|지난번|(전|예전)에 (말|물어|얘기|이야기)|(고마워요?|감사합니다|고맙습니다|감사해요)\s?[.!~]*\s?(그나저나|그럼|그러면|그런데|근데|그리고)|^(정보|설명|답변|도움)\s?(고마워|감사|고맙)|이번에도|^[^.?!]{1,25}(구나|군요|네요|로군|겠죠|겠네요|겠군요|겠어요)[.!~]\s")
# 번역체·로봇 끝인사·이전 세션 언급
HARD_TRANSL = re.compile(r"여정|통찰|세계로|문은 항상|함께하게 되어|추가적인 토론|위해 여기 있|아무래도 좋|당신|급한 약속|이용 부탁|토론과 발견|무한하니|끝이 없는|저의 기쁨|제 기쁨|항상 기쁨")
SOFT_CLOSER = re.compile(
    r"언제(든지|든) ?(또 ?)?(돌아|물어|연락|찾아|말씀|질문|이야기)|돌아(와|오) ?(주세요|세요|시면)|기다리고 있(을게요|겠습니다|어요|을 거예요)|좋은 하루|행복한 하루"
    r"|더 알고 싶은 (내용|게|것|점)|더 (많은 )?(이야기|토론|정보)(를|와|에 대해)? ?(나누|공유|드릴|들려)|궁금(한|하신|하시) ?(점|게|것|사항|부분|내용)(이|은|도)? ?(있|없)|물어보실 (점|것|게)|도움(이)? ?(되셨|되었|됐)(나요|습니까|는지|을까요)|도움이 (되셨으면|되었다면|됐다면)|답변이 (도움|충분|만족)|(충분한|만족스러운|유익한) ?답변|도움이 (되었다니|되셨다니)|(해소|이해)(가|이)? ?(되셨|되었|됐|되시)(나요|습니까|는지|을까요)|이해하셨(나요|습니까)|궁금(하시면|하면) ?(언제든지 )?(질문|물어|말씀|문의)|(또|더) ?질문이 있(으신가요|으세요|나요)|질문이 있으신가요|(추가|다른|더|또) ?질문(이)? ?있(으신가요|으세요|나요|으시면)|(찾아|알아|살펴|검색)\s?볼까요|드려도 (될까요|괜찮을까요|되나요)|(알려|설명|도와|소개|안내|보여) ?(해 ?)?드릴까요|궁금하(지|시지) ?않(으신가요|나요|으세요)|싶으신가요|진심이시군요"
    r"|(더|또) ?필요(한|하신) ?(정보|것|점|사항|내용|부분)|(정보|내용|설명)(를|을)? ?(더 )?드릴까요|(더|또) ?드릴까요|도와드릴 수 있|질문이 있으시면|도움이 필요하시면|아무런 문제 없|천만에요|(언제나|항상) (여기|이곳)|기쁘게 도와|다음에 (또|뵙)")
NEG_OPEN = re.compile(r"^(아닙니다|아니요|아니에요|아뇨|아니)[.,!\s]")  # 의문사 질문에 '아닙니다.' 로 시작하는 엉뚱한 답
ASK = re.compile(r"\?|주세요|줄래|알려|설명|궁금|알고 ?싶|뭐|무엇|어떻|왜|언제|어디|누구|몇|얼마|있을까|있나|가능|부탁|해 ?줘|해 ?주|말해|들려|자세")  # 질문·요청이 있는 발화
WH_ONLY = re.compile(r"무엇|뭐|어떤|어떻게|왜|언제|어디|누구|몇|얼마")
REFERENT = re.compile(r"(동생|오빠|언니|누나|아들|딸|남편|아내|부모님|어머님|아버님|친구|선배|후배|손자|손녀|조카)(분|님|들)")  # 앞 대화에 없는 사람을 끌어오는 호칭
TAIL_OFFER = re.compile(r"(어떤|무엇|뭐|어느).{0,20}(궁금|알고 ?싶)(하신가요|으신가요|하세요|으세요|은가요)|저는 .{0,12}잘 알고 있|(어떤|무엇|뭐).{0,15}(원하|필요하)(시나요|세요|십니까|시는가요)")
CLAIM = re.compile(r"(제가|저는) [^.?!]{0,15}(모르는 ?게 없|자신 ?있|매우 잘 알|잘 알고 (있|계)|아는 ?게 많|자부|관심이 많)")  # 모델 능력 단정 (사실 근거 없는 전문성 주장)
PERSONA_PROBE = re.compile(r"^(그러는 )?(너도|너는|넌|너 )|그러는 너")  # 어시스턴트 자신의 취향·실력을 묻는 오프너
ANSWER_HOOK = re.compile(r"찾아오세요|찾아와 ?주세요|(지요|죠|지 ?않나요|지 ?않으신가요)\s?\?\s*$|(알려|답변|설명|말씀) ?(해 ?)?드(릴게요|리겠습니다|리죠)|(관심|호기심)이 (많|대단)으시(군요|네요)|도움을 드릴 수 있|궁금한 (부분|점)을 알려드릴게요|그 점이 궁금하(셨|시)군요|궁금하(시군요|셨군요)|어떻게 생각하시나요|(정말|참|아주|매우) ?좋은 질문|(좋은|날카로운|훌륭한|중요한|흥미로운) ?질문이(네요|에요|예요|군요)|잘 아시네요|(알려|설명|도와|소개|안내|보여) ?드려요\s?\?|필요하(신가요|세요)\s?\?|(길|기를|기) ?(바랍니다|바라요|바라며|바라겠습니다|바랄게요)|(시|셨|었|았|됐)(으면|다면) ?좋겠|도움이 되어 ?드릴|(설명|알려|말씀)(할게요|줄게요)|(?<=[가-힣])(?P<dp>가|은|는|을|를|의) (?P=dp)(?![가-힣])|(?P<tp>[가-힣A-Za-z0-9]{2,})[은는] [^.?!,]{1,30}(?P=tp)[은는](?![가-힣])|(답|설명|말씀|답변)(을|를) 드리겠습니다|(추천|도와) ?(해 ?)?드릴게요|^(그럼요|물론이죠|네)[.,!]? ?잘 ?알고 (있|계)|[일할될을]꺼 ?(같|에요|예요|야)|(추가적?인|또|다른|더) ?(질문|궁금(한|하신)? ?(점|게|것)).{0,12}(주세요|주셔도|생기면|있으면|있으시면|언제든)|(언제든|언제든지|바로|편하게) ?(알려|물어|말씀|질문)(주세요|주시면|해 ?주세요|해도)|(도움이 필요|궁금(한|하신)? ?(점|게|것)).{0,10}(있으시면|있으면|생기면).{0,8}(말씀|알려|물어)|(알아보|찾아보|읽어보|들어보|가보|보)시면 좋|가보셔도|여행가시면|한번쯤 가보|가 보세요|찾아보세요|들어보세요|읽어보세요|^(아하|아|오)[,.!]? ?(그러시군요|그렇군요|그렇네요)|(?<=[다요죠음함])\.(?=[가-힣])|" + CLAIM.pattern + "|" + TAIL_OFFER.pattern)
FACT_Q = re.compile(r"어디|언제|누구|몇|얼마|왜|이유|원인|무엇|뭐예요|뭔가요|뭐야|뭐죠|특징|크기|높이|무게|종류|역사|유래|차이|의미|뜻")
PRIOR_SESSION = re.compile(
    r"지난번|저번에|저번엔|저번 시간|전에 (물어|말씀|얘기|이야기|질문|알려|배운)|이전에 (질문|물어|말씀|이야기)|지난 (대화|세션|시간|주)|예전에 (말|물어|이야기|얘기)"
    r"|(\d+|이틀|사흘|나흘|며칠|몇)\s?(일|주|달|개월)\s?(전|만에)|어제 (말|이야기|얘기|물어)|아까 (말|이야기|얘기|물어)")
FAREWELL_Q = re.compile(r"감사|고마|고맙|이만|여기까지|이 정도|그만|다음에|나중에|또 (봐|뵙|만나|이야기|대화|물어)|안녕히|잘 가|가봐야|나가볼|나가봐야|마치|끝낼|마무리"
                        r"|도움이 (되었|됐|많이)|유익|유용|재미있었|즐거웠|피곤|일정이|급한|약속|바빠서|자러|졸려|컴퓨터가")

# 영어 혼입: 고유명사·약어(대문자)·단위·영문 병기 괄호는 허용, 소문자 영단어·흔한 영어 부사/형용사·3단어 이상 영문은 탈락
EN_WORD = re.compile(r"[A-Za-z][A-Za-z'’-]*")
EN_PHRASE = re.compile(r"[A-Za-z]{2,}(?:\s+[A-Za-z]{2,}){2,}")
EN_GLOSS = re.compile(r"\([A-Za-z0-9 ,.'’:;/&+\-]+\)")
EN_UNIT = {"kcal", "kwh", "khz", "mhz", "ghz", "kbps", "mbps", "gbps", "ppm", "rpm"}
EN_COMMON = set("""indeed really very actually definitely absolutely certainly totally just well wow yes nope okay nice great good
cool delicious amazing wonderful interesting important however therefore maybe also too but and the with for yummy fun happy
sad love like thanks thank sorry hello hey bye please sure right exactly perfect awesome lovely beautiful favorite enjoy
exciting tasty special popular healthy fresh hot spicy sweet rich deep unique truly quite rather simply basically generally
probably possibly surely always never often sometimes usually because although while overall anyway besides moreover
furthermore nevertheless meanwhile hopefully honestly seriously literally apparently obviously naturally personally""".split())

SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+")
TRAIL = re.compile(r"[\s.!?…~\"'”’)\]]+$")
POLITE = re.compile(r"(요|니다|니까|죠)$")
NOMINAL = re.compile(r"[가-힣](음|함|됨|임)$")
INTERJ = {"네", "예", "아", "음", "오", "와", "글쎄", "물론", "그럼", "자"}

# 한국민족문화대백과 소제목("# 개설", "# 연원 및 변천" …). 데이터에서 빈도로 뽑은 목록이며, 남는 '#' 은 문장을 쓰지 않는다
HEADINGS = sorted("""내용|개설|생애 및 활동사항|생애와 활동사항|연원 및 변천|의의와 평가|의의 및 평가|현황|자연환경|설립목적|설립 목적|서지적 사항|개관|역사적 변천
|기능과 역할|편찬/발간 경위|상훈과 추모|명칭 유래|형성 및 변천|구성 및 형식|주요 활동|특징|인적 사항|변천|가계 및 인적 사항|가계 및 인적|경과|생활민속적 관련사항
|발굴경위 및 결과|발굴 경위 및 결과|형태 및 특징|형태와 특징|생태|설치 목적|행사내용|활동사항|제작 배경|건립경위|건립 경위|변천과 현황|결과|역사|제정 목적|임무와 직능|약사""".replace("\n", "").split("|"),
                  key=len, reverse=True)
HEADING_RX = re.compile(r"#\s?(?:" + "|".join(re.escape(h) for h in HEADINGS) + r")(?=\s|$)")
UNUSABLE_DOC = re.compile(r"/Article/|(?<![A-Za-z])#|[가-힣]#|[<>{}]|//|=>|::|[A-Za-z0-9_]\(\)|https?:|www\.|[※☞▶■●◆▷◇☆★]|formula_\d|[A-Za-z]+_[A-Za-z0-9]|\||colspan|rowspan|[⋅−∑∫√≤≥≠±×÷∂∇]|(\d{4})-\1(?!\d)")


def sentences(t):
    return [s for s in SENT_SPLIT.split(t) if s.strip()]


def honorific(t):
    """모든 문장이 존댓말(요·니다·니까·죠)로 끝나는가. 단독 감탄사(네·예…)는 통과."""
    for s in sentences(t):
        c = TRAIL.sub("", s)
        if c and c not in INTERJ and not POLITE.search(c):
            return False
    return True


def bad_ending(t):
    """개조식(~음·함·됨·임)·말줄임으로 끝남·종결이 잘린 답변."""
    s = t.strip()
    if re.search(r"(\.{2,}|…)\s*$", s):
        return True
    core = TRAIL.sub("", s)
    if not core or (not re.search(r"[.!?…~)\"'”’]$", s) and core[-1] not in "요다죠까네"):
        return True
    return any(NOMINAL.search(TRAIL.sub("", x)) for x in sentences(s))


def paren_broken(inner):
    parts = [p.strip() for p in re.split(r"[,，、;；]", inner)]
    return not inner.strip() or any(p == "" for p in parts)


def wiki_why(t):
    """위키 복붙 잔재의 종류(없으면 None): 깨진·빈 괄호, 한자·아랍·키릴 문자, [항목], 『』 등."""
    if FOREIGN.search(t):
        return "foreign_script"
    if BRACKET.search(t):
        return "bracket"
    if CORNER.search(t):
        return "corner_quote"
    if t.count("(") != t.count(")") or BROKEN_PAREN.search(t) or any(paren_broken(m.group(1)) for m in PAREN.finditer(t)):
        return "broken_paren"
    return None


def slang_why(t):
    if SLANG.search(t):
        return "slang"
    if MASK.search(t):
        return "mask"
    return "typo" if TYPO.search(t) else None


def english_why(t):
    t = EN_GLOSS.sub(" ", t)
    if EN_PHRASE.search(t):
        return "phrase"
    for p in (p for w in EN_WORD.findall(t) for p in re.split(r"['’-]", w)):
        if len(p) < 3 or p.isupper() or p.lower() in EN_UNIT:
            continue
        if p[0].isupper():
            if p.lower() in EN_COMMON:
                return "common_word"
        elif not any(c.isupper() for c in p[1:]):      # iPhone 같은 상표는 통과, 하이픈으로 이은 조각을 포함해 소문자 영단어는 탈락
            return "lowercase_word"
    return None


def human_why(a):
    for name, rx in HUMAN_CLAIMS:
        if rx.search(a):
            return name
    return None


def is_question(s):
    s = s.strip()
    return s.endswith("?") or bool(re.search(r"(나요|까요|니까|인가요|가요)$", TRAIL.sub("", s)))


def reversal_why(q, a):
    """사용자 질문에 답하지 않고 되묻기만 하거나, 스스로 궁금해하는 답변."""
    if CURIOUS.search(a):
        return "curious"
    ss = sentences(a)
    return "question_only" if ss and WH_Q.search(q) and all(is_question(s) for s in ss) else None


def transl_why(t):
    for name, rx in (("translationese", HARD_TRANSL), ("robot_closer", SOFT_CLOSER), ("prior_session", PRIOR_SESSION)):
        if rx.search(t):
            return name
    return None


def is_farewell(t):
    """검색 없는 마무리 턴: 답변에 로봇 끝인사가 붙었거나, 질문이 알리지 않은 감사·작별 발화인 턴."""
    return not t["tool"] and bool(SOFT_CLOSER.search(t["a"]) or TAIL_OFFER.search(t["a"]) or ANSWER_HOOK.search(t["a"]) or ("?" not in t["q"] and FAREWELL_Q.search(t["q"])))


def referent_why(a, ctx):
    """답변이 앞 대화에 없는 사람(동생분·친구분…)을 끌어오면 참: 잘린 앞 턴이나 지어낸 사연에서 온 말이다."""
    return any(m.group(1) not in ctx for m in REFERENT.finditer(a))


def latin_why(a, ctx):
    """답변의 영문 약어(STOL·EBF…)가 검색 지문·앞 대화에 없으면 참: 지문 밖에서 끌어온 말이다."""
    return any(w not in ctx for w in re.findall(r"[A-Z]{2,}[A-Za-z0-9]*", a))


def direct_answer(t):
    """검색 없이 사실을 직답한 턴: 지식 질문(KNOW_Q)에 DIRECT_MIN 자 이상, 또는 '?' 로 끝나는 사실 질문(FACT_Q)에 12자 이상 단정."""
    q, a = t["q"], t["a"]
    return (bool(KNOW_Q.search(q)) and len(a) >= DIRECT_MIN) or (bool(FACT_Q.search(q)) and "?" in q and len(a) >= 12 and "?" not in a)


def depends(q):
    return bool(DEPEND_START.search(q) or DEPEND_REF.search(q))


def no_question_lead(t):
    """검색 없는 일반 턴이 질문·요청 없이 진술만 하는가: 보이지 않는 앞 질문에 대한 대답일 가능성이 커서 세션의 첫 턴으로는 맥락이 모자란다."""
    return not t["tool"] and not ASK.search(t["q"])


REACTION_TAIL = re.compile(
    r"((정말|너무|참|아주|매우|진짜)\s?[^.!?]{0,14}(대단|멋지|놀라|흥미|신기|훌륭|좋|재미|인상)[가-힣]{0,6}(네요|군요|죠|겠어요)"
    r"|(멋지|대단하|놀랍|흥미롭|신기하|훌륭하|재미있|인상적이)(네요|군요|죠|겠어요))[.!~ ]*$")


def strip_reaction(a):
    """답변 끝의 짧은 감탄·맞장구 문장(정말 멋지네요!)을 떼어 낸다. 그 앞에 내용 문장이 남을 때만."""
    ss = re.split(r"(?<=[.?!])\s+", a.strip())
    n = len(ss)
    while len(ss) > 1 and len(ss[-1]) <= 40 and REACTION_TAIL.search(ss[-1]):
        ss.pop()
    return a if len(ss) == n else " ".join(ss)


def shingles(t, n=4):
    t = re.sub(r"\s+", "", t)
    return {t[i:i + n] for i in range(len(t) - n + 1)}


def repetitive(turns):
    """턴 간 답변이 심하게 겹치거나, 한 답변 안에서 같은 문장이 되풀이되거나, 같은 질문이 반복됨."""
    sh = [shingles(t["a"]) for t in turns]
    for i in range(len(turns)):
        for j in range(i + 1, len(turns)):
            u = sh[i] | sh[j]
            if u and len(sh[i] & sh[j]) / len(u) > 0.5:
                return True
        ss = [re.sub(r"\s+", "", x) for x in sentences(turns[i]["a"]) if len(x) >= 8]
        if len(ss) != len(set(ss)):
            return True
    qs = [t["q"] for t in turns]
    return len(qs) != len(set(qs))


# ── 근거성: 2~3자 접두 키로 어절을 맞춘다 (조사·어미가 달라도 같은 키)
JOSA = sorted("에서는 에게는 으로는 에서 에게 으로 까지 부터 처럼 보다 라고 이라고 에는 에도 와의 과의 이나 이며 이고 "
              "은 는 이 가 을 를 의 에 도 로 와 과 만 나 며 고".split(), key=len, reverse=True)
STRONG_UNIT = "%|퍼센트|억|조|만|천|km|㎞|kg|㎏|㎡|톤|달러|원|m|cm|㎝|mm|㎜|g|mg|ml|L|℃|°|광년"
WEAK_UNIT = "명|년|위|배|개국|종목|세기|화소|비트"
FACT_STRONG = re.compile(rf"(\d[\d,]*(?:\.\d+)?)\s?(?:{STRONG_UNIT})(?![A-Za-z])")
FACT_WEAK = re.compile(rf"(\d[\d,]*(?:\.\d+)?)\s?(?:{WEAK_UNIT})")


def stem(w):
    for j in JOSA:
        if w.endswith(j) and len(w) - len(j) >= 2:
            return w[:-len(j)]
    return w


def keyset(t):
    ks = set()
    for w in re.findall(r"[가-힣]{2,}", t):
        s = stem(w)
        ks.add(s[:3] if len(s) >= 4 else s[:2])
    return ks


def num_tokens(t):
    return {m.replace(",", "") for m in re.findall(r"\d[\d,]*(?:\.\d+)?", t)} - {""}


def fact_numbers(t):
    """사실성 숫자: 소수, 네 자리 이상(연도 등), %·억·km·m·g·광년 같은 단위가 붙은 수, 두 자리 이상에 명·년·위·세기 등이 붙은 수."""
    ns = {n for n in num_tokens(t) if "." in n or len(n) >= 4}
    ns |= {m.replace(",", "") for m in FACT_STRONG.findall(t)}
    ns |= {m.replace(",", "") for m in FACT_WEAK.findall(t) if len(m.replace(",", "").replace(".", "")) >= 2}
    return ns


def claimed_numbers(t):
    """답변이 단정하는 숫자: 사실성 숫자(fact_numbers)와 두 자리 이상의 모든 숫자(날짜·개수 포함). 한 자리 일상 표현은 제외."""
    return fact_numbers(t) | {n for n in num_tokens(t) if len(n.replace(".", "")) >= 2}


def ground_why(q, a, tool, hist, stop):
    """답변이 True 문장과 핵심어 2개 이상(질문에 이미 있던 말 제외)·20% 이상 겹치고,
    답변 핵심어의 60% 이상이 지문·질문·앞 맥락에서 온 것이며, 사실 숫자가 모두 근거에 있어야 한다."""
    A = keyset(a) - stop
    Q = keyset(q)
    T = keyset(" ".join(tool["true"])) - stop
    over = (A & T) - Q
    if len(over) < 2 or len(over) / max(1, len(A - Q)) < 0.2:
        return "low_overlap"
    if len(A - (keyset(tool["result"]) | Q | keyset(hist))) / len(A) > 0.6:
        return "unsupported_words"
    return None if claimed_numbers(a) <= num_tokens(tool["result"] + " " + q + " " + hist) else "unsupported_number"


def grounded(q, a, tool, hist, stop):
    return ground_why(q, a, tool, hist, stop) is None


def encyclo_why(q, a, ctx_text, stop, rare, post):
    """검색 없는 일반 턴: 맥락(질문·앞 result·앞 답변)에 없는 사실 숫자·희귀 핵심어 1개, 또는(첫 검색 뒤의 턴에 한해) 질문에 대한 새 핵심어 3개 이상이면 단정."""
    if claimed_numbers(a) - num_tokens(ctx_text):
        return "fact_number"
    ck = keyset(ctx_text)
    new = {k for k in keyset(a) if k not in ck and k not in stop}
    if sum(1 for k in new if k in rare) >= 1:
        return "rare_words"
    return "new_facts" if post and WH_Q.search(q) and len(new) >= 3 else None


def bigrams(t):
    t = re.sub(r"[^가-힣A-Za-z0-9]", "", t)
    return {t[i:i + 2] for i in range(len(t) - 1)}


def persona_hit(text, feats):
    """발화가 이 화자에게 주어진 페르소나 문장(personaFeatures)을 거의 그대로 되풀이하는가."""
    tb = bigrams(text)
    for f in feats:
        fb = bigrams(f)
        if len(fb) >= 6 and len(fb & tb) / len(fb) >= 0.7:
            return True
    return False


def supported(arg, text):
    """검색어의 핵심 어절 중 절반 이상이 질문·앞 맥락 텍스트에 직접 나오는가(2자 이상 어절 우선, 숫자만으로 된 어절은 근거로 치지 않음, 문서 제목의 동음 구분 괄호는 뺀)."""
    toks = re.findall(r"[가-힣A-Za-z0-9]+", re.sub(r"\([^)]*\)", " ", arg))
    toks = [w for w in toks if len(w) >= 2 and not w.isdigit()] or toks
    sq = squash(text)
    return bool(toks) and sum(1 for w in toks if squash(w[:3]) in sq) * 2 >= len(toks)


def title_ok(t):
    return 0 < len(t) <= 40 and not (FOREIGN.search(t) or MASK.search(t) or CORNER.search(t) or UNUSABLE_DOC.search(t))


def josa_frag(q, t):
    """검색어가 문서 제목과 다르면서, 조사가 붙은 문장 파편이거나 제목에 조사만 붙인 말이면 참."""
    if q == t:
        return False
    if re.search(r"[가-힣](은|는|이|가|을|를)(\s|$)", q) and " " in q:
        return True
    return squash(q) not in squash(t) and (any(stem(w) != w and squash(stem(w)) in squash(t) for w in q.split())
                                           or any(q.endswith(j) and squash(q[:-len(j)]) == squash(t) for j in JOSA))


def fix_call(tool, text):
    """검색어를 정리한다: 문서 제목의 앞부분만 잘렸거나(끝글자 잘림 포함), 조사가 붙은 문장 파편이거나, 5어절 이상이거나, 제목·질문 어디에도 없는 군더더기가 붙었으면
    깨끗하고 질문·앞 맥락에 맞는 문서 제목으로 바꾼다. 그렇게 못 하면 None."""
    q, t = tool["query"] or tool["title"], tool["title"]
    frag = josa_frag(q, t)
    stray = squash(q) not in squash(t) and squash(q) not in squash(text)
    if not ((q != t and len(q) < len(t) and t.startswith(q)) or len(q.split()) >= 5 or frag or stray):
        return q
    return t if title_ok(t) and supported(t, text) else None


BACKREF = re.compile(r"(?<![가-힣])(아까|방금|앞서|이전에|전에|지난번에?|저번에?)\s?([^.?!]{0,20}?)(알려|말씀|이야기|얘기|물어|설명|했던|하신|준)")


def backref_why(q, hist):
    """질문이 대화 앞쪽을 가리키는데('아까 X에 대해 알려준…') 그 X 가 이 창의 앞 턴에 없으면 창 밖 회상."""
    m = BACKREF.search(q)
    return bool(m and not (keyset(m.group(2)) & keyset(hist)))


def scan(items, fn):
    """fn 이 처음으로 내놓는 사유(참인 값). 없으면 None."""
    for x in items:
        w = fn(x)
        if w:
            return w
    return None


# ───────────────────────────────────────────────────────── 2. 평가셋 누수 목록
def load_eval():
    """평가셋의 질문·문서 제목·수능 지문 문장(모두 squash)."""
    qs, titles, csat = set(), set(), set()
    for rel in EVAL_Q_FILES:
        for line in open(ROOT / rel, encoding="utf-8"):
            o = json.loads(line)
            if "q" in o:
                qs.add(squash(o["q"]))
    for rel in EVAL_DOC_FILES:
        for line in open(ROOT / rel, encoding="utf-8"):
            o = json.loads(line)
            titles.update(squash(t) for t in ([o["title"]] if "title" in o else o.get("gold", [])))
    for line in open(ROOT / EVAL_CSAT, encoding="utf-8"):
        for s in re.split(r"(?<=[.?!])\s", re.sub(r"\s+", " ", json.loads(line)["text"])):
            if len(squash(s)) >= 25:
                csat.add(squash(s))
    return {"q": qs - {""}, "title": titles - {""}, "csat": csat}


def leak_why(turns, ev):
    for t in turns:
        sq = squash(t["q"])
        if sq in ev["q"] or any(len(e) >= 12 and (e in sq or (len(sq) >= 12 and sq in e)) for e in ev["q"]):
            return "question"
        if t["tool"]:
            if squash(t["tool"]["title"]) in ev["title"]:
                return "title"
            if any(squash(s) in ev["csat"] for s in sentences(t["tool"]["result"]) if len(squash(s)) >= 25):
                return "csat"
    return None


# ───────────────────────────────────────────────────────── 3. 검색 지문 창 (워커)
def unesc(s):
    """HTML 엔티티를 풀어 쓴다. 원문에 &amp;amp; 처럼 두 번 이스케이프된 것이 있어 두 번 푼다."""
    return html.unescape(html.unescape(s))


def clean_doc_sentence(s):
    """문서 문장 정리: 백과사전 라벨(정의 :·요약 :)·소제목(# 개설)·위키 교차 참조·한자·아랍·키릴 병기·깨진 괄호·각주·꺾쇠를 걷어낸다.
    내부 URL(/Article/)·코드 조각·남은 '#'·URL·한글 없는 영어 문장(Positions held 같은 소제목 잔재)이 있거나 그래도 잡음이 남으면 None."""
    s = unesc(norm(s))
    s = re.sub(r"(?:정의|요약)\s?:\s?", "", s)
    s = HEADING_RX.sub("", s)
    s = re.sub(r"\(\s*→[^()]*\)", "", s)
    s = re.sub(r"\s*\(([^()]*)\)", lambda m: "" if FOREIGN.search(m.group(1)) or paren_broken(m.group(1)) else m.group(0), s)
    s = CORNER.sub("", BRACKET.sub("", s))
    s = norm(s)
    if (len(s) < 5 or UNUSABLE_DOC.search(s) or FOREIGN.search(s) or MASK.search(s) or SLANG.search(s) or IDENTITY.search(s)
            or BROKEN_PAREN.search(s) or (not re.search(r"[가-힣]", s) and re.search(r"[A-Za-z]{3,}", s)) or re.search(r"[\[\]]", s) or s.count("(") != s.count(")") or s.count("＜") != s.count("＞")):
        return None
    return s


def build_window(ctx, sel):
    """selectedContents 에 True 가 있으면 검색 턴. 《제목》 + True 문장 전부 + 앞뒤 문맥(250~900자).
    잡음 때문에 못 쓰는 이웃 문장은 건너뛰고 다음 문장을 붙인다.
    -> None(검색 아님) | {"err": 사유} | {"query","title","result","true"}"""
    if not isinstance(sel, list):
        return None
    hit = [i for i, m in enumerate(sel) if isinstance(m, list) and any(v is True for v in m)]
    if not hit:
        return None
    docs = ctx.get("contents") or []
    if len(hit) > 1:
        return {"err": "multi_doc"}
    i = hit[0]
    if i >= len(docs) or not isinstance(docs[i].get("content"), list) or len(docs[i]["content"]) != len(sel[i]):
        return {"err": "mask_mismatch"}
    sents, mask = docs[i]["content"], sel[i]
    title, query = norm(unesc(str(docs[i].get("documentTitle") or ""))), norm(unesc(str(ctx.get("query") or "")))
    if not (query or title):
        return {"err": "no_query"}
    if not title:
        return {"err": "no_title"}
    if len(query + title) > 140 or FOREIGN.search(query + title) or MASK.search(query + title) or CORNER.search(query + title) or UNUSABLE_DOC.search(query + title):
        return {"err": "noisy_query"}
    cache = {}

    def get(j):
        if j not in cache:
            cache[j] = clean_doc_sentence(sents[j])
        return cache[j]

    trues = [j for j, v in enumerate(mask) if v is True]
    if any(get(j) is None for j in trues):
        return {"err": "noisy_true"}
    lo, hi = trues[0], trues[-1]
    body = [s for j in range(lo, hi + 1) if (s := get(j)) is not None]
    head = f"《{title}》 "
    cur = len(head) + len(" ".join(body))
    if cur > RES_MAX:
        return {"err": "span_long"}
    left, right = lo - 1, hi + 1
    stop_l = stop_r = False
    side = 0                                   # 오른쪽(뒷문장)부터 번갈아 붙인다
    while cur < RES_TARGET and not (stop_l and stop_r):
        if side == 0 and not stop_r:
            while right < len(sents) and get(right) is None:
                right += 1
            if right >= len(sents) or cur + 1 + len(get(right)) > RES_MAX:
                stop_r = True
            else:
                body.append(get(right))
                cur += 1 + len(body[-1])
                right += 1
        elif side == 1 and not stop_l:
            while left >= 0 and get(left) is None:
                left -= 1
            if left < 0 or cur + 1 + len(get(left)) > RES_MAX:
                stop_l = True
            else:
                body.insert(0, get(left))
                cur += 1 + len(body[0])
                left -= 1
        side ^= 1
    if cur < RES_MIN:
        return {"err": "doc_short" if sum(len(s) for s in sents if isinstance(s, str)) < RES_MIN else "cleaned_short"}
    result = head + " ".join(body)
    true_txt = [get(j) for j in trues]
    assert RES_MIN <= len(result) <= RES_MAX and all(t in result for t in true_txt)
    return {"query": query, "title": title, "result": result, "true": true_txt}


def parse_session(s, p1, p2):
    d = s.get("dialog") or []
    pid = str(d[0].get("participantID", "")) if d else ""
    rec = {"sid": str(s.get("sessionID")), "p1": p1, "p2": p2, "err": None, "turns": [],
           "synth": any(str(e.get("participantID", "")).startswith("G") for e in d),
           "pid": re.match(r"[A-Za-z]*", pid).group()}
    if len(d) % 2:                                       # 끝의 짝 없는 발화는 잘라낸다
        d = d[:-1]
    for i in range(0, len(d), 2):
        u, w = d[i], d[i + 1]
        if u.get("speaker") != "speaker1" or w.get("speaker") != "speaker2":
            rec["err"] = "alt"
            break
        rec["turns"].append({"q": norm(u.get("utterance")), "a": norm(w.get("utterance")),
                             "tool": build_window(w.get("context") or {}, w.get("selectedContents"))})
    if not rec["turns"]:
        rec["err"] = "alt"
    return rec


def parse_chunk(task):
    zpath, names = task
    out = []
    with zipfile.ZipFile(zpath) as z:
        for n in names:
            o = json.loads(z.read(n).decode("utf-8-sig"))
            pi = o.get("personaInfo") or {}
            p1 = [norm(x) for x in (pi.get("apprenticeInfo") or {}).get("personaFeatures") or []]
            p2 = [norm(x) for x in (pi.get("wizardInfo") or {}).get("personaFeatures") or []]
            out += [parse_session(s, p1, p2) for s in o.get("sessionInfo") or []]
    return out


def json_names(zp, limit):
    """zip 안 JSON 이름(정렬). limit 이 있으면 앞쪽만이 아니라 zip 전체에서 고르게 limit 개."""
    with zipfile.ZipFile(zp) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".json"))
    return names[::max(1, len(names) // limit)][:limit] if limit else names


def collect(pool, zips, limit):
    tasks = []
    for zp in zips:
        names = json_names(zp, limit)
        tasks += [(str(zp), names[i:i + CHUNK]) for i in range(0, len(names), CHUNK)]
    for chunk in pool.imap(parse_chunk, tasks):          # imap 은 순서를 지킨다 → 결정적
        yield from chunk


# ───────────────────────────────────────────────────────── 4. 세션 판정
RAG_STAGES = [
    ("dup_sid", "sessionID 중복"),
    ("alt", "화자 교대 위반(연속·누락)"),
    ("short_after_trim", "오프너 트리밍 후 2턴 미만 · 첫 질문이 앞 맥락에 의존"),
    ("body_meta", "본론 중 인사·챗봇 소개·페르소나 혼입"),
    ("no_tool", "도구(검색) 턴 없음"),
    ("farewell", "끝인사·합성 말미 맞장구 턴을 자른 뒤 2턴 미만"),
    ("window", "검색 지문 구성 실패(다중 문서·길이·잡음·내부 URL)"),
    ("translationese", "번역체·로봇 끝인사·낚시형 끝맺음·템플릿 군더더기·이전 세션 언급"),
    ("call_fix", "검색어 정리 불가·텔레파시 검색"),
    ("eval_leak", "평가셋 누수(질문·문서 제목·수능 지문)"),
    ("dup_call", "같은 문서를 다시 검색하는데 앞 result 에 True 문장이 없음"),
    ("t1_cut", "맥락 절단(잘린 앞 턴 참조·새 고유명사·창 밖 회상)"),
    ("direct_answer", "검색 전 지식 질문에 도구 없이 직답"),
    ("grounding", "문서 근거성 미달"),
    ("encyclo", "일반 턴 백과사전식 단정(사실 숫자·희귀어·새 사실)"),
    ("reversal", "사용자 질문에 되묻기(역할 반전)"),
    ("identity", "어시스턴트 정체성 오염(챗봇·사용자님 등)"),
    ("human_claim", "인간 경험·신체 행세"),
    ("english", "영어 혼입"),
    ("wiki_noise", "위키 복붙 깨짐·개조식·잘린 어미"),
    ("honorific", "speaker2 존댓말 위반"),
    ("slang_mask_typo", "슬랭·마스킹·오타"),
    ("short_dup", "단답·턴 간 반복"),
    ("tokens", "토큰 3,072 초과"),
    ("dup_content", "교차 세션 첫 턴 중복"),
]


def meta_why(t, rec):
    """오프너·본론 메타: 인사·재방문, 챗봇 자기소개, 화자에게 주어진 페르소나 문장의 되풀이."""
    q, a = t["q"], t["a"]
    for who, text in (("q", q), ("a", a)):
        name = scan(GREETS, lambda g: g[0] if g[1].search(text) else None)
        if name:
            return f"greeting_{who}:{name}"
    if SELF_INTRO.search(a):
        return "self_intro"
    if persona_hit(q, rec["p1"]):
        return "persona_q"
    return "persona_a" if persona_hit(a, rec["p2"]) else None


def opener(t, rec):
    q = t["q"]
    return bool(meta_why(t, rec) or IDENTITY.search(q + " " + t["a"]) or (DECL_PERSONA.search(q) and "?" not in q and not REQUEST.search(q))
                or (not t.get("tool") and (PERSONA_PROBE.search(q) or CLAIM.search(t["a"]) or TAIL_OFFER.search(t["a"]))))


def turn_json(t):
    if t["tool"]:
        return {"q": t["q"], "call": t["call"], "result": t["tool"]["result"], "a": t["a"]}
    return {"q": t["q"], "a": t["a"]}


def count_tokens(turns, tok):
    """train_sft.build() 의 시퀀스와 같은 길이: [user] q [assistant] (도구: [tool] 이름 ␣인자 [end] [result] 결과 [end]) 답 [eot]."""
    n = 0
    for t in turns:
        n += 2 + len(tok.encode(t["q"]))
        if "call" in t:
            name, _, arg = t["call"].partition(" ")
            n += 3 + len(tok.encode(name)) + (len(tok.encode(" " + arg)) if arg else 0) + len(tok.encode(t["result"])) + 1
        n += len(tok.encode(t["a"])) + 1
    return n


def judge_rag(rec, cx, tok):
    """-> (탈락 단계 | None, info). info["sub"] 에 단계 안의 세부 사유."""
    info = {"trim": 0, "sub": None}

    def fail(stage, sub=None):
        info["sub"] = sub
        return stage, info

    if rec["err"]:
        return fail("alt")
    turns = rec["turns"]
    start = 0
    for i in range(min(3, len(turns))):                  # 앞 3턴에서 마지막 오프너 턴까지 자른다
        if opener(turns[i], rec):
            start = i + 1
    while start < len(turns) and depends(turns[start]["q"]) and len(turns) - start > MIN_TURNS:
        start += 1
    j = next((i for i in range(start, len(turns)) if turns[i]["tool"]), None)
    if j is not None and j - start >= 2 and len(turns) - j >= MIN_TURNS and not depends(turns[j]["q"]):
        tl = turns[j]["tool"]                            # 검색 전 잡담이 2턴 이상 쌓였는데 검색 대상과 겹치는 말이 없으면(주제 점프) 검색 턴부터 시작한다
        if tl.get("title") and not (keyset(tl["title"] + " " + (tl.get("query") or "")) & keyset(" ".join(x["q"] + " " + x["a"] for x in turns[start:j]))):
            start = j                                    # 잘라서 세션이 성립할 때만 자른다(아니면 그대로 둔다)
    while start < len(turns) and (depends(turns[start]["q"]) or no_question_lead(turns[start])) and len(turns) - start > MIN_TURNS:
        start += 1                                       # 주제 점프를 못 했다면: 질문 없는 진술 턴·그 뒤 맥락 의존 턴도 자른다(점프 판정 뒤에 둬야 잡담 턴 수가 줄지 않는다)
    info["trim"] = start
    if len(turns) - start < MIN_TURNS or depends(turns[start]["q"]) or no_question_lead(turns[start]):
        return fail("short_after_trim")
    kept = [dict(t) for t in turns[start:start + MAX_TURNS]]
    for t in kept:
        t["a"] = strip_reaction(t["a"])
    info["cut_tail"] = len(turns) - start > MAX_TURNS
    w = scan(kept, lambda t: meta_why(t, rec))
    if w:
        return fail("body_meta", w)
    if not any(t["tool"] for t in kept):
        return fail("no_tool")
    f = next((i for i, t in enumerate(kept) if is_farewell(t)), None)
    if f is not None:                                    # 마무리 턴이 나오면 거기서 자른다: 뒤에 이어진 말은 다른 대화다
        kept = kept[:f]
    if len(kept) < MIN_TURNS or not any(t["tool"] for t in kept):
        return fail("farewell")

    def trim_chat_tail():
        """합성 세션: 말미의 질문·요청 없는 맞장구 턴은 의견·근거 없는 말이 섞이므로 잘라 낸다. 남은 턴이 모자라면 참."""
        if rec.get("synth"):
            while len(kept) > 1 and not kept[-1]["tool"] and not ASK.search(kept[-1]["q"]):
                kept.pop()
        return len(kept) < MIN_TURNS

    if trim_chat_tail():
        return fail("farewell", "tail_chat")
    w = scan([t for t in kept if t["tool"]], lambda t: t["tool"].get("err"))
    if w:
        return fail("window", w)
    w = scan([x for t in kept for x in (t["q"], t["a"])], transl_why)
    if w:
        return fail("translationese", w)
    if any(ANSWER_HOOK.search(t["a"]) for t in kept):
        return fail("translationese", "answer_hook")
    if any(NEG_OPEN.search(t["a"]) and WH_ONLY.search(t["q"]) for t in kept):
        return fail("translationese", "neg_open")
    if any("?" in t["a"] for t in kept):                 # 역질문: 답변에 되묻는 말이 있으면 역할이 뒤집힌다
        return fail("reversal", "answer_question")
    hist = ""
    for t in kept:                                       # 검색어: 질문·앞 맥락에 근거하고 깨끗해야 한다
        if t["tool"]:
            text = t["q"] + " " + hist
            arg = fix_call(t["tool"], text)
            if arg is None:
                return fail("call_fix", "broken_query")
            if not (supported(arg, text) and supported(t["tool"]["title"], text)):
                return fail("call_fix", "telepathy")
            t["call"] = "search " + arg
        hist += " " + t["q"] + (" " + t["tool"]["result"] if t["tool"] else "") + " " + t["a"]
    w = leak_why(kept, cx["ev"])
    if w:
        return fail("eval_leak", w)
    calls = {}                                           # call → 문서 키: 한 call 은 한 문서만 돌려준다
    seen = {}                                            # 같은 문서(제목)를 다시 검색: 앞 result 에 True 문장이 다 있으면 일반 후속 턴으로
    for t in kept:
        if t["tool"]:
            key = squash(t["tool"]["title"])
            if calls.setdefault(t["call"], key) != key:
                return fail("dup_call", "same_call_other_doc")
            prev = seen.setdefault(key, [])
            if prev:
                if not all(s in " ".join(prev) for s in t["tool"]["true"]):
                    return fail("dup_call")
                t["tool"] = None
            else:
                prev.append(t["tool"]["result"])
    if trim_chat_tail():                                 # 같은 문서 재검색이 일반 후속 턴으로 바뀐 말미 맞장구도 자른다
        return fail("farewell", "tail_chat")
    first = next(i for i, t in enumerate(kept) if t["tool"])
    if start > 0 and not kept[0]["tool"]:                # 앞 턴이 잘린 세션의 첫 일반 턴: 잘린 말·새 고유명사를 끌어오면 안 된다
        cut = keyset(" ".join(x for t in turns[:start] for x in (t["q"], t["a"]))) - cx["stop"] - keyset(kept[0]["q"])
        a1 = keyset(kept[0]["a"]) - keyset(kept[0]["q"]) - cx["stop"]
        if a1 & cut:
            return fail("t1_cut", "cut_reference")
        if a1 & cx["rare2"]:
            return fail("t1_cut", "new_proper_noun")
    if start > 0 and kept[0]["tool"]:                    # 잘린 앞 턴에서 온 말은 검색 턴의 답변에도 끌어오면 안 된다
        own = keyset(kept[0]["q"] + " " + kept[0]["tool"]["result"])
        cut = keyset(" ".join(x for t in turns[:start] for x in (t["q"], t["a"]))) - cx["stop"] - own
        if (keyset(kept[0]["a"]) - own - cx["stop"]) & cut:
            return fail("t1_cut", "cut_reference")
    if any(direct_answer(t) for t in kept[:first]):
        return fail("direct_answer")
    pairs, hist = [], ""
    info["pairs"] = pairs
    for i, t in enumerate(kept):
        if backref_why(t["q"], hist):
            return fail("t1_cut", "backref")
        if referent_why(t["a"], t["q"] + " " + hist + " " + (t["tool"]["result"] if t["tool"] else "")):
            return fail("t1_cut", "referent")
        if latin_why(t["a"], t["q"] + " " + hist + " " + (t["tool"]["result"] if t["tool"] else "")):
            return fail("grounding", "latin")
        if t["tool"]:
            pairs.append((t["q"], t["a"], t["tool"], hist))
            w = ground_why(t["q"], t["a"], t["tool"], hist, cx["stop"])
            if w:
                return fail("grounding", w)
        else:
            w = encyclo_why(t["q"], t["a"], t["q"] + " " + hist, cx["stop"], cx["rare"], i > first)
            if w:
                return fail("encyclo", w)
        hist += " " + t["q"] + (" " + t["tool"]["result"] if t["tool"] else "") + " " + t["a"]
    texts = [x for t in kept for x in (t["q"], t["a"])]
    w = scan(kept, lambda t: reversal_why(t["q"], t["a"]))
    if w:
        return fail("reversal", w)
    w = scan(texts, lambda x: (m := IDENTITY.search(x)) and re.sub(r"\s", "", m.group(0)))
    if w:
        return fail("identity", w)
    w = scan(kept, lambda t: human_why(t["a"]))
    if w:
        return fail("human_claim", w)
    w = scan(texts, english_why)
    if w:
        return fail("english", w)
    w = scan(texts, wiki_why) or ("bad_ending" if any(bad_ending(t["a"]) for t in kept) else None)
    if w:
        return fail("wiki_noise", w)
    if any(not honorific(t["a"]) for t in kept):
        return fail("honorific")
    w = scan(texts, slang_why)
    if w:
        return fail("slang_mask_typo", w)
    if any(len(t["a"]) < A_MIN for t in kept):
        return fail("short_dup", "short_answer")
    if any(len(t["q"]) < Q_MIN for t in kept):
        return fail("short_dup", "short_question")
    if repetitive(kept):
        return fail("short_dup", "repeat")
    out = [turn_json(t) for t in kept]
    info["turns"] = out
    info["tokens"] = count_tokens(out, tok)
    if info["tokens"] > MAX_TOKENS:
        return fail("tokens")
    return None, info


def run_rag(pool, key, args, tok, ev):
    dirname, source = RAG_SETS[key]
    zips = sorted((AIHUB / dirname / RAG_ZIP_DIR).glob("TL_*.zip"))
    assert zips and all(z.name.startswith("TL_") for z in zips), f"{key}: TL zip 을 찾지 못함"
    st = {"key": key, "source": source, "zips": [z.name for z in zips], "drops": collections.Counter(),
          "raw": 0, "origin_raw": collections.Counter(), "pid_prefix": collections.Counter(),
          "detail": collections.defaultdict(collections.Counter), "trim_hist": collections.Counter(),
          "cut_tail": 0, "pairs": []}
    seen, recs = set(), []
    for r in collect(pool, zips, args.limit_files):
        st["raw"] += 1
        if r["sid"] in seen:
            st["drops"]["dup_sid"] += 1
            continue
        seen.add(r["sid"])
        recs.append(r)
        st["origin_raw"]["synth" if r["synth"] else "human"] += 1
        st["pid_prefix"][r["pid"]] += 1
    df, n_ans = collections.Counter(), 0
    for r in recs:                                       # 답변 어휘의 문서 빈도: 흔한 말(stop)·희귀어(rare)
        if not r["err"]:
            for t in r["turns"]:
                df.update(keyset(t["a"]))
                n_ans += 1
    cx = {"stop": {k for k, c in df.items() if c >= 0.02 * n_ans}, "rare": {k for k, c in df.items() if c <= 2},
          "rare2": {k for k, c in df.items() if c <= 20}, "ev": ev}
    passed, seen_first = [], set()
    for r in recs:
        stage, info = judge_rag(r, cx, tok)
        if not r["err"] and stage != "short_after_trim":
            st["trim_hist"][info["trim"]] += 1
            st["cut_tail"] += bool(info.get("cut_tail"))
        if len(st["pairs"]) < PAIRS_CAP:
            st["pairs"] += info.get("pairs", [])
        if stage is None:
            first = (info["turns"][0]["q"], info["turns"][0]["a"])
            if first in seen_first:
                stage = "dup_content"
            seen_first.add(first)
        if stage:
            st["drops"][stage] += 1
            if info["sub"]:
                st["detail"][stage][info["sub"]] += 1
            continue
        passed.append({"source": source, "src_key": r["sid"], "origin": "synth" if r["synth"] else "human",
                       "turns": info["turns"], "_tokens": info["tokens"]})
    st["passed"] = passed
    st["stop"] = cx["stop"]
    return st


def grounding_control(st, rng):
    """검사기가 변별력이 있는지: 진짜 짝은 통과하고, 답변을 다른 턴의 지문과 짝지으면 막히는가."""
    pairs = st["pairs"]
    if len(pairs) < 2:
        return 0, 0, 0
    perm = list(range(len(pairs)))
    rng.shuffle(perm)
    ok = sum(grounded(q, a, tl, h, st["stop"]) for q, a, tl, h in pairs)
    shuf = sum(grounded(pairs[i][0], pairs[i][1], pairs[perm[i]][2], pairs[i][3], st["stop"])
               for i in range(len(pairs)) if perm[i] != i)
    return len(pairs), ok, shuf


# ───────────────────────────────────────────────────────── 5. 결함 6종 정량 스캔 (최종 산출물 기준)
DEFECTS = [
    ("① 맥락 절단: 첫 질문이 앞 맥락에 의존", "17.2%"),
    ("① 텔레파시 검색: 검색어가 질문·앞 맥락에 없음", "8.6% (T1 검색 398건)"),
    ("② 검색 전 지식 질문 직답(지식 질문 40자 이상 · '?' 사실 질문 12자 이상)", "15.4% (3,072건)"),
    ("② 일반 턴의 앞 맥락에 없는 사실 숫자", "0.9%+"),
    ("③ result 마크업(정의 :·요약 :·# 소제목·HTML 엔티티·수식 formula_N·표 마크업·수식 기호·옛한글)", "32.8%"),
    ("③ result 내부 URL(/Article/)", "3.0% (602건)"),
    ("③ 깨진 call(제목 앞부분 잘림·조사 파편·5어절 이상 비제목)", "2.8% (557건)"),
    ("④ 번역체·로봇 끝인사·낚시형 끝맺음·템플릿 군더더기·능력 단정·답변 속 되묻기·이전 세션 언급", "20.5% (합성 23.7% · 인간 0.2%) / 5.1%"),
    ("⑤ 한 세션 안 동일 call·동일 문서 중복 검색", "54.8% (10,955건)"),
    ("⑥ 평가셋 질문 일치", "0건"),
    ("⑥ 평가셋 문서 제목 일치", "3건"),
    ("① 창 밖 회상: '아까 X에 대해 알려준…'인데 X 가 창의 앞 턴에 없음 · 앞 대화에 없는 인물(동생분…)·지문에 없는 영문 약어를 끌어옴", "-"),
    ("① 첫 턴이 검색 없는 진술(질문·요청 없음): 보이지 않는 앞 질문에 대한 대답으로 시작", "-"),
    ("③ result 속 한글 없는 영어 문장(Positions held 같은 소제목 잔재)", "-"),
    ("④ 답변 끝 감탄·맞장구 군더더기(정말 멋지네요! 등)", "-"),
]


def defect_scan(rows, ev):
    """최종 행에서 결함 6종의 건수(행 단위)를 센다. 파이프라인이 쓰지 않는 방식(출력 JSONL 기준)으로 다시 계산한다."""
    c = collections.Counter()
    for r in rows:
        T = r["turns"]
        t0 = T[0]
        c[0] += depends(t0["q"])
        hist, first = "", next((i for i, t in enumerate(T) if "call" in t), len(T))
        for i, t in enumerate(T):
            if "call" in t:
                title = re.match(r"《([^》]+)》", t["result"]).group(1)
                if not (supported(t["call"][7:], t["q"] + " " + hist) and supported(title, t["q"] + " " + hist)):
                    c[1] += 1
                    break
            hist += " " + t["q"] + " " + t.get("result", "") + " " + t["a"]
        c[2] += any(direct_answer(t) for t in T[:first])
        hist = ""
        for i, t in enumerate(T):
            if "call" not in t and i > first and claimed_numbers(t["a"]) - num_tokens(t["q"] + " " + hist):
                c[3] += 1
                break
            hist += " " + t["q"] + " " + t.get("result", "") + " " + t["a"]
        res = [t["result"] for t in T if "call" in t]
        c[4] += any(re.search(r"정의\s?:|요약\s?:|(?<![A-Za-z])#|&lt;|&gt;|&amp;|&quot;|formula_\d|[A-Za-z]+_[A-Za-z0-9]|\||[⋅−∑∫√≤≥≠±×÷∂∇]|[\u1100-\u11ff]|(\d{4})-\1(?!\d)", x) for x in res)
        c[5] += any("/Article/" in x for x in res)
        hist = ""
        for t in T:
            if "call" in t:
                title, arg = re.match(r"《([^》]+)》", t["result"]).group(1), t["call"][7:]
                stray = squash(arg) not in squash(title) and squash(arg) not in squash(t["q"] + " " + hist)
                if arg != title and ((len(arg) < len(title) and title.startswith(arg)) or josa_frag(arg, title) or len(arg.split()) >= 5 or stray):
                    c[6] += 1
                    break
            hist += " " + t["q"] + " " + t.get("result", "") + " " + t["a"]
        c[7] += any(transl_why(x) for t in T for x in (t["q"], t["a"])) or any(ANSWER_HOOK.search(t["a"]) for t in T) or any(NEG_OPEN.search(t["a"]) and WH_ONLY.search(t["q"]) for t in T) or any("?" in t["a"] for t in T)
        hist, bad = "", False
        for t in T:
            bad |= backref_why(t["q"], hist)
            bad |= referent_why(t["a"], t["q"] + " " + hist + " " + t.get("result", ""))
            bad |= latin_why(t["a"], t["q"] + " " + hist + " " + t.get("result", ""))
            hist += " " + t["q"] + " " + t.get("result", "") + " " + t["a"]
        c[11] += bad
        calls = [t["call"] for t in T if "call" in t]
        titles = [re.match(r"《([^》]+)》", t["result"]).group(1) for t in T if "call" in t]
        c[8] += len(calls) != len(set(calls)) or len(titles) != len(set(titles))
        w = leak_why([{"q": t["q"], "tool": {"title": re.match(r"《([^》]+)》", t["result"]).group(1), "result": t["result"]} if "call" in t else None} for t in T], ev)
        c[9] += w == "question"
        c[10] += w in ("title", "csat")
        c[12] += "call" not in t0 and not ASK.search(t0["q"])
        c[13] += any(re.search(r"[A-Za-z]{3,}\s+[A-Za-z]{2,}", s) and not re.search(r"[가-힣]", s) for x in res for s in re.split(r"(?<=[.?!])\s", re.sub(r"\([^()]*\)", "", re.sub(r"^《[^》]+》\s", "", x))) if s.strip())
        c[14] += any(strip_reaction(t["a"]) != t["a"] for t in T)
    return [(label, prev, c[i], 100 * c[i] / max(1, len(rows))) for i, (label, prev) in enumerate(DEFECTS)]


# ───────────────────────────────────────────────────────── 6. 리포트
def pct(v, p):
    s = sorted(v)
    return s[min(len(s) - 1, int(p * (len(s) - 1) + 0.5))] if s else 0


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
                     + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def funnel(raw, drops, stages):
    rows, left = [["원본(중복 포함)", "-", f"{raw:,}"]], raw
    for k, label in stages + [("cap", "균등 상한 초과분 제외(인간 우선·합성 무작위)")]:
        left -= drops.get(k, 0)
        rows.append([label, f"{drops.get(k, 0):,}", f"{left:,}"])
    return table(["단계", "탈락", "남음"], rows), left


def detail_lines(detail, stages):
    labels = dict(stages)
    return ["- " + labels[k] + ": " + ", ".join(f"{s} {n:,}" for s, n in detail[k].most_common()) for k, _ in stages if detail.get(k)]


def render_sample(r, idx):
    lines = [f"#### 샘플 {idx} · {r['source']} · src_key `{r['src_key']}` · {r['origin']}"]
    for n, t in enumerate(r["turns"], 1):
        lines.append(f"- **턴 {n}{' (검색)' if 'call' in t else ''}**")
        lines.append(f"  - Q: {t['q']}")
        if "call" in t:
            lines.append(f"  - call: `{t['call']}`")
            lines.append(f"  - result: {t['result']}")
        lines.append(f"  - A: {t['a']}")
    return "\n".join(lines)


def pick_samples(rows, rng, n):
    """인간 2건 + 합성 나머지(한쪽이 모자라면 다른 쪽으로 채움)."""
    hum = [r for r in rows if r["origin"] == "human"]
    syn = [r for r in rows if r["origin"] == "synth"]
    take = rng.sample(hum, min(2, len(hum))) + rng.sample(syn, min(n - min(2, len(hum)), len(syn)))
    rest = [r for r in rows if r not in take]
    return take + rng.sample(rest, min(n - len(take), len(rest)))


def build_report(rag, args, ctrl, scan_rows, samples):
    allf = [r for s in rag.values() for r in s["final"]]
    L = ["# AI-Hub 멀티세션 대화 정제 리포트 (SFT v5 편입 후보, 2차)", "",
         f"- 생성: `src/sft/make_aihub_multiturn.py --seed {args.seed}`" + (f" --limit-files {args.limit_files}" if args.limit_files else ""),
         "- 입력: 009·010·011 Training `TL_*.zip` 만 (TS/VL/VS 미사용). 046 공감형 대화는 폐기(어시스턴트 SFT에 부적합). 원본·`data/sft/v5`·`data/sft/v3`·`src/train_sft.py` 는 읽기만/건드리지 않음.",
         "- 처리: 순수 로컬 파이썬 규칙. 외부 LLM API 전송 없음(스크립트에 네트워크·하위 프로세스 호출 없음).",
         "- 토큰 길이: `data/tokenizer/bpe_v6_32k.json`(`src/bpe.py` BPE), `train_sft.build()` 와 같은 시퀀스(특수 토큰 포함).",
         "- ⚠️ `train_sft.turns_of()` 는 `turns` 에서 q·a 만 읽으므로, `call`/`result` 는 병합 시 학습 코드가 혼합 턴을 지원해야 반영된다.", ""]
    flag = "" if len(allf) >= TARGET_MIN else f" — ⚠️ 목표 하한 {TARGET_MIN:,} 미달(품질 우선, 채우지 않음)"
    L += ["## 1. 최종 산출", "", table(["파일", "건수"],
          [[f"aihub_multiturn_rag.jsonl · {s['source']}", f"{len(s['final']):,}"] for s in rag.values()]
          + [["합계" + flag, f"{len(allf):,}"]]), ""]
    L += ["## 2. 단계별 탈락(funnel)", ""]
    for s in rag.values():
        t, left = funnel(s["raw"], s["drops"], RAG_STAGES)
        assert left == len(s["final"])
        L += [f"### {s['key']} → `{s['source']}`", "", f"zip: {', '.join(s['zips'])}", "", t, "", "세부 사유(세션당 첫 사유):", ""]
        L += detail_lines(s["detail"], RAG_STAGES)
        L += ["", "오프너 트리밍 분포(앞에서 자른 턴 수 → 세션 수): " + ", ".join(f"{k}턴 {v:,}" for k, v in sorted(s["trim_hist"].items()))
              + f" · 6턴 초과로 뒤를 자른 세션 {s['cut_tail']:,}", ""]

    L += ["## 3. 인간(A/C/E) vs 합성(GA/GC/GE) 채택", ""]
    rows = []
    for s in rag.values():
        for o in ("human", "synth"):
            n = sum(1 for r in s["final"] if r["origin"] == o)
            ok = sum(1 for r in s["passed"] if r["origin"] == o)
            raw = s["origin_raw"][o]
            rows.append([s["key"], o, f"{raw:,}", f"{ok:,}", f"{n:,}", f"{100 * n / max(1, len(s['final'])):.1f}%"])
    for o in ("human", "synth"):
        n = sum(1 for r in allf if r["origin"] == o)
        rows.append(["합계", o, f"{sum(s['origin_raw'][o] for s in rag.values()):,}",
                     f"{sum(1 for s in rag.values() for r in s['passed'] if r['origin'] == o):,}", f"{n:,}", f"{100 * n / max(1, len(allf)):.1f}%"])
    L += [table(["데이터셋", "origin", "중복 제거 후 세션", "필터 통과", "최종 채택", "채택 내 비율"], rows), "",
          "인간 작성본은 필터를 통과한 것을 전부 채택하고 남는 자리만 합성으로 채웠다(데이터셋별 균등 상한).", ""]

    L += ["## 4. 분포", ""]
    for s in rag.values():
        fin = s["final"]
        L += [f"### {s['key']}", ""]
        L += ["- 턴 수: " + ", ".join(f"{k}턴 {v:,}" for k, v in sorted(collections.Counter(len(r['turns']) for r in fin).items())),
              "- 세션당 도구(검색) 호출 수: " + ", ".join(f"{k}회 {v:,}" for k, v in sorted(collections.Counter(sum('call' in t for t in r['turns']) for r in fin).items())),
              f"- 전체 턴 중 검색 턴 비율: {100 * sum('call' in t for r in fin for t in r['turns']) / max(1, sum(len(r['turns']) for r in fin)):.1f}%"]
        tk = [r["_tokens"] for r in fin]
        L += [f"- 토큰: p50 {pct(tk, .5):,} · p95 {pct(tk, .95):,} · max {max(tk, default=0):,}", ""]
    tk = [r["_tokens"] for r in allf]
    L += ["### 합계", f"- 토큰: p50 {pct(tk, .5):,} · p95 {pct(tk, .95):,} · max {max(tk, default=0):,}", ""]

    L += ["## 5. 결함 6종 정량 스캔 (최종 산출물 기준, 행 단위)", "",
          table(["결함", "1차 검수 수치", "2차 건수", "2차 비율"], [[a, b, f"{c:,}", f"{p:.2f}%"] for a, b, c, p in scan_rows]), ""]
    L += ["## 6. 근거성 검사 대조실험", "",
          "답변을 같은 데이터셋의 다른 검색 턴 지문과 짝지어도 통과하는지로 검사기의 변별력을 본다.", "",
          table(["데이터셋", "대상 검색 턴", "진짜 짝 통과", "섞은 짝 통과"],
                [[k, f"{n:,}", f"{ok:,} ({100 * ok / max(1, n):.1f}%)", f"{sh:,} ({100 * sh / max(1, n):.1f}%)"] for k, (n, ok, sh) in ctrl.items()]), ""]

    L += ["## 7. 무작위 최종 샘플 15건 전문", "", f"seed {args.seed}. 009·010·011 각 5건(인간 2 + 합성 3, 한쪽이 모자라면 다른 쪽으로 대체).", ""]
    i = 1
    for key in RAG_SETS:
        for r in samples[key]:
            L += [render_sample(r, i), ""]
            i += 1
    return "\n".join(L)


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if not k.startswith("_")}, ensure_ascii=False) + "\n")


def allocate(counts, cap):
    """합이 cap 을 넘으면 데이터셋마다 균등 상한을 둔다(통과 수가 상한보다 작은 데이터셋은 전부 유지)."""
    left, out = cap, {}
    for i, (k, v) in enumerate(sorted(counts.items(), key=lambda kv: kv[1])):
        out[k] = min(v, left // (len(counts) - i))
        left -= out[k]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "sft_v5"))
    ap.add_argument("--max-rag", type=int, default=15000, help="009·010·011 합계 상한")
    ap.add_argument("--limit-files", type=int, default=0, help="zip 마다 고르게 N개 JSON 만 (소규모 검증용)")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--overwrite", action="store_true", help="이미 있는 산출물을 덮어쓴다")
    args = ap.parse_args()

    out = Path(args.out_dir)
    p_rag, p_rep = out / "aihub_multiturn_rag.jsonl", out / "aihub_clean_report.md"
    if not args.overwrite and any(p.exists() for p in (p_rag, p_rep)):
        sys.exit(f"이미 있음: {[p.name for p in (p_rag, p_rep) if p.exists()]} — 덮어쓰려면 --overwrite")
    out.mkdir(parents=True, exist_ok=True)

    tok = BPE.load(str(TOKENIZER))
    ev = load_eval()
    print(f"평가셋 누수 목록: 질문 {len(ev['q']):,} · 문서 제목 {len(ev['title']):,} · 수능 지문 문장 {len(ev['csat']):,}", flush=True)
    rng = random.Random(args.seed)
    rag = {}
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for key in RAG_SETS:
            st = run_rag(pool, key, args, tok, ev)
            rag[key] = st
            print(f"[{key}] 원본 {st['raw']:,} · 통과 {len(st['passed']):,} · "
                  + " ".join(f"{k}={v:,}" for k, v in st["drops"].items()), flush=True)

    quota = allocate({k: len(s["passed"]) for k, s in rag.items()}, args.max_rag)
    ctrl = {}
    for key, st in rag.items():
        rows = sorted(st["passed"], key=lambda r: (len(r["src_key"]), r["src_key"]))
        hum = [r for r in rows if r["origin"] == "human"]
        syn = [r for r in rows if r["origin"] == "synth"]
        n = quota[key]
        pick = rng.sample(hum, n) if len(hum) >= n else hum + rng.sample(syn, n - len(hum))
        st["drops"]["cap"] = len(rows) - n
        st["final"] = sorted(pick, key=lambda r: (len(r["src_key"]), r["src_key"]))
        ctrl[key] = grounding_control(st, random.Random(args.seed))
    allf = [r for s in rag.values() for r in s["final"]]
    if len(allf) < TARGET_MIN:
        print(f"⚠️ 목표 하한 {TARGET_MIN:,} 미달: {len(allf):,}건 (품질 우선, 채우지 않음)", flush=True)

    srng = random.Random(args.seed)
    samples = {k: pick_samples(rag[k]["final"], srng, 5) for k in RAG_SETS}
    write_jsonl(p_rag, allf)
    p_rep.write_text(build_report(rag, args, ctrl, defect_scan(allf, ev), samples), encoding="utf-8")
    print(f"저장: {p_rag} ({len(allf):,}) · {p_rep}")


if __name__ == "__main__":
    main()
