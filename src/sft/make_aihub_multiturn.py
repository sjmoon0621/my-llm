"""AI-Hub 멀티세션 대화(009·010·011) + 공감형 대화(046) → SFT v5 편입 후보 JSONL (순수 로컬 정제).

    .venv/bin/python src/sft/make_aihub_multiturn.py --seed 42
    .venv/bin/python src/sft/make_aihub_multiturn.py --seed 42 --limit-files 300 --out-dir /tmp/aihub_smoke   # 소규모 검증

입력 (data/ai hub/ 읽기 전용, Training 라벨링 `TL_*.zip` 만 — TS_/VL_/VS_ 는 열지 않는다)
    009 기술과학 · 010 사회과학 · 011 일상대화   02.라벨링데이터/TL_session{2,3,4}.zip
        JSON 1개 = 세션 2개(이전 세션 포함). speaker1(사용자) → speaker2(어시스턴트) 교대.
        speaker2 턴에만 context(검색어·문서)와 selectedContents(문서 문장별 True/False)가 붙는다.
    046 공감형 대화                                 02.라벨링데이터/TL_{감정}_{관계}.zip   (speaker → listener)

출력 (기본 data/sft_v5/ — 새 파일만 만들고, 이미 있으면 --overwrite 없이는 멈춘다)
    aihub_multiturn_rag.jsonl   {source, src_key, origin, turns:[{q,a} | {q,call,result,a}]}
    aihub_empathy_clean.jsonl   {source, src_key, turns:[{q,a}]}
    aihub_clean_report.md       단계별 탈락(funnel)·세부 사유 · 인간/합성 비율 · 분포 · 근거성 대조실험 · 무작위 샘플 15건

라이선스: AI-Hub 원문은 외부 LLM API로 보내지 않는다. 이 파일은 표준 라이브러리와 src/bpe.py 만 쓰고
네트워크·하위 프로세스를 쓰지 않는다. 모든 정제는 아래의 규칙·휴리스틱이다.

세션이 한 단계에서 탈락하면 그 뒤 단계는 보지 않는다(funnel 은 이 순서 그대로).

┌──────────────────┬────────────────────────────────────────────────────────────────────────┐
│ 단계(009/010/011)│ 규칙                                                                    │
├──────────────────┼────────────────────────────────────────────────────────────────────────┤
│ dup_sid          │ sessionID 중복 제거 (JSON마다 이전 세션이 되풀이된다)                      │
│ alt              │ speaker1→speaker2 엄격 교대. 끝의 짝 없는 사용자 발화만 잘라낸다            │
│ 오프너 트리밍      │ 앞 3턴 중 인사·재방문·챗봇 소개·페르소나 선언이 있는 마지막 턴까지 앞을 자른다 │
│ short_after_trim │ 트리밍 후 2턴 미만, 또는 첫 질문이 잘려 나간 앞 맥락에 기대면 탈락           │
│ body_meta        │ 남은 본론(최대 6턴)에 같은 부류가 섞여 있으면 세션 탈락                     │
│ no_tool/window   │ 검색 턴(True 문장 있음) ≥1, 지문 =《제목》+ True 문장 전부 + 앞뒤 문맥 250~900자 │
│ grounding        │ 답변과 True 문장의 핵심어(2~3자 접두 키)·사실 숫자 겹침, 지문 밖 내용 비율      │
│ encyclo          │ 검색 없는 턴이 맥락에 없는 사실 숫자·희귀 고유어를 단정하면 탈락              │
│ reversal … tokens│ 질문에 되묻기 · 정체성 오염 · 인간 행세 · 영어 혼입 · 위키 깨짐 · 존댓말 ·     │
│                  │ 슬랭 · 단답·반복 · BPE v6 토큰 ≤ 3,072 (build() 와 같은 시퀀스 길이로 계산)   │
└──────────────────┴────────────────────────────────────────────────────────────────────────┘

origin: 참가자 ID가 G로 시작(GA/GC/GE)하면 LLM 합성(synth), 아니면 인간 작성(human).
046: listener 존댓말 ≥ 90%. 인간 경험·관계 주장(나도·저도·내가·제가, 가족·연인·직장동료·학교·과거)과 관계 호칭·작업자 플레이스홀더가
     한 번이라도 나오면 탈락. 앞 6턴만 쓰고 3턴 미만은 제외.
상한: 009·010·011 합계가 --max-rag(기본 20,000)를 넘으면 데이터셋마다 균등 상한(통과 수가 적은 쪽은 전부)을 두고
      넘친 만큼을 seed 로 무작위 제외. 046 은 --max-empathy(기본 350) 안에서 평가 점수 순, 동점은 seed 무작위.

⚠️ 병합 전 확인: train_sft.turns_of() 는 turns 에서 q,a 만 읽는다. 이 파일의 call/result 는
   혼합 턴을 지원하도록 학습 코드를 고치기 전까지 무시된다 (이 스크립트는 train_sft.py 를 건드리지 않는다).
"""
import argparse
import collections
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
EMP_ZIP_DIR = "046.공감형 대화/01-1.정식개방데이터/Training/02.라벨링데이터"
SRC_EMP = "aihub_046_empathy"

RES_MIN, RES_TARGET, RES_MAX = 250, 450, 900     # 검색 결과(《제목》 포함) 길이 — 하네스 상한은 1,000자
MIN_TURNS, MAX_TURNS = 2, 6
EMP_MIN_TURNS = 3
MAX_TOKENS = 3072                                # block 4096 에 여유
A_MIN, Q_MIN = 15, 5                             # 답변 최소 15자, 질문 최소 5자
CHUNK = 400                                      # 워커 한 번에 읽을 JSON 수
PAIRS_CAP = 20000                                # 근거성 대조실험에 쓸 (문서, 답변) 쌍의 메모리 상한


# ───────────────────────────────────────────────────────── 1. 텍스트 규칙
def norm(s):
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFC", s).replace("（", "(").replace("）", ")")
    return re.sub(r"\s+", " ", s.replace("\u200b", "").replace("\ufeff", "")).strip()


# 한국어 대화에 있을 이유가 없는 문자: 한자·가나·키릴·히브리·아랍(파슈토어 포함)·인도계·태국
FOREIGN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff\u31f0-\u31ff"
                     r"\u0400-\u052f\u0590-\u08ff\ufb1d-\ufdff\ufe70-\ufeff\u0900-\u0eff]")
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
Q_WORDS = re.compile(r"\?|뭐|무엇|어떤|어떻게|왜|언제|어디|누구|얼마|몇|어느|알려|설명|말해|궁금|인가요|나요|까요|있을까|될까")

# 오프너·메타: 인사/재방문, 챗봇 자기소개, 첫 사람 페르소나 선언, 앞 맥락 의존
GREETS = [
    ("hello", re.compile(r"안녕(하세요|하십니까|\s|[?!~.]|$)")),
    ("glad", re.compile(r"반갑|반가워|처음 뵙|환영합니다")),
    ("revisit", re.compile(r"오랜만|다시 (들어|왔|만나|뵙)|들어왔|접속했|(\d+|이|삼|사|며칠|몇|한|두|세|네)\s?(주일|주|달|개월|년)\s?(만에|만이)")),
    ("offer", re.compile(r"무엇을 도와|어떤 도움")),
]
SELF_INTRO = re.compile(r"(저는|제가|나는)\s?[^.?!]{0,25}(챗봇|AI|인공지능|도우미|봇\b|전문가|상담사|안내원|잘\s?아는|알려\s?드리는)")
DECL_PERSONA = re.compile(r"^(나는|저는|난|전|나|저)\s")
DEPEND = re.compile(r"^(그럼|그러면|그렇다면|그래서|그런데|근데|그리고|그러니까|하지만|그렇지만|그러나|또|아 그럼|아|네|응|음|어|오|와|헉)\b"
                    r"|그것|그게|그건|그걸|이것|이게|이건|이걸|아까|방금|앞서|위에서|말한|말씀하신|그 사람|그분|그때|거기")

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
    return "question_only" if ss and Q_WORDS.search(q) and all(is_question(s) for s in ss) else None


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
FACT_UNIT = re.compile(r"(\d[\d,]*)\s?(?:%|퍼센트|억|조|만|천|km|㎞|kg|㎏|㎡|톤|달러|원|위|배)")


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


def all_numbers(t):
    return {m.replace(",", "") for m in re.findall(r"\d[\d,]*", t)} - {""}


def fact_numbers(t):
    """사실성 숫자: 네 자리 이상(연도 등) 또는 %·억·만·km 같은 단위가 붙은 두 자리 이상. '10가지'·'20대'는 제외."""
    ns = {m.replace(",", "") for m in re.findall(r"\d[\d,]*\d", t) if len(m.replace(",", "")) >= 4}
    return ns | {m.replace(",", "") for m in FACT_UNIT.findall(t) if len(m.replace(",", "")) >= 2}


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
    return None if fact_numbers(a) <= all_numbers(tool["result"] + " " + q + " " + hist) else "unsupported_number"


def grounded(q, a, tool, hist, stop):
    return ground_why(q, a, tool, hist, stop) is None


def encyclo_why(a, ctx, rare):
    """검색 없는 턴: 맥락에 없는 사실 숫자, 또는 맥락에 없는 희귀 핵심어 2개 이상이면 백과사전식 단정."""
    if fact_numbers(a) - all_numbers(ctx):
        return "fact_number"
    ck = keyset(ctx)
    return "rare_words" if sum(1 for k in keyset(a) if k in rare and k not in ck) >= 2 else None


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


def scan(items, fn):
    """fn 이 처음으로 내놓는 사유(참인 값). 없으면 None."""
    for x in items:
        w = fn(x)
        if w:
            return w
    return None


# ───────────────────────────────────────────────────────── 2. 검색 지문 창 (워커)
def clean_doc_sentence(s):
    """문서 문장 정리: 한자·아랍·키릴 병기나 깨진 괄호, 각주·꺾쇠 잔재를 걷어낸다. 그래도 잡음이 남으면 None."""
    s = norm(s)
    s = re.sub(r"\s*\(([^()]*)\)",
               lambda m: "" if FOREIGN.search(m.group(1)) or paren_broken(m.group(1)) else m.group(0), s)
    s = CORNER.sub("", BRACKET.sub("", s))
    s = norm(s)
    if (len(s) < 5 or FOREIGN.search(s) or MASK.search(s) or SLANG.search(s) or IDENTITY.search(s)
            or BROKEN_PAREN.search(s) or re.search(r"[\[\]]", s) or s.count("(") != s.count(")")):
        return None
    return s


def build_window(ctx, sel):
    """selectedContents 에 True 가 있으면 검색 턴. 《제목》 + True 문장 전부 + 앞뒤 문맥(250~900자).
    잡음 때문에 못 쓰는 이웃 문장은 건너뛰고 다음 문장을 붙인다.
    -> None(검색 아님) | {"err": 사유} | {"call","result","true"}"""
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
    title, query = norm(docs[i].get("documentTitle")), norm(ctx.get("query"))
    arg = query or title
    if not arg:
        return {"err": "no_query"}
    if not title:
        return {"err": "no_title"}
    if len(arg) > 100 or FOREIGN.search(arg + title) or MASK.search(arg + title) or CORNER.search(arg + title):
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
    return {"call": "search " + arg, "result": result, "true": true_txt}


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


# ───────────────────────────────────────────────────────── 3. 세션 판정 (009·010·011)
RAG_STAGES = [
    ("dup_sid", "sessionID 중복"),
    ("alt", "화자 교대 위반(연속·누락)"),
    ("short_after_trim", "오프너 트리밍 후 2턴 미만 · 첫 질문이 앞 맥락에 의존"),
    ("body_meta", "본론 중 인사·챗봇 소개·페르소나 혼입"),
    ("no_tool", "도구(검색) 턴 없음"),
    ("window", "검색 지문 구성 실패(다중 문서·길이·잡음)"),
    ("grounding", "문서 근거성 미달"),
    ("encyclo", "일반 턴 백과사전식 단정(사실 숫자·희귀어)"),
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
    return bool(meta_why(t, rec) or IDENTITY.search(q + " " + t["a"]) or (DECL_PERSONA.search(q) and "?" not in q))


def histories(kept):
    out, hist = [], []
    for t in kept:
        out.append(" ".join(hist))
        hist += [t["q"]] + ([t["tool"]["result"]] if t["tool"] else []) + [t["a"]]
    return out


def turn_json(t):
    if t["tool"]:
        return {"q": t["q"], "call": t["tool"]["call"], "result": t["tool"]["result"], "a": t["a"]}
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


def judge_rag(rec, stop, rare, tok):
    """-> (탈락 단계 | None, info). info["sub"] 에 단계 안의 세부 사유."""
    info = {"trim": 0, "kept": 0, "sub": None}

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
    while start < len(turns) and DEPEND.search(turns[start]["q"]) and len(turns) - start > MIN_TURNS:
        start += 1
    info["trim"] = start
    if len(turns) - start < MIN_TURNS or DEPEND.search(turns[start]["q"]):
        return fail("short_after_trim")
    kept = turns[start:start + MAX_TURNS]
    info["kept"] = len(kept)
    info["cut_tail"] = len(turns) - start > MAX_TURNS
    w = scan(kept, lambda t: meta_why(t, rec))
    if w:
        return fail("body_meta", w)
    tools = [t for t in kept if t["tool"] is not None]
    if not tools:
        return fail("no_tool")
    w = scan(tools, lambda t: t["tool"].get("err"))
    if w:
        return fail("window", w)
    hs = histories(kept)
    info["pairs"] = [(t["q"], t["a"], t["tool"], h) for t, h in zip(kept, hs) if t["tool"]]
    w = scan(info["pairs"], lambda p: ground_why(*p, stop))
    if w:
        return fail("grounding", w)
    w = scan(zip(kept, hs), lambda p: None if p[0]["tool"] else encyclo_why(p[0]["a"], p[1] + " " + p[0]["q"], rare))
    if w:
        return fail("encyclo", w)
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


def run_rag(pool, key, args, tok):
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
    stop = {k for k, c in df.items() if c >= 0.02 * n_ans}
    rare = {k for k, c in df.items() if c <= 2}
    passed, seen_first = [], set()
    for r in recs:
        stage, info = judge_rag(r, stop, rare, tok)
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
    st["stop"] = stop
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


# ───────────────────────────────────────────────────────── 4. 046 공감형 대화
EMP_STAGES = [
    ("dup_id", "info.id 중복"),
    ("rating", "평가 미달(등급 우수·평점 4.8 이상 아님)"),
    ("alt", "화자 교대 위반 · 3턴 미만"),
    ("polite", "listener 존댓말 90% 미만"),
    ("claims", "listener 인간 경험·관계 주장(나도·저도·내가·제가·가족·과거)"),
    ("vocative", "관계 호칭·작업자 플레이스홀더"),
    ("identity", "어시스턴트 정체성 오염"),
    ("english", "영어 혼입"),
    ("wiki_noise", "위키 복붙 깨짐·개조식·잘린 어미"),
    ("slang_mask_typo", "슬랭·마스킹·오타"),
    ("short_dup", "단답·반복"),
    ("tokens", "토큰 3,072 초과"),
]
EMP_CLAIMS = [
    ("pronoun", re.compile(r"나도|저도|내가|제가")),
    ("relation_word", re.compile(r"가족|연인|직장\s?동료|학교|학창|과거")),
    ("past_self", re.compile(r"(제가|저는|내가|나는|난)\s?[^.?!]{0,30}(았|었|였|했|겪|경험|적이 있|적 있|한 적|해본|해 본|가봤|가 봤|살았|다녔)")),
    ("experience", dict(HUMAN_CLAIMS)["first_person"]),
    ("relation", re.compile(r"(저희|우리|내|제)\s?(가족|집|엄마|아빠|부모|애|아이|회사|팀|친구|남편|아내|동료|상사|학교|연인|애인)")),
    ("past", re.compile(r"어릴 때|어렸을 때|학창 시절|옛날에|예전에 (저|제|나|내)")),
]
_TITLES = "자기야|자기|여보|당신|오빠|언니|누나|형님|형|누님|아저씨|아줌마|아주머니|이모|삼촌|동생|선배님|선배|후배님|후배|과장님|대리님|팀장님|부장님|차장님|사장님|대표님"
_LEAD = "여보|오빠|언니|누나|형님|누님|아저씨|아줌마|아주머니|이모|삼촌|선배님|후배님|과장님|대리님|팀장님|부장님|차장님|사장님|대표님"
VOCATIVE = re.compile(rf"(^|[\s\"'“‘(\[])({_TITLES})(아|야|이야|님|씨)?\s*([,~!?….]|$)|^({_LEAD})(아|야|이야)?\s")
PLACEHOLDER = re.compile(r"감정\s?화자|화자님|화자씨|청자님|청자씨")


def parse_empathy(zpath, names):
    out = []
    with zipfile.ZipFile(zpath) as z:
        for n in names:
            o = json.loads(z.read(n).decode("utf-8-sig"))
            i = o.get("info") or {}
            ev = i.get("evaluation") or {}
            votes = [v.get("rating", 0) for v in i.get("votes") or []]
            out.append({"id": str(i.get("id")), "grade": ev.get("grade"), "rating": float(ev.get("avg_rating") or 0),
                        "minvote": min(votes) if votes else 0, "rel": i.get("relation"),
                        "utts": [(u.get("role"), norm(u.get("text"))) for u in o.get("utterances") or []]})
    return out


def judge_emp(rec, tok):
    """-> (탈락 단계 | None, 세부 사유 | (turns, tokens))."""
    if rec["grade"] != "우수" or rec["rating"] < 4.8:
        return "rating", None
    u = rec["utts"]
    if len(u) % 2:
        u = u[:-1]
    if any(r != ("speaker" if i % 2 == 0 else "listener") for i, (r, _) in enumerate(u)) or len(u) // 2 < EMP_MIN_TURNS:
        return "alt", None
    pol_all = [honorific(t) for r, t in u if r == "listener"]
    kept = [{"q": u[i][1], "a": u[i + 1][1]} for i in range(0, min(len(u), 2 * MAX_TURNS), 2)]
    pol_kept = [honorific(t["a"]) for t in kept]
    if sum(pol_all) / len(pol_all) < 0.9 or sum(pol_kept) / len(pol_kept) < 0.9:
        return "polite", None
    ls = [t["a"] for t in kept]
    texts = [x for t in kept for x in (t["q"], t["a"])]
    w = scan(ls, lambda x: scan(EMP_CLAIMS, lambda c: c[0] if c[1].search(x) else None))
    if w:
        return "claims", w
    w = scan(texts, lambda x: "placeholder" if PLACEHOLDER.search(x) else ("vocative" if VOCATIVE.search(x) else None))
    if w:
        return "vocative", w
    w = scan(texts, lambda x: (m := IDENTITY.search(x)) and re.sub(r"\s", "", m.group(0)))
    if w:
        return "identity", w
    w = scan(texts, english_why)
    if w:
        return "english", w
    w = scan(texts, wiki_why) or ("bad_ending" if any(bad_ending(x) for x in ls) else None)
    if w:
        return "wiki_noise", w
    w = scan(texts, slang_why)
    if w:
        return "slang_mask_typo", w
    if any(len(t["a"]) < A_MIN or len(t["q"]) < Q_MIN for t in kept) or repetitive(kept):
        return "short_dup", None
    n = count_tokens(kept, tok)
    if n > MAX_TOKENS:
        return "tokens", None
    return None, (kept, n)


def run_empathy(args, tok, rng):
    zips = sorted((AIHUB / EMP_ZIP_DIR).glob("TL_*.zip"))
    assert zips and all(z.name.startswith("TL_") for z in zips), "046: TL zip 을 찾지 못함"
    st = {"zips": len(zips), "drops": collections.Counter(), "raw": 0, "detail": collections.defaultdict(collections.Counter)}
    seen, passed = set(), []
    for zp in zips:
        for rec in parse_empathy(zp, json_names(zp, args.limit_files)):
            st["raw"] += 1
            if rec["id"] in seen:
                st["drops"]["dup_id"] += 1
                continue
            seen.add(rec["id"])
            stage, res = judge_emp(rec, tok)
            if stage:
                st["drops"][stage] += 1
                if isinstance(res, str):
                    st["detail"][stage][res] += 1
                continue
            passed.append({"rec": rec, "turns": res[0], "tokens": res[1]})
    passed.sort(key=lambda p: p["rec"]["id"])
    rng.shuffle(passed)                                  # 평점 같은 후보끼리는 seed 로 무작위
    passed.sort(key=lambda p: (-p["rec"]["rating"], -p["rec"]["minvote"]))
    st["pre_cap"] = len(passed)
    st["drops"]["cap"] = max(0, len(passed) - args.max_empathy)
    st["rows"] = sorted(({"source": SRC_EMP, "src_key": p["rec"]["id"], "turns": p["turns"], "_tokens": p["tokens"],
                          "_rel": p["rec"]["rel"]} for p in passed[:args.max_empathy]), key=lambda r: r["src_key"])
    return st


# ───────────────────────────────────────────────────────── 5. 리포트
def pct(v, p):
    s = sorted(v)
    return s[min(len(s) - 1, int(p * (len(s) - 1) + 0.5))] if s else 0


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
                     + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def funnel(raw, drops, stages):
    rows, left = [["원본(중복 포함)", "-", f"{raw:,}"]], raw
    for k, label in stages + [("cap", "상한 초과분 무작위 제외")]:
        left -= drops.get(k, 0)
        rows.append([label, f"{drops.get(k, 0):,}", f"{left:,}"])
    return table(["단계", "탈락", "남음"], rows), left


def detail_lines(detail, stages):
    labels = dict(stages)
    return ["- " + labels[k] + ": " + ", ".join(f"{s} {n:,}" for s, n in detail[k].most_common()) for k, _ in stages if detail.get(k)]


def render_sample(r, idx):
    lines = [f"#### 샘플 {idx} · {r['source']} · src_key `{r['src_key']}`" + (f" · {r['origin']}" if "origin" in r else "")]
    for n, t in enumerate(r["turns"], 1):
        lines.append(f"- **턴 {n}{' (검색)' if 'call' in t else ''}**")
        lines.append(f"  - Q: {t['q']}")
        if "call" in t:
            lines.append(f"  - call: `{t['call']}`")
            lines.append(f"  - result: {t['result']}")
        lines.append(f"  - A: {t['a']}")
    return "\n".join(lines)


def pick_samples(rows, rng, n):
    """인간/합성 절반씩(한쪽이 모자라면 다른 쪽으로 채움)."""
    hum = [r for r in rows if r["origin"] == "human"]
    syn = [r for r in rows if r["origin"] == "synth"]
    take = rng.sample(hum, min(n // 2, len(hum))) + rng.sample(syn, min(n - n // 2, len(syn)))
    rest = [r for r in rows if r not in take]
    return take + rng.sample(rest, min(n - len(take), len(rest)))


def build_report(rag, emp, args, ctrl, samples):
    L = ["# AI-Hub 멀티세션·공감형 대화 정제 리포트 (SFT v5 편입 후보)", "",
         f"- 생성: `src/sft/make_aihub_multiturn.py --seed {args.seed}`" + (f" --limit-files {args.limit_files}" if args.limit_files else ""),
         "- 입력: Training `TL_*.zip` 만 (TS/VL/VS 미사용). 원본·`data/sft/v5`·`data/sft/v3`·`src/train_sft.py` 는 읽기만/건드리지 않음.",
         "- 처리: 순수 로컬 파이썬 규칙. 외부 LLM API 전송 없음(스크립트에 네트워크·하위 프로세스 호출 없음).",
         "- 토큰 길이: `data/tokenizer/bpe_v6_32k.json`(`src/bpe.py` BPE), `train_sft.build()` 와 같은 시퀀스(특수 토큰 포함).",
         "- ⚠️ `train_sft.turns_of()` 는 `turns` 에서 q·a 만 읽으므로, `call`/`result` 는 병합 시 학습 코드가 혼합 턴을 지원해야 반영된다.", ""]
    tot = sum(len(s["final"]) for s in rag.values())
    L += ["## 1. 최종 산출", "", table(["파일", "건수"],
          [[f"aihub_multiturn_rag.jsonl · {s['source']}", f"{len(s['final']):,}"] for s in rag.values()]
          + [["aihub_multiturn_rag.jsonl 합계", f"{tot:,}"], ["aihub_empathy_clean.jsonl (046)", f"{len(emp['rows']):,}"]]), ""]
    L += ["## 2. 단계별 탈락(funnel)", ""]
    for s in rag.values():
        t, left = funnel(s["raw"], s["drops"], RAG_STAGES)
        assert left == len(s["final"])
        L += [f"### {s['key']} → `{s['source']}`", "", f"zip: {', '.join(s['zips'])}", "", t, "", "세부 사유(세션당 첫 사유):", ""]
        L += detail_lines(s["detail"], RAG_STAGES)
        L += ["", "오프너 트리밍 분포(앞에서 자른 턴 수 → 세션 수): " + ", ".join(f"{k}턴 {v:,}" for k, v in sorted(s["trim_hist"].items()))
              + f" · 6턴 초과로 뒤를 자른 세션 {s['cut_tail']:,}", ""]
    t, left = funnel(emp["raw"], emp["drops"], EMP_STAGES)
    assert left == len(emp["rows"])
    L += ["### 046 → `aihub_046_empathy`", "", f"zip {emp['zips']}개 · 상한 전 통과 {emp['pre_cap']:,}건", "", t, "", "세부 사유(대화당 첫 사유):", ""]
    L += detail_lines(emp["detail"], EMP_STAGES)
    rel = collections.Counter(r["_rel"] for r in emp["rows"])
    L += ["", "최종 관계 분포: " + ", ".join(f"{k} {v}" for k, v in sorted(rel.items())), ""]

    L += ["## 3. 인간(A/C/E) vs 합성(GA/GC/GE) 최종 채택 비율", ""]
    rows = []
    for s in rag.values():
        for o in ("human", "synth"):
            n = sum(1 for r in s["final"] if r["origin"] == o)
            raw = s["origin_raw"][o]
            rows.append([s["key"], o, f"{raw:,}", f"{n:,}", f"{100 * n / max(1, len(s['final'])):.1f}%", f"{100 * n / max(1, raw):.2f}%"])
    allf = [r for s in rag.values() for r in s["final"]]
    for o in ("human", "synth"):
        n = sum(1 for r in allf if r["origin"] == o)
        raw = sum(s["origin_raw"][o] for s in rag.values())
        rows.append(["합계", o, f"{raw:,}", f"{n:,}", f"{100 * n / max(1, len(allf)):.1f}%", f"{100 * n / max(1, raw):.2f}%"])
    L += [table(["데이터셋", "origin", "중복 제거 후 세션", "최종 채택", "채택 내 비율", "채택률"], rows), "",
          "참가자 ID 접두(중복 제거 후): " + ", ".join(f"{s['key']}: " + "/".join(f"{k or '∅'}={v:,}" for k, v in sorted(s['pid_prefix'].items())) for s in rag.values()), ""]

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
    L += ["### 009+010+011 합계", f"- 토큰: p50 {pct(tk, .5):,} · p95 {pct(tk, .95):,} · max {max(tk, default=0):,}", "",
          "### 046", "- 턴 수: " + ", ".join(f"{k}턴 {v:,}" for k, v in sorted(collections.Counter(len(r['turns']) for r in emp['rows']).items())),
          "- 도구 호출: 없음(공감 대화)"]
    tk = [r["_tokens"] for r in emp["rows"]]
    L += [f"- 토큰: p50 {pct(tk, .5):,} · p95 {pct(tk, .95):,} · max {max(tk, default=0):,}", ""]

    L += ["## 5. 근거성 검사 대조실험", "",
          "답변을 같은 데이터셋의 다른 검색 턴 지문과 짝지어도 통과하는지로 검사기의 변별력을 본다(본문을 읽지 않고 확인하는 용도).", "",
          table(["데이터셋", "대상 검색 턴", "진짜 짝 통과", "섞은 짝 통과"],
                [[k, f"{n:,}", f"{ok:,} ({100 * ok / max(1, n):.1f}%)", f"{sh:,} ({100 * sh / max(1, n):.1f}%)"] for k, (n, ok, sh) in ctrl.items()]), ""]

    L += ["## 6. 무작위 최종 샘플 15건 전문", "", f"seed {args.seed}. 009·010·011 각 4건(인간/합성 절반, 한쪽이 없으면 다른 쪽으로 대체), 046 3건.", ""]
    i = 1
    for key in ("009", "010", "011", "046"):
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
    ap.add_argument("--max-rag", type=int, default=20000, help="009·010·011 합계 상한")
    ap.add_argument("--max-empathy", type=int, default=350, help="046 상한")
    ap.add_argument("--limit-files", type=int, default=0, help="zip 마다 고르게 N개 JSON 만 (소규모 검증용)")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--overwrite", action="store_true", help="이미 있는 산출물을 덮어쓴다")
    args = ap.parse_args()

    out = Path(args.out_dir)
    p_rag, p_emp, p_rep = out / "aihub_multiturn_rag.jsonl", out / "aihub_empathy_clean.jsonl", out / "aihub_clean_report.md"
    if not args.overwrite and any(p.exists() for p in (p_rag, p_emp, p_rep)):
        sys.exit(f"이미 있음: {[p.name for p in (p_rag, p_emp, p_rep) if p.exists()]} — 덮어쓰려면 --overwrite")
    out.mkdir(parents=True, exist_ok=True)

    tok = BPE.load(str(TOKENIZER))
    rng = random.Random(args.seed)
    rag = {}
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for key in RAG_SETS:
            st = run_rag(pool, key, args, tok)
            rag[key] = st
            print(f"[{key}] 원본 {st['raw']:,} · 통과 {len(st['passed']):,} · "
                  + " ".join(f"{k}={v:,}" for k, v in st["drops"].items()), flush=True)

    quota = allocate({k: len(s["passed"]) for k, s in rag.items()}, args.max_rag)
    ctrl = {}
    for key, st in rag.items():
        rows = sorted(st["passed"], key=lambda r: (len(r["src_key"]), r["src_key"]))
        st["drops"]["cap"] = len(rows) - quota[key]
        st["final"] = sorted(rng.sample(rows, quota[key]), key=lambda r: (len(r["src_key"]), r["src_key"]))
        ctrl[key] = grounding_control(st, random.Random(args.seed))
    emp = run_empathy(args, tok, rng)
    print(f"[046] 원본 {emp['raw']:,} · 상한 전 통과 {emp['pre_cap']:,} · 최종 {len(emp['rows']):,} · "
          + " ".join(f"{k}={v:,}" for k, v in emp["drops"].items()), flush=True)

    srng = random.Random(args.seed)
    samples = {k: pick_samples(rag[k]["final"], srng, 4) for k in RAG_SETS}
    samples["046"] = srng.sample(emp["rows"], min(3, len(emp["rows"])))
    write_jsonl(p_rag, [r for s in rag.values() for r in s["final"]])
    write_jsonl(p_emp, emp["rows"])
    p_rep.write_text(build_report(rag, emp, args, ctrl, samples), encoding="utf-8")
    print(f"저장: {p_rag} ({sum(len(s['final']) for s in rag.values()):,}) · {p_emp} ({len(emp['rows']):,}) · {p_rep}")


if __name__ == "__main__":
    main()
