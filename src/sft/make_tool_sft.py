"""도구 SFT 데이터 — calc · clock · search + 대조(도구 아님).   API 비용 0.

    .venv/bin/python src/sft/make_tool_sft.py

출력: data/sft/tool_sft.jsonl   훈련용 (calc ~2,900 + 말숫자·문장제 ~1,600 · clock 500 · search 5,006 · none 175)
      data/sft/tool_eval.jsonl  보류 평가용 (calc 60 · 말숫자 한 단계 40 · 두 단계 20 · clock 40 · none 10)
                                search 평가는 rag_eval.jsonl 재사용

레코드 (notes/24 §5 · 하네스 TOOL_FORMAT.md):
    {"kind":"tool", "tool":"calc", "q":"12 곱하기 34는?", "call":"calc 12*34", "result":"408", "a":"12 × 34 = 408입니다."}
train_sft.build()가 이것을
    <|user|> q <|assistant|> <|tool|>call<|end|> <|result|>result<|end|> a <|endoftext|>
로 펴고, call과 a에만 loss를 건다.

원칙: **답은 result를 베껴야만 맞는다.** 숫자·날짜를 무작위로 뽑아 외울 수 없게 하고, 답 문장은 result의
값을 그대로 담는다 — 이것이 "결과 읽기"(run24 RAG 18%의 그 능력)를 강제하는 장치다.
result 문자열 형식은 하네스의 tools.calc / tools.clock 출력과 **같은 함수**로 만든다 (훈련·추론 불일치 방지).
"""
import json
import os
import random
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'harness', 'src'))
from tools import calc, _WD                                     # noqa: E402  하네스와 같은 결과 형식

rng = random.Random(20260920)
OUT_TRAIN = os.path.join(ROOT, 'data/sft/tool_sft.jsonl')
OUT_EVAL = os.path.join(ROOT, 'data/sft/tool_eval.jsonl')


def rec(tool, q, call, result, a):
    return {"source": "tool-" + tool, "kind": "tool", "tool": tool, "q": q, "call": call, "result": result, "a": a}


# ─────────────────────────────────────────── calc
def n(lo=2, hi=9999):
    return rng.randint(lo, hi)


def disp(expr):
    """호출 식(12*34) → 사람 표기(12 × 34)."""
    return expr.replace('*', ' × ').replace('/', ' ÷ ').replace('+', ' + ').replace('-', ' − ').replace('^', '^')


ITEMS = ['사과', '연필', '공책', '음료수', '빵', '커피', '티켓', '책', '마스크', '건전지']
CALC_T = [
    # (질문 템플릿, 식 템플릿, 답 템플릿)  {a}{b}{c}: 숫자, {E}: 표기 식, {R}: 결과
    ("{a} 더하기 {b}는?", "{a}+{b}", "{E} = {R}입니다."),
    ("{a}+{b} 계산해줘", "{a}+{b}", "{E} = {R}입니다."),
    ("{a}와 {b}의 합은 얼마야?", "{a}+{b}", "{a}와 {b}의 합은 {R}입니다."),
    ("{a}에서 {b}를 빼면?", "{a}-{b}", "{E} = {R}입니다."),
    ("{a} 빼기 {b}는 얼마지", "{a}-{b}", "{R}입니다."),
    ("{a} 곱하기 {b}는 얼마야?", "{a}*{b}", "{E} = {R}입니다."),
    ("{a}×{b}는?", "{a}*{b}", "{E} = {R}입니다."),
    ("{a} 나누기 {b}는?", "{a}/{b}", "{E} = {R}입니다."),
    ("{a}를 {b}로 나누면 얼마야", "{a}/{b}", "{a}를 {b}로 나누면 {R}입니다."),
    ("({a}+{b})×{c} 계산해 줘", "({a}+{b})*{c}", "{E} = {R}입니다."),
    ("{a}에 {b}를 곱하고 {c}를 더하면?", "{a}*{b}+{c}", "{E} = {R}입니다."),
    ("{a}의 {b}배는?", "{a}*{b}", "{a}의 {b}배는 {R}입니다."),
    ("{a}의 {p}퍼센트는 얼마야?", "{a}*{p}/100", "{a}의 {p}%는 {R}입니다."),
    ("{a}의 {p}%는?", "{a}*{p}/100", "{R}입니다."),
    ("{a}의 제곱은?", "{a}^2", "{a}의 제곱은 {R}입니다."),
    ("한 개에 {a}원인 {item} {b}개 값은?", "{a}*{b}", "{item} {b}개는 {R}원입니다."),
    ("{item} {b}개에 {a}원이면 한 개에 얼마야?", "{a}/{b}", "한 개에 {R}원입니다."),
    ("{a}원 있는데 {b}원 쓰면 얼마 남아?", "{a}-{b}", "{R}원이 남습니다."),
    ("{a}km를 {b}시간에 갔으면 시속 몇 km야?", "{a}/{b}", "시속 {R}km입니다."),
    ("{a} 곱하기 {b} 나누기 {c}는?", "{a}*{b}/{c}", "{E} = {R}입니다."),
]


def gen_calc(k):
    out = []
    for i in range(k):
        qt, et, at = CALC_T[i % len(CALC_T)]
        v = dict(a=n(), b=n(2, 99) if ('/' in et or '*' in et) else n(), c=n(2, 30), p=rng.choice([5, 10, 15, 20, 25, 30, 50, 75]),
                 item=rng.choice(ITEMS))
        if '{a}-{b}' in et and v['a'] < v['b']:
            v['a'], v['b'] = v['b'], v['a']
        if '/' in et and '{a}/{b}' in et and i % 2 == 0:          # 절반은 나누어떨어지게
            v['a'] = v['b'] * n(2, 500)
        expr = et.format(**v)
        r = calc(expr)
        if r.startswith('계산 불가'):
            continue
        q = qt.format(**v)
        a = at.format(E=disp(expr), R=r, **v)
        out.append(rec('calc', q, 'calc ' + expr, r, a))
    return out


ARITH_LAST = re.compile(r'따라서 (.+?) = (\S+?)(?:이다|입니다)?\.?$')


def convert_arith():
    """기존 산술 SFT 2,000 → calc 호출로. 모델이 직접 자릿수 계산을 배우는 대신 도구를 부른다."""
    out = []
    for l in open(os.path.join(ROOT, 'data/sft/arith_sft.jsonl'), encoding='utf-8'):
        r = json.loads(l)
        m = ARITH_LAST.search(r['answer'].strip().split('\n')[-1])
        if not m:
            continue
        expr = m.group(1).replace(' ', '').replace('×', '*').replace('÷', '/')
        res = calc(expr)
        if res.startswith('계산 불가'):
            continue
        out.append(rec('calc', r['question'], 'calc ' + expr, res, '{} = {}입니다.'.format(disp(expr), res)))
    return out


# ─────────────────────────────────────────── calc: 말로 쓴 숫자 · 문장제 (Sub Model 역할)
# 하네스 정규식(find_expr)은 "12×34" 같은 식만 뽑는다. "삼백에서 오십 빼면", "사과 세 개씩 네 명이면"은
# 모델이 식을 써야 한다 — forced 모드에서 하네스가 `<|tool|>calc`까지 넣고 모델이 ` 300-50<|end|>`를 쓴다.
# step: 1 = 한 단계, 2 = 두 단계 연산 (notes/12: 소형은 다단계 추론이 약하다 — 평가에서 갈라 본다)
_D = '영일이삼사오육칠팔구'


def sino(n):
    """한자어 수사: 300 → 삼백, 1250 → 천이백오십, 10 → 십."""
    if n == 0:
        return '영'
    out = ''
    for unit, name in ((1000, '천'), (100, '백'), (10, '십'), (1, '')):
        d, n = divmod(n, unit)
        if d:
            out += ('' if d == 1 and name else _D[d]) + name
    return out


_NATIVE = {1: '한', 2: '두', 3: '세', 4: '네', 5: '다섯', 6: '여섯', 7: '일곱', 8: '여덟', 9: '아홉', 10: '열',
           11: '열한', 12: '열두', 15: '열다섯', 20: '스무'}


def native(n):
    return _NATIVE[n]


WORD_T = [
    # (질문, 식, 답, 단계)  a·b·c: 숫자,  A·B: 한자어,  na·nb: 고유어
    ("{A}에서 {B} 빼면?", "{a}-{b}", "{R}입니다.", 1),
    ("{A} 더하기 {B}는 얼마야?", "{a}+{b}", "{R}입니다.", 1),
    ("{A} 곱하기 {B}는?", "{a}*{b}", "{R}입니다.", 1),
    ("{A}을 {B}로 나누면?", "{a}/{b}", "{R}입니다.", 1),
    ("사과 {na} 개씩 {nb} 명에게 주면 모두 몇 개야?", "{a}*{b}", "모두 {R}개입니다.", 1),
    ("{a}명이 {c}원씩 내면 모두 얼마야?", "{a}*{c}", "모두 {R}원입니다.", 1),
    ("사탕 {m}개를 {b}명이 똑같이 나누면 한 명에 몇 개야?", "{m}/{b}", "한 명에 {R}개씩입니다.", 1),
    ("시속 {c}km로 {b}시간 가면 몇 km야?", "{c}*{b}", "{R}km입니다.", 1),
    ("가로 {a}cm, 세로 {b}cm인 직사각형 넓이는?", "{a}*{b}", "넓이는 {R}cm²입니다.", 1),
    ("{c}원짜리를 {b}개 사면 얼마야?", "{c}*{b}", "{R}원입니다.", 1),
    ("한 상자에 {a}개씩 {b}상자면 몇 개야?", "{a}*{b}", "{R}개입니다.", 1),
    ("{c}원짜리 물건을 {p}% 할인하면 얼마야?", "{c}*(100-{p})/100", "{R}원입니다.", 2),
    ("사과 {a}개씩 {b}명에게 주고 {s}개가 남았으면 처음에 몇 개였어?", "{a}*{b}+{s}", "처음에 {R}개였습니다.", 2),
    ("{c}원 있었는데 {d}원짜리를 {b}개 샀으면 얼마 남아?", "{c}-{d}*{b}", "{R}원 남습니다.", 2),
    ("{a}명이 {c}원씩 내고 {d}원을 돌려받았으면 모두 얼마 낸 거야?", "{a}*{c}-{d}", "모두 {R}원입니다.", 2),
    ("한 시간에 {a}쪽 읽으면 {m}쪽은 몇 시간 걸려?", "{m}/{a}", "{R}시간 걸립니다.", 1),
]


def gen_word(k):
    out = []
    for i in range(k):
        qt, et, at, step = WORD_T[i % len(WORD_T)]
        a, b = rng.randint(2, 12), rng.randint(2, 12)
        if '{na}' in qt:
            a, b = rng.choice(list(_NATIVE)), rng.choice([2, 3, 4, 5, 6, 7, 8, 9, 10])
        v = dict(a=a, b=b, c=rng.choice(range(500, 20001, 500)), p=rng.choice([10, 20, 25, 30, 50]),
                 s=rng.randint(1, 9), m=a * b * rng.randint(1, 5))
        v['d'] = rng.choice(range(100, max(200, v['c'] // (b + 1)), 100))
        if '{A}' in qt:
            v['a'], v['b'] = rng.randint(10, 999), rng.randint(2, 99)
            if '/' in et:
                v['a'] = v['b'] * rng.randint(2, 50)
            if '-' in et and v['a'] < v['b']:
                v['a'], v['b'] = v['b'], v['a']
            v['A'], v['B'] = sino(v['a']), sino(v['b'])
        if '{na}' in qt:
            v['na'], v['nb'] = native(v['a']), native(v['b'])
        expr = et.format(**v)
        r = calc(expr)
        if r.startswith('계산 불가') or r.startswith('-'):
            continue
        q = qt.format(**v)
        out.append(dict(rec('calc', q, 'calc ' + expr, r, at.format(R=r, **v)), step=step, word=True))
    return out


# ─────────────────────────────────────────── clock
CLOCK_T = [
    ("오늘 며칠이야?", 'date'), ("오늘 날짜 알려줘", 'date'), ("오늘이 몇 월 며칠이지?", 'date'), ("오늘 날짜가 어떻게 돼?", 'date'),
    ("오늘 무슨 요일이야?", 'wd'), ("오늘 요일이 뭐야", 'wd'), ("오늘 무슨 요일?", 'wd'),
    ("지금 몇 시야?", 'time'), ("지금 시간 알려줘", 'time'), ("현재 시각은?", 'time'), ("지금 몇 시 몇 분이야?", 'time'),
    ("오늘 날짜랑 시간 알려줘", 'both'), ("지금 날짜와 시각이 어떻게 돼?", 'both'),
    ("올해가 몇 년이야?", 'year'), ("지금 몇 월이야?", 'month'),
]


def clock_result(y, mo, d, wd, h, mi):
    return '{:04d}-{:02d}-{:02d} ({}) {:02d}:{:02d}'.format(y, mo, d, _WD[wd], h, mi)   # tools.clock()과 같은 형식


def gen_clock(k):
    import datetime
    out = []
    for i in range(k):
        qt, kind = CLOCK_T[i % len(CLOCK_T)]
        dt = datetime.datetime(rng.randint(2024, 2031), rng.randint(1, 12), rng.randint(1, 28), rng.randint(0, 23), rng.randint(0, 59))
        res = clock_result(dt.year, dt.month, dt.day, dt.weekday(), dt.hour, dt.minute)
        wd = _WD[dt.weekday()] + '요일'
        ampm = '오전' if dt.hour < 12 else '오후'
        h12 = dt.hour % 12 or 12
        t = '{} {}시 {}분'.format(ampm, h12, dt.minute) if dt.minute else '{} {}시'.format(ampm, h12)
        a = {'date': '오늘은 {}년 {}월 {}일입니다.'.format(dt.year, dt.month, dt.day),
             'wd': '오늘은 {}입니다.'.format(wd),
             'time': '지금은 {}입니다.'.format(t),
             'both': '오늘은 {}년 {}월 {}일 {}이고, 지금은 {}입니다.'.format(dt.year, dt.month, dt.day, wd, t),
             'year': '올해는 {}년입니다.'.format(dt.year),
             'month': '지금은 {}월입니다.'.format(dt.month)}[kind]
        out.append(rec('clock', qt, 'clock', res, a))
    return out


# ─────────────────────────────────────────── search (rag_sft 변환)
def convert_rag():
    out = []
    for l in open(os.path.join(ROOT, 'data/sft/rag_sft.jsonl'), encoding='utf-8'):
        r = json.loads(l)
        passage = ' '.join(r['passage'].split())                 # 하네스 색인 문단처럼 한 줄로
        out.append(rec('search', r['q'], 'search ' + r['q'].strip(), '《{}》 {}'.format(r['title'], passage), r['a']))
    return out


# ─────────────────────────────────────────── 대조: 도구처럼 보이지만 도구가 아닌 질문
NONE = [
    ("2의 배수는 다 짝수야?", "네. 2의 배수는 2로 나누어떨어지는 수이고, 그런 수를 짝수라고 부릅니다."),
    ("3의 배수를 설명해줘", "3의 배수는 3, 6, 9, 12처럼 3에 정수를 곱한 수입니다. 각 자리 숫자를 더한 값이 3으로 나누어떨어지면 3의 배수입니다."),
    ("소수가 뭐야?", "소수는 1과 자기 자신으로만 나누어떨어지는 1보다 큰 자연수입니다. 2, 3, 5, 7, 11이 소수입니다."),
    ("곱셈과 나눗셈 중 뭘 먼저 계산해?", "곱셈과 나눗셈은 우선순위가 같아서 왼쪽에서 오른쪽 순서로 계산합니다. 괄호가 있으면 괄호 안을 먼저 합니다."),
    ("분수를 소수로 바꾸는 방법 알려줘", "분자를 분모로 나누면 됩니다. 예를 들어 3/4는 3을 4로 나눈 0.75입니다."),
    ("퍼센트가 무슨 뜻이야?", "퍼센트는 전체를 100으로 봤을 때의 비율입니다. 25%는 전체의 4분의 1입니다."),
    ("제곱근이 뭐야?", "제곱해서 어떤 수가 되는 수입니다. 9의 제곱근은 3입니다. 3을 제곱하면 9가 되기 때문입니다."),
    ("1부터 10까지 더하는 공식이 있어?", "네. 1부터 n까지의 합은 n(n+1)/2입니다. n이 10이면 10×11/2 = 55입니다."),
    ("숫자 0은 왜 중요해?", "0은 '없음'을 나타내는 수이자 자릿값 표기의 기준입니다. 0이 있어야 10과 100을 구분할 수 있습니다."),
    ("시간이 참 빠르네", "정말 그렇죠. 무언가에 집중하다 보면 하루가 금방 지나갑니다. 오늘은 어떤 일로 바쁘셨나요?"),
    ("시간 관리 잘하는 법 알려줘", "할 일을 적어 우선순위를 정하고, 큰 일은 작은 단위로 쪼개고, 한 번에 하나씩 하는 것이 기본입니다."),
    ("요일은 왜 7일이야?", "고대 바빌로니아에서 달의 위상이 약 7일마다 바뀌는 것에서 7일 주기가 시작되었고, 이것이 유대교와 로마를 거쳐 널리 퍼졌습니다."),
    ("하루가 24시간인 이유가 뭐야?", "고대 이집트에서 낮과 밤을 각각 12로 나눈 데서 시작되었습니다. 12는 손가락 마디 수로 세기 쉬운 수였습니다."),
    ("한 달은 왜 30일이나 31일이야?", "1년 365일을 12달로 나누면 딱 떨어지지 않아서 30일과 31일을 섞고, 2월만 28일로 맞춘 것입니다."),
    ("윤년은 뭐야?", "1년이 366일인 해입니다. 지구가 태양을 한 바퀴 도는 데 약 365.25일이 걸려 4년마다 하루를 더합니다."),
    ("시계는 누가 발명했어?", "기계식 시계는 13세기 유럽의 수도원에서 시작되었고, 그 전에는 해시계와 물시계를 썼습니다."),
    ("아침에 일찍 일어나는 팁 있어?", "잠자리 시간을 일정하게 하고, 알람을 침대에서 먼 곳에 두고, 일어나자마자 햇빛을 보는 것이 도움이 됩니다."),
    ("숫자 세는 게 어려워", "천천히 하나씩 짚어가며 세어 보세요. 열 개씩 묶어서 세면 큰 수도 헷갈리지 않습니다."),
    ("100점 맞았어!", "축하합니다! 열심히 준비한 보람이 있네요."),
    ("3시에 만나기로 했는데 늦을 것 같아", "먼저 상대에게 연락해서 늦는다고 알리고 예상 도착 시간을 말해 주는 게 좋습니다."),
    ("7이 행운의 숫자인 이유는?", "서양에서 7은 일주일, 무지개 색, 고대의 일곱 행성 등과 맞물려 특별한 수로 여겨졌습니다."),
    ("숫자 13은 왜 불길하다고 해?", "서양 문화에서 최후의 만찬에 13명이 있었다는 이야기 등과 연결되어 불길한 수로 여겨졌습니다. 근거가 있는 것은 아닙니다."),
    ("1년은 몇 초야? 계산 말고 대충", "대충 3천만 초쯤 됩니다. 365일 × 24시간 × 3600초를 하면 약 3,150만 초입니다."),
    ("나 오늘 생일이야", "생일 축하합니다! 좋은 하루 보내세요."),
    ("주말에 뭐 하면 좋을까", "산책이나 가까운 전시를 보러 가는 것도 좋고, 밀린 책을 읽는 것도 좋습니다. 날씨가 좋으면 밖에 나가 보세요."),
    ("몇 시에 자는 게 좋아?", "성인은 7~8시간 수면이 권장되니, 일어나야 하는 시각에서 거꾸로 계산해 잠자리 시간을 정하는 것이 좋습니다."),
    ("숫자를 영어로 어떻게 읽어?", "1은 one, 2는 two, 3은 three, 10은 ten, 100은 hundred, 1000은 thousand입니다."),
    ("더하기 기호는 언제 생겼어?", "+ 기호는 15세기 독일에서 쓰이기 시작했고, 1489년 요하네스 비트만의 책에 처음 인쇄되었습니다."),
    ("구구단 외우는 법 알려줘", "2단부터 순서대로 소리 내어 반복하고, 9단은 십의 자리가 1씩 늘고 일의 자리가 1씩 주는 규칙을 이용하면 쉽습니다."),
    ("숫자 π는 뭐야?", "원의 둘레를 지름으로 나눈 값으로 약 3.14159입니다. 끝없이 이어지는 무리수입니다."),
    ("시간을 되돌릴 수 있을까?", "현재의 물리학으로는 불가능합니다. 시간은 한 방향으로만 흐르는 것으로 이해되고 있습니다."),
    ("5분만 더 자고 싶어", "그 5분이 30분이 되기 쉽습니다. 일어나서 물 한 잔 마시고 시작해 보세요."),
    ("계산기 없이 암산 잘하는 법?", "10의 배수로 어림한 뒤 차이를 보정하고, 곱셈은 자릿수를 나눠 더하는 식으로 연습하면 빨라집니다."),
    ("내 나이 물어보면 어떻게 대답해?", "저는 사용자의 나이를 알 수 없습니다. 알려주시면 기억하겠습니다."),
    ("숫자 게임 하자", "좋습니다. 제가 1부터 100 사이의 수를 하나 생각할게요. 맞혀 보세요."),
    ("달력은 누가 만들었어?", "오늘날 쓰는 그레고리력은 1582년 교황 그레고리오 13세가 율리우스력을 고쳐 만든 것입니다."),
    ("숫자에도 성격이 있을까?", "재미있는 질문이네요. 수학적으로는 없지만, 문화마다 좋아하거나 피하는 숫자가 있습니다."),
    ("시간 나면 뭐 해?", "저는 대화가 없을 때 아무것도 하지 않습니다. 질문이 오면 그때 답합니다."),
    ("초등학교 몇 학년부터 분수 배워?", "보통 3학년 무렵에 분수의 개념을 처음 배우고, 4~5학년에서 분수의 덧셈과 곱셈을 배웁니다."),
    ("숫자 세기 노래 알려줘", "'하나 둘 셋 넷 다섯 여섯 일곱 여덟 아홉 열' 하고 박자에 맞춰 부르는 동요가 흔히 쓰입니다."),
    ("올해 목표가 뭐야?", "저는 목표를 세우진 못하지만, 사용자의 목표를 정리하고 점검하는 건 도울 수 있습니다."),
    ("시간표 짜는 거 도와줄 수 있어?", "네. 하루 중 고정된 일정과 남는 시간을 알려주시면 순서를 제안하겠습니다."),
    ("11월엔 뭐 하면 좋아?", "단풍 구경이나 김장 준비, 연말 계획 세우기가 어울리는 달입니다."),
    ("두 자리 수 곱셈 왜 어려워?", "받아올림이 여러 번 생기고 중간 결과를 기억해야 해서 그렇습니다. 세로셈으로 자리를 맞추면 실수가 줄어듭니다."),
    ("숫자 1은 소수야?", "아닙니다. 소수는 1보다 큰 수로 정의되므로 1은 소수도 합성수도 아닙니다."),
]


def main():
    calc_t = gen_calc(1100)
    word = gen_word(1700)
    calc_a = convert_arith()
    clock = gen_clock(540)
    search = convert_rag()
    none = [{"source": "tool-none", "question": q, "answer": a} for q, a in NONE]
    rng.shuffle(calc_t); rng.shuffle(clock); rng.shuffle(none); rng.shuffle(word)
    w1 = [r for r in word if r['step'] == 1]; w2 = [r for r in word if r['step'] == 2]

    ev = calc_t[:60] + clock[:40] + none[:10] + w1[:40] + w2[:20]
    tr = calc_t[60:] + calc_a + clock[40:] + search + none[10:] * 5 + w1[40:] + w2[20:]    # 대조는 적으니 5벌
    rng.shuffle(tr)
    for path, rows in ((OUT_TRAIN, tr), (OUT_EVAL, ev)):
        with open(path, 'w', encoding='utf-8') as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
    import collections
    print('train', len(tr), dict(collections.Counter(r['source'] for r in tr)))
    print('eval ', len(ev), dict(collections.Counter(r['source'] for r in ev)))
    for r in rng.sample([x for x in tr if x.get('kind') == 'tool'], 4):
        print(' ', json.dumps({k: (v[:80] if isinstance(v, str) else v) for k, v in r.items() if k not in ('source', 'kind')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
