"""도구 3종 — calc · clock · search — 와 하네스 라우터.

도구는 "호출이 짧고 정형 · 호출 여부가 문장에서 그대로 읽힘"을 기준으로 골랐다
(notes/24 §5). calc 결과는 300자 이내이고 search는 300자 조각으로 찾은 문단을 최대 1,000자까지
반환한다. 모델이 짊어지는 판단을 최소화하는 것이 원칙이라, 도구 SFT 전에는 라우터가 정규식으로
도구를 고르고 모델은 결과를 읽어 답만 한다.
"""
import ast
import datetime
import math
import operator
import os
import re

import _paths                                    # noqa: F401
from bm25 import BM25, terms_of
from index import Passages, top_passages

# ── calc ─────────────────────────────────────────────────────────────
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}
EXPR = re.compile(r'[\d\s.,+\-*/×÷^()]+')
_OPERATOR = re.compile(r'[+\-*/×÷^]')
_DATE = re.compile(r'^\d{4}\s*[-/.]\s*\d{1,2}\s*[-/.]\s*\d{1,2}$')
MAX_EXPR_CHARS = 200
MAX_AST_DEPTH = 16
MAX_INT_BITS = 4096
MAX_RESULT_CHARS = 300


def _checked(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError('숫자가 아닌 결과')
    if isinstance(value, int) and value.bit_length() > MAX_INT_BITS:
        raise ValueError('중간값이 너무 크다')
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('유한하지 않은 결과')
    return value


def _valid_expr(node):
    """실행하지 않고 산술 AST 형태만 확인한다. 실행 오류는 calc가 짧은 결과로 돌려준다."""
    if isinstance(node, ast.Expression):
        return _valid_expr(node.body)
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, float)) and not isinstance(node.value, bool)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _valid_expr(node.left) and _valid_expr(node.right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _valid_expr(node.operand)
    return False


def _ev(node, depth=0):
    if depth > MAX_AST_DEPTH:
        raise ValueError('식이 너무 깊다')
    if isinstance(node, ast.Expression):
        return _ev(node.body, depth + 1)
    if isinstance(node, ast.Constant):
        return _checked(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _ev(node.left, depth + 1), _ev(node.right, depth + 1)
        if isinstance(node.op, ast.Pow):
            if abs(right) > 64:
                raise ValueError('지수가 너무 크다')
            if isinstance(left, int) and isinstance(right, int) and right > 0 \
                    and left.bit_length() * right > MAX_INT_BITS:
                raise ValueError('중간값이 너무 크다')
        return _checked(_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _checked(_OPS[type(node.op)](_ev(node.operand, depth + 1)))
    raise ValueError('허용되지 않은 식')


def calc(expr):
    """산술식 → 결과 문자열. eval 대신 ast로 숫자·사칙·거듭제곱만 허용한다."""
    if len(expr) > MAX_EXPR_CHARS:
        return '계산 불가 (식이 너무 김)'
    e = expr.replace('×', '*').replace('÷', '/').replace('^', '**').replace(',', '')
    e = re.sub(r'\s+', '', e)
    try:
        v = _ev(ast.parse(e, mode='eval'))
    except (ValueError, SyntaxError, ZeroDivisionError, TypeError, OverflowError) as x:
        return '계산 불가 ({})'.format(x.__class__.__name__)
    if isinstance(v, (int, float)) and abs(v) > 1e30:        # (9^64)^64 같은 식 — 결과가 수천 자리면 문맥을 잡아먹는다
        return '계산 불가 (결과가 너무 큼)'
    if isinstance(v, float) and v.is_integer() and abs(v) < 1e15:
        v = int(v)
    out = '{:,}'.format(v) if isinstance(v, int) else '{:,.6g}'.format(v)
    return out if len(out) <= MAX_RESULT_CHARS else '계산 불가 (결과가 너무 김)'


def find_expr(text):
    """문장 안의 산술식. 연산자가 있고 숫자가 둘 이상인 것만."""
    best = None
    for m in EXPR.finditer(text):
        s = m.group().strip(' \t\r\n.,')
        if len(s) > MAX_EXPR_CHARS or _DATE.fullmatch(s):
            continue
        if not (_OPERATOR.search(s) and len(re.findall(r'\d+(?:\.\d+)?', s)) >= 2):
            continue
        normalized = s.replace('×', '*').replace('÷', '/').replace('^', '**').replace(',', '')
        try:
            tree = ast.parse(normalized, mode='eval')
        except SyntaxError:
            continue
        if not _valid_expr(tree):
            continue
        if best is None or len(s) > len(best):
            best = s
    return best


# ── clock ────────────────────────────────────────────────────────────
_WD = '월화수목금토일'
CLOCK_WORDS = re.compile(
    r'(?:지금|현재)\s*(?:시간|시각|날짜|몇\s*시|며칠|몇\s*일|무슨\s*요일|요일)'
    r'|오늘\s*(?:날짜|며칠|몇\s*일|무슨\s*요일|요일)'
    r'|(?:^|\s)몇\s*시(?:야|예요|에요|인가|지|\?|\s|$)'
)


def clock():
    n = datetime.datetime.now()
    return '{} ({}) {:02d}:{:02d}'.format(n.strftime('%Y-%m-%d'), _WD[n.weekday()], n.hour, n.minute)


# ── search ───────────────────────────────────────────────────────────
class Search:
    def __init__(self, d=None):
        d = d or _paths.config()['index_dir']
        if not os.path.exists(os.path.join(d, 'bm25_terms.json')):
            raise FileNotFoundError('색인이 없다: {} (harness/src/index.py로 만든다)'.format(d))
        self.bm, self.ps = BM25.load(d), Passages(d)

    def __call__(self, q, k=3):
        """[(title, text, score)] 상위 k."""
        out = []
        for p, s in top_passages(self.bm, self.ps, terms_of(None, q), k):   # 300자 조각으로 찾고 문단을 준다
            t, x = self.ps[p]
            out.append((t, x, s))
        return out


# ── 라우터 (도구 SFT 전: 하네스가 고른다) ───────────────────────────
# search는 BM25 점수만으로 못 가른다 — 잡담 10개 16~29 vs 사실 질문 10개 28~56으로 27~29가 겹친다
# ("고마워"의 2-gram '고마'가 제목과 정확히 맞아 29). 질문 단서를 같이 요구하면 사실 10/10 · 잡담 오탐 1/10.
QUESTION_CUE = re.compile(
    r'누구|언제|어디|무엇|뭐|얼마|어떻|왜|몇|어느|무슨|\?'
    r'|설명(?:해|하|해줘)|알려(?:줘|주|달라)|정의|뜻|의미|개념|(?:이|)란\s*(?:무엇|뭐)'
)


def wants_search(msg):
    return bool(QUESTION_CUE.search(msg))


def route(msg):
    """(도구 이름, 인자) 또는 None. search는 점수 문턱을 loop에서 본다."""
    e = find_expr(msg)
    if e:
        return 'calc', e
    if CLOCK_WORDS.search(msg) and not re.search(r'\d{3,}', msg):
        return 'clock', ''
    return None
