"""도구 3종 — calc · clock · search — 와 하네스 라우터.

도구는 "호출이 짧고 정형 · 결과가 300자 이내 · 호출 여부가 문장에서 그대로 읽힘"을 기준으로 골랐다
(notes/24 §5). 모델이 짊어지는 판단을 최소화하는 것이 원칙이라, 도구 SFT 전에는 라우터가
정규식으로 도구를 고르고 모델은 결과를 읽어 답만 한다.
"""
import ast
import datetime
import operator
import os
import re

import _paths                                    # noqa: F401
from bm25 import BM25, terms_of
from index import Passages

# ── calc ─────────────────────────────────────────────────────────────
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}
EXPR = re.compile(r'[\d][\d\s.,+\-*/×÷^()]*[\d)]')          # 숫자로 시작해 숫자·괄호로 끝나는 덩어리
_OPERATOR = re.compile(r'[+\-*/×÷^]')


def _ev(node):
    if isinstance(node, ast.Expression):
        return _ev(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        if isinstance(node.op, ast.Pow) and abs(_ev(node.right)) > 64:
            raise ValueError('지수가 너무 크다')
        return _OPS[type(node.op)](_ev(node.left), _ev(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_ev(node.operand))
    raise ValueError('허용되지 않은 식')


def calc(expr):
    """산술식 → 결과 문자열. eval 대신 ast로 숫자·사칙·거듭제곱만 허용한다."""
    e = expr.replace('×', '*').replace('÷', '/').replace('^', '**').replace(',', '')
    e = re.sub(r'\s+', '', e)
    try:
        v = _ev(ast.parse(e, mode='eval'))
    except (ValueError, SyntaxError, ZeroDivisionError, TypeError) as x:
        return '계산 불가 ({})'.format(x.__class__.__name__)
    if isinstance(v, float) and v.is_integer() and abs(v) < 1e15:
        v = int(v)
    return '{:,}'.format(v) if isinstance(v, int) else '{:,.6g}'.format(v)


def find_expr(text):
    """문장 안의 산술식. 연산자가 있고 숫자가 둘 이상인 것만."""
    best = None
    for m in EXPR.finditer(text):
        s = m.group().strip()
        if _OPERATOR.search(s) and len(re.findall(r'\d+', s)) >= 2:
            if best is None or len(s) > len(best):
                best = s
    return best


# ── clock ────────────────────────────────────────────────────────────
_WD = '월화수목금토일'
CLOCK_WORDS = re.compile(r'몇\s*시|몇\s*월|며칠|몇\s*일|무슨\s*요일|요일|오늘\s*(날짜|무슨)|지금\s*(시간|몇)|현재\s*시각|날짜')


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
        for d, s in self.bm.search(terms_of(None, q), k):
            t, x = self.ps[d]
            out.append((t, x, s))
        return out


# ── 라우터 (도구 SFT 전: 하네스가 고른다) ───────────────────────────
# search는 BM25 점수만으로 못 가른다 — 잡담 10개 16~29 vs 사실 질문 10개 28~56으로 27~29가 겹친다
# ("고마워"의 2-gram '고마'가 제목과 정확히 맞아 29). 질문 단서를 같이 요구하면 사실 10/10 · 잡담 오탐 1/10.
QUESTION_CUE = re.compile(r'누구|언제|어디|무엇|뭐|얼마|어떻|왜|몇|어느|무슨|\?')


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
