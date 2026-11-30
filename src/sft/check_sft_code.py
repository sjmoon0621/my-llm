"""SFT 데이터 코드 검사 (11-14) — 사람·LLM 판정 없이 규칙으로 잡히는 것만

    .venv/bin/python src/sft/check_sft_code.py
    .venv/bin/python src/sft/check_sft_code.py --v2     # 정제본 v2(clean_v2/*.jsonl) → audit/code_check_v2.jsonl

출력: data/sft/audit/code_check.jsonl — {file, line, reason, q, a} (걸린 건만)
      화면에 파일별·이유별 개수. 데이터를 고치거나 빼지 않는다.

검사
  arith_sft   답의 모든 "x ± y = z", "x × y = z"를 계산해 맞는지 · 마지막 식의 두 수가 질문에 있는지
  tool calc   call 식을 계산해 result와 같은지 · 답에 result 숫자가 들어 있는지
  tool clock  result의 요일이 날짜와 맞는지 · 답에 쓴 연·월·일이 result와 같은지
  공통        빈 질문/답 · 질문=답 · 자리표시(<NAME> 등) · 한글 비율 30% 미만(코드·영어 질문 제외)
              · 같은 글자 10번 이상 반복 · 정체성 오염(OpenAI·ChatGPT·"AI 언어 모델") · 답 4,000자 초과
              · 같은 (질문, 답) 쌍 중복 (파일 안·파일 사이)
"""
import ast
import datetime
import json
import operator
import os
import re
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, 'data/sft')
FILES = ['clean_v1/sft_pairs.jsonl', 'clean_v1/facts_train.jsonl', 'clean_v1/multiturn.jsonl', 'tool_sft.jsonl',
         'arith_sft.jsonl', 'identity_pairs_SJ-0.7.1.jsonl', 'read_sft_v6.jsonl', 'read_sft_v6_redo.jsonl']
MASK = re.compile(r'<[A-Z_]{2,20}>')
HANGUL = re.compile(r'[가-힣]')
LETTER = re.compile(r'[가-힣A-Za-z]')
REPEAT = re.compile(r'(.)\1{9,}')
LINK = re.compile(r'https?://|utm_source=|\]\(')        # luna가 다시 쓴 답 12건에 ([cdc.gov](...utm_source=openai)) 같은 출처가 붙었다
IDENTITY = re.compile(r'OpenAI|ChatGPT|GPT-[34]|AI 언어 ?모델|언어 모델로서|인공지능 언어 모델', re.I)
ARITH_EQ = re.compile(r'(\d[\d,]*)\s*([+\-−×x*÷/])\s*(\d[\d,]*)\s*=\s*(\d[\d,]*)')
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
       ast.Mod: operator.mod, ast.Pow: operator.pow, ast.USub: operator.neg, ast.FloorDiv: operator.floordiv}
WEEK = '월화수목금토일'


def num(s):
    return int(s.replace(',', ''))


def safe_eval(expr):
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            if isinstance(n.op, ast.Pow) and abs(ev(n.right)) > 100:
                raise ValueError('pow')
            return OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.operand))
        raise ValueError('expr')
    expr = expr.replace('×', '*').replace('÷', '/').replace('−', '-').replace('^', '**').replace(',', '')
    return ev(ast.parse(expr, mode='eval'))


def same_number(v, text):
    t = text.replace(',', '').strip()
    try:
        places = len(t.split('.')[1]) if '.' in t else 0      # result는 소수 자릿수를 줄여 적는다 (127.783)
        return abs(float(t) - v) <= max(1e-6, 0.5 * 10 ** -places + 1e-9)
    except ValueError:
        return False


def qa_pairs(d):
    if 'turns' in d:
        return [(t['q'], t['a']) for t in d['turns']]
    return [(d.get('question', d.get('q', '')), d.get('answer', d.get('a', '')))]


def check_arith(d):
    a, q = d['answer'], d['question']
    eqs = ARITH_EQ.findall(a)
    if not eqs:
        return '산술: 식을 못 찾음'
    for x, op, y, z in eqs:
        x, y, z = num(x), num(y), num(z)
        f = {'+': x + y, '-': x - y, '−': x - y, '×': x * y, 'x': x * y, '*': x * y}.get(op)
        if f is not None and f != z:
            return '산술: {} {} {} = {} 틀림(맞는 값 {})'.format(x, op, y, z, f)
    x, _, y, _ = eqs[-1]
    qn = {n.replace(',', '') for n in re.findall(r'\d[\d,]*', q)}
    if x.replace(',', '') not in qn or y.replace(',', '') not in qn:
        return '산술: 마지막 식의 수가 질문에 없음'
    return None


def check_tool(d):
    if d.get('tool') == 'calc' and d.get('call', '').startswith('calc '):
        try:
            v = safe_eval(d['call'][5:])
        except (ValueError, SyntaxError, ZeroDivisionError, TypeError):
            return 'calc: 식을 계산 못 함'
        if not same_number(v, d.get('result', '')):
            return 'calc: result {}가 계산값 {}와 다름'.format(d.get('result'), round(v, 6))
        r = d.get('result', '').replace(',', '')
        if r not in d.get('a', '').replace(',', ''):
            return 'calc: 답에 result 숫자가 없음'
    if d.get('tool') == 'clock':
        m = re.match(r'(\d{4})-(\d{2})-(\d{2}) \((.)\)', d.get('result', ''))
        if not m:
            return 'clock: result 형식'
        y, mo, da, wd = int(m[1]), int(m[2]), int(m[3]), m[4]
        if WEEK[datetime.date(y, mo, da).weekday()] != wd:
            return 'clock: 요일이 날짜와 다름'
        a = d.get('a', '')
        for val, unit in ((y, '년'), (mo, '월'), (da, '일')):
            got = re.search(r'(\d+)\s*' + unit, a)
            if got and int(got[1]) != val:
                return 'clock: 답의 {}이 result와 다름'.format(unit)
    return None


def check_common(q, a):
    if not q.strip() or not a.strip():
        return '빈 질문/답'
    if q.strip() == a.strip():
        return '질문=답'
    if MASK.search(q + a):
        return '자리표시'
    if IDENTITY.search(a):
        return '정체성 오염'
    if LINK.search(a) and not LINK.search(q):
        return '링크·출처 표기'
    if REPEAT.search(a):
        return '같은 글자 반복'
    if len(a) > 4000:
        return '답 4,000자 초과'
    letters = LETTER.findall(q + a)
    if letters and len(HANGUL.findall(q + a)) / len(letters) < 0.3 and not re.search(r'코드|python|파이썬|영어|English|번역', q, re.I):
        return '한글 비율 30% 미만'
    return None


def main():
    files = FILES
    out_name = 'audit/code_check.jsonl'
    if '--v2' in sys.argv:
        files = sorted('clean_v2/' + n for n in os.listdir(os.path.join(D, 'clean_v2')) if n.endswith('.jsonl'))
        out_name = 'audit/code_check_v2.jsonl'
    out = open(os.path.join(D, out_name), 'w', encoding='utf-8')
    seen = defaultdict(list)
    stats = defaultdict(Counter)
    totals = Counter()
    for f in files:
        p = os.path.join(D, f)
        for i, l in enumerate(open(p, encoding='utf-8')):
            if not l.strip():
                continue
            d = json.loads(l)
            totals[f] += 1
            reasons = []
            if os.path.basename(f) in ('arith_sft.jsonl', 'arith.jsonl'):
                reasons.append(check_arith(d))
            if d.get('kind') == 'tool':
                reasons.append(check_tool(d))
            pairs = qa_pairs(d)
            reasons += [check_common(q, a) for q, a in pairs]
            if 'turns' not in d:                      # 도구 데이터는 같은 질문·답이라도 호출 단계(call)가 다르면 다른 예시
                seen[(pairs[0][0].strip(), pairs[0][1].strip(), d.get('call', ''), d.get('step', ''))].append((f, i))
            for r in filter(None, reasons):
                stats[f][r.split(':')[0] if r.startswith(('산술', 'calc', 'clock')) and '틀림' not in r else r] += 1
                out.write(json.dumps({'file': f, 'line': i, 'reason': r, 'q': pairs[0][0][:200], 'a': pairs[0][1][:300]},
                                     ensure_ascii=False) + '\n')
    for key, where in seen.items():
        if len(where) > 1:
            for f, i in where[1:]:
                kind = '중복(같은 파일)' if f == where[0][0] else '중복(다른 파일: {})'.format(where[0][0])
                stats[f][kind] += 1
                out.write(json.dumps({'file': f, 'line': i, 'reason': kind, 'q': key[0][:200], 'a': key[1][:300]},
                                     ensure_ascii=False) + '\n')
    for f in files:
        bad = sum(stats[f].values())
        print('{:36s} {:6,}건 · 걸림 {:5,} ({:.1%}) {}'.format(f, totals[f], bad, bad / max(1, totals[f]),
                                                          dict(stats[f].most_common(6))))


if __name__ == '__main__':
    main()
