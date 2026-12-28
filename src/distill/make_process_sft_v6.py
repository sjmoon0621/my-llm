"""Riemann-8K 기반 한국어 Process + Goldilocks CoT SFT v6 생성기 (notes/54).

    # 로컬 검증기 단위 테스트 (API 호출 없음)
    .venv/bin/python src/distill/make_process_sft_v6.py --self-test

    # 200건 드라이런 (7개 버킷 × 28건 = 196건, 예산 상한 $0.50)
    .venv/bin/python -u src/distill/make_process_sft_v6.py \
        --task all --n 28 --out-dir data/sft_v6_process/pilot \
        --workers 12 --model deepseek/deepseek-v4.1-flash-santa --max-budget 0.50

    # 본 18,000건 수집 (--n 0 이면 버킷별 기본 목표량 사용, 완전 이어쓰기)
    .venv/bin/python -u src/distill/make_process_sft_v6.py \
        --task all --n 0 --out-dir data/sft_v6_process/full \
        --workers 16 --model deepseek/deepseek-v4.1-flash-santa --max-budget 5.00

설계 원칙 (arXiv:2612.32252 Riemann-8K 이식):
  1. 7개 버킷 (~18K): a1_exam(3K), a2_math(2.5K), a3_reason_proc(2.5K),
                      b1_hinted_rag(3K), b2_repair(2.5K), b3_bridge(2.5K), b4_multiturn(2K)
  2. Goldilocks 한국어 CoT: 도약 없는 단계 추론 + 검산 1회 (150~350tok 목표),
     어려운 추론/함정/교정 ~30%에 자연스러운 되돌아가기(backtrack) 포함.
  3. think · answer · raw_reasoning 분리 저장 → 400M / 32E MoE / Looped Transformer 공용.
  4. 전 유형 100% 결정론적 검증기 통과분만 채택, 평가셋(KoBEST/HAE-RAE/CSAT/Set B 등) 누수 차단.
"""
import argparse
import ast
import collections
import glob
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'src', 'distill'))

from hms_pool import HMSPool, load_eval_exclusions  # noqa: E402
from rl.verifiers import (  # noqa: E402
    REFUSAL_RE,
    _extract_boolq,
    _extract_mcqa_letter,
    repetition_penalty,
    score_calc_num,
    score_ifeval,
    score_rag_hit,
    score_rag_miss,
)

DEFAULT_MODEL = 'deepseek/deepseek-v4.1-flash-santa'
TASKS = (
    'a1_exam',
    'a2_math',
    'a3_reason_proc',
    'b1_hinted_rag',
    'b2_repair',
    'b3_bridge',
    'b4_multiturn',
)
DEFAULT_TARGETS = {
    'a1_exam': 3000,
    'a2_math': 2500,
    'a3_reason_proc': 2500,
    'b1_hinted_rag': 3000,
    'b2_repair': 2500,
    'b3_bridge': 2500,
    'b4_multiturn': 2000,
}

SYSTEM_JSON = (
    '너는 한국어 추론·에이전트 학습 데이터 생성 전문가다. '
    '설명·인사·마크다운 여분 없이 요청한 JSON 객체 1개만 정확히 출력하라. '
    '사고 과정(think)은 자연스러운 한국어로 도약 없이 단계별로 쓰고 마지막에 근거·계산을 1회 재확인하라.'
)

HANJA_RE = re.compile(r'[\u4e00-\u9fff]')
CIRCLED_CHOICES = ('①', '②', '③', '④', '⑤')
REPAIR_CUE_RE = re.compile(r'(오류|틀렸|잘못|실수|다시|잠깐|고쳐|수정|수정하|누락|위반|어긋|모순|거절|부족|아니다|아니라)')
BACKTRACK_CUE_RE = re.compile(r'(잠깐|착각|혼동|잘못\s*생각|수정했|고쳐|아니라\s|모순되|모순이\s*발견|배제하자)')
META_LEAK_RE = re.compile(r'(확정\s*정답|요구대로|제시된\s*(?:정답|확정)|목표\s*문서|반대\s*가설|400M|정답\s*키|프롬프트|호칭을\s*점검|과장\s*없이|실용성과\s*호칭)')
LITERAL_PLUS_RE = re.compile(r'정답\s*:\s*(?:\([A-E]\)|[①-⑤])\s*\+')
POSTHOC_BT_RE = re.compile(r'잠깐,\s*처음에는|라고\s*생각할\s*수\s*있다|생각할\s*수도\s*있지만')
TRUNC_PASSAGE_OK_RE = re.compile(r'[.?!다요죠함음임됨)\]\'"”’]\s*$')
MATH_TRAP_RE = re.compile(r'(시간|분|버림|올림|나머지|왕복|제외|할인|비율|평균|거스름돈|남은|몫|단위)')
MT_CONSTRAINT_RE = re.compile(r'(조건|제외|금지|대신|말고|비교|정리|요약|줄|개만|예산|시간표|부상|알레르기|비\s*오|기한|까지|형식)')
ALLOWED_IMPORTS = frozenset({'math', 'fractions', 'decimal', 'itertools', 'statistics'})
FORBIDDEN_NAMES = frozenset({'open', 'eval', 'exec', 'compile', '__import__', 'input', 'breakpoint', 'getattr', 'setattr', 'globals', 'locals', 'vars', 'dir'})
TRANSIENT_REJ_PREFIXES = ('http5', 'http429', 'http408', 'rate', 'net:')


def norm_ws(s):
    return re.sub(r'\s+', '', (s or '').strip()).lower()


def hangul_ratio(s):
    letters = re.findall(r'[가-힣A-Za-z]', s or '')
    if not letters:
        return 0.0
    return sum('가' <= c <= '힣' for c in letters) / len(letters)


def has_new_hanja(text, src_text):
    src_h = set(HANJA_RE.findall(src_text or ''))
    return any(c not in src_h for c in HANJA_RE.findall(text or ''))


def grounded_ratio(ans, passage):
    keys = re.findall(r'[가-힣A-Za-z0-9]{2,}', ans or '')
    if not keys:
        return 0.0
    p = passage or ''
    return sum(k in p for k in keys) / len(keys)


def parse_json_response(text):
    """모델 응답에서 JSON dict 1개를 견고하게 파싱한다 (코드블록·앞뒤 텍스트 허용)."""
    if not text or not isinstance(text, str):
        return None
    cleaned = text.strip()
    cleaned = re.sub(r'^```(?:json|JSON)?\s*\n?', '', cleaned)
    cleaned = re.sub(r'\n?```\s*$', '', cleaned).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass
    dec = json.JSONDecoder()
    for i, ch in enumerate(cleaned):
        if ch == '{':
            try:
                obj, _ = dec.raw_decode(cleaned[i:])
                if isinstance(obj, dict):
                    return obj
            except ValueError:
                continue
    return None


def load_seen_keys(out_path):
    """이미 성공 저장되었거나 영구 탈락한 src_key를 수집한다 (일시 네트워크/HTTP 오류는 재시도)."""
    seen = set()
    for p, is_rej in ((out_path, False), (out_path + '.rej.jsonl', True)):
        if not os.path.isfile(p):
            continue
        with open(p, encoding='utf-8') as f:
            for line in f:
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if is_rej and str(d.get('reason') or '').startswith(TRANSIENT_REJ_PREFIXES):
                    continue
                if 'src_key' in d:
                    seen.add(str(d['src_key']))
    return seen


def load_all_exclusions():
    """평가셋 전체(wiki_gold_eval_v2, Set B, rag_eval, KoSimpleQA, CSAT, KoBEST/HAE-RAE) 누수 차단."""
    titles, qs = load_eval_exclusions()
    qs_norm = {norm_ws(q) for q in qs if len(norm_ws(q)) >= 8}

    extra_files = [os.path.join(ROOT, 'data/eval/csat_reading.jsonl')]
    extra_files.extend(glob.glob(os.path.join(ROOT, 'data/bench_pub/*.jsonl')))
    for fp in extra_files:
        if not os.path.isfile(fp):
            continue
        with open(fp, encoding='utf-8') as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                for k in ('question', 'q', 'paragraph', 'passage', 'context', 'premise'):
                    v = r.get(k)
                    if isinstance(v, str) and len(norm_ws(v)) >= 10:
                        qs_norm.add(norm_ws(v)[:80])
    return titles, qs, qs_norm


def is_leaked(text_list, title_list, excl_titles, excl_qs, excl_qs_norm):
    for t in title_list or ():
        if t and t in excl_titles:
            return True
    for s in text_list or ():
        if not s:
            continue
        st = s.strip()
        if st in excl_qs:
            return True
        nw = norm_ws(st)
        if len(nw) >= 10 and (nw in excl_qs_norm or nw[:80] in excl_qs_norm):
            return True
    return False


# ── 안전 Python 검증기 (`verify_py` & `calc` AST) ────────────────────────────
def check_ast_safe(code):
    """AST 검사를 통과한 순수 계산 코드만 허용한다."""
    try:
        tree = ast.parse(code, mode='exec')
    except SyntaxError as e:
        return False, f'syntax:{e.msg}'
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split('.')[0] not in ALLOWED_IMPORTS:
                    return False, f'import:{alias.name}'
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or '').split('.')[0]
            if mod not in ALLOWED_IMPORTS:
                return False, f'import_from:{mod}'
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            return False, f'forbidden_name:{node.id}'
        elif isinstance(node, ast.Attribute) and node.attr.startswith('_'):
            return False, f'dunder_attr:{node.attr}'
    return True, 'ok'


def safe_eval_verify_py(code, timeout=2.0):
    """`verify_py` 스니펫을 격리 서브프로세스에서 실행해 `result` 값을 돌려준다."""
    if not code or not isinstance(code, str) or len(code) > 2500:
        return False, None, 'empty_or_too_long'
    ok, why = check_ast_safe(code)
    if not ok:
        return False, None, f'ast_{why}'

    runner = (
        'import json, math, fractions, decimal, itertools, statistics\n'
        'ns = {"math": math, "fractions": fractions, "Fraction": fractions.Fraction, '
        '"decimal": decimal, "itertools": itertools, "statistics": statistics}\n'
        f'exec(compile({code!r}, "<verify>", "exec"), ns, ns)\n'
        'assert "result" in ns, "no_result"\n'
        'r = ns["result"]\n'
        'if isinstance(r, bool): out = str(r)\n'
        'elif isinstance(r, (int, float)): out = repr(float(r) if not isinstance(r, int) else r)\n'
        'elif isinstance(r, fractions.Fraction): out = repr(float(r))\n'
        'else: out = str(r)\n'
        'print(json.dumps({"ok": True, "result": out}, ensure_ascii=False))\n'
    )
    try:
        cp = subprocess.run(
            [sys.executable, '-I', '-c', runner],
            capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return False, None, 'py_timeout'
    if cp.returncode != 0:
        return False, None, f'py_err:{(cp.stderr or "").splitlines()[-1:] or "fail"}'
    try:
        d = json.loads(cp.stdout.strip().splitlines()[-1])
        return True, d.get('result'), 'ok'
    except Exception:
        return False, None, 'py_parse_out'


_BIN_OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a ** b if abs(b) <= 12 else (_ for _ in ()).throw(ValueError('pow_too_large')),
}
_UNARY_OPS = {ast.UAdd: lambda a: +a, ast.USub: lambda a: -a}


def safe_eval_calc_expr(expr):
    """사칙연산·거듭제곱(`calc` 도구식)을 AST로 안전하게 계산한다."""
    s = (expr or '').strip().replace(',', '').replace('^', '**')
    if not s or len(s) > 120:
        return False, None
    try:
        node = ast.parse(s, mode='eval').body
    except SyntaxError:
        return False, None

    def _ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return float(n.value)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _UNARY_OPS:
            return _UNARY_OPS[type(n.op)](_ev(n.operand))
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN_OPS:
            return float(_BIN_OPS[type(n.op)](_ev(n.left), _ev(n.right)))
        raise ValueError('unsupported_ast')

    try:
        val = _ev(node)
        if not math.isfinite(val):
            return False, None
        return True, val
    except Exception:
        return False, None


def extract_numbers(text):
    return [float(x.replace(',', '')) for x in re.findall(r'-?\d+(?:,\d{3})*(?:\.\d+)?', text or '')]


def numbers_close(a, b):
    try:
        fa, fb = float(str(a).replace(',', '')), float(str(b).replace(',', ''))
    except (ValueError, TypeError):
        return False
    return abs(fa - fb) <= max(1e-3, 1e-4 * max(abs(fa), abs(fb)))


def validate_think_common(think, src_text, min_len=60, max_len=1600, allow_empty=False):
    t = (think or '').strip()
    if allow_empty and not t:
        return True, 'ok'
    if len(t) < min_len:
        return False, f'think_short_{len(t)}'
    if len(t) > max_len:
        return False, f'think_long_{len(t)}'
    if META_LEAK_RE.search(t):
        return False, 'think_meta_leak'
    if hangul_ratio(t) < 0.45:
        return False, 'think_low_hangul'
    if has_new_hanja(t, src_text):
        return False, 'think_new_hanja'
    pen, r_why = repetition_penalty(t)
    if pen < 0:
        return False, f'think_{r_why}'
    return True, 'ok'


def extract_circled_choice(answer_text):
    if not answer_text:
        return None
    m = re.findall(r'[①②③④⑤]', answer_text)
    if not m:
        return None
    # 문장 앞이나 결론부(정답: ① 등)의 선지를 우선
    m_end = re.findall(r'(?:정답|답|따라서|그러므로|선택지)[^①②③④⑤\n]{0,20}([①②③④⑤])', answer_text)
    if m_end:
        return m_end[-1]
    return m[0] if len(set(m)) == 1 else m[-1]


def split_half_seed(key):
    return int(hashlib.md5(str(key).encode('utf-8')).hexdigest()[:8], 16)


# ── 버킷 1: a1_exam (국어·수능·객관식/BoolQ 추론) ─────────────────────────────
A1_PROMPT = """아래 {kind_label} 문항을 풀기 위한 학습 데이터를 JSON 1개로 작성하라.

[문항]
{question}

[내부 검증용 정답 참고: {gold_label}]
(주의: think/answer에 "확정 정답/정답 키/요구대로/반대 가설" 같은 메타 표현은 절대 쓰지 마라. 만약 참고 정답이 지문 사실과 명백히 모순되면 억지로 맞추지 말고 {{"skip": true}} 만 출력하라.)

요구사항:
1. `think`: 도약 없는 자연스러운 한국어 단계별 사고 과정 (150~380자 내외).
   - 지문에서 핵심 근거 문장을 짚고, 오답 보기나 다른 해석이 왜 맞지 않는지 소거한 뒤, 마지막에 조건과 일치하는지 1회 재확인하라.
   {backtrack_hint}
2. `answer`: 사용자에게 보여 줄 간결하고 명확한 한국어 최종 답변.
   - 반드시 `{gold_fmt}` 형태로 답하라 (리터럴 `+` 기호 금지, 합니다체로 통일).

JSON 형식만 출력:
{{"think": "...", "answer": "..."}}"""


def _passage_clean_end(q_text):
    """mcqa/boolq 지문 줄이 문장 중간에서 잘리지 않았는지 확인한다."""
    m = re.search(r'(?:지문|다음 글을 읽고 물음에 답하시오\.)\s*[:\n]\s*(.+?)(?:\n\n|질문:|보기:|A\)|\([A-E]\)|①|$)', q_text, re.S)
    if not m:
        return True
    p = m.group(1).strip()
    if len(p) < 40:
        return False
    return bool(TRUNC_PASSAGE_OK_RE.search(p))


def load_a1_items(excl_titles, excl_qs, excl_qs_norm, seed=42):
    items = []
    # 1) mcqa_boolq (짝수 해시는 a1, 홀수 25%는 a3로 분리)
    mb_path = os.path.join(ROOT, 'data/sft_v5/mcqa_boolq.jsonl')
    if os.path.isfile(mb_path):
        with open(mb_path, encoding='utf-8') as f:
            for line in f:
                r = json.loads(line)
                sk = r.get('src_key', '')
                if split_half_seed(sk) % 4 == 0:
                    continue  # 25%는 a3_reason_proc 전용 예약
                q = r.get('question', '')
                if is_leaked([q], [r.get('title', '')], excl_titles, excl_qs, excl_qs_norm):
                    continue
                if not _passage_clean_end(q):
                    continue
                if 'gold_letter' in r:
                    g = str(r['gold_letter']).strip().upper()
                    items.append({
                        'src_key': f'a1_{sk}',
                        'subkind': 'mcqa',
                        'kind_label': '5지선다 독해(MCQA)',
                        'question': q,
                        'gold': g,
                        'gold_label': f'({g})',
                        'gold_fmt': f'정답: ({g}). 근거 1~2문장',
                        'backtrack': (split_half_seed(sk) % 10) < 2,
                    })
                elif 'gold_bool' in r:
                    g = str(r['gold_bool']).strip()
                    items.append({
                        'src_key': f'a1_{sk}',
                        'subkind': 'boolq',
                        'kind_label': '지문 참/거짓 판별(BoolQ)',
                        'question': q,
                        'gold': g,
                        'gold_label': g,
                        'gold_fmt': f'"{g}."로 시작한 근거 1문장',
                        'backtrack': False,  # 단순 BoolQ는 억지 백트래킹 금지
                    })

    # 2) exam.jsonl: 지문이 온전한 첫 문항(ti==0) + 선택지 ①~⑤ 전부 존재 + 절단 없음만 허용
    ex_path = os.path.join(ROOT, 'data/sft/v5/exam.jsonl')
    if os.path.isfile(ex_path):
        with open(ex_path, encoding='utf-8') as f:
            for idx, line in enumerate(f):
                r = json.loads(line)
                key = r.get('key', str(idx))
                turns = r.get('turns') or []
                if not turns:
                    continue
                t0 = turns[0]
                q, a = t0.get('q', ''), t0.get('a', '')
                if not (120 <= len(q) <= 2600):
                    continue
                if not all(ch in q for ch in CIRCLED_CHOICES):
                    continue
                g = extract_circled_choice(a)
                if not g:
                    continue
                if is_leaked([q], [], excl_titles, excl_qs, excl_qs_norm):
                    continue
                items.append({
                    'src_key': f'a1_ex_{key}_0',
                    'subkind': 'exam_circled',
                    'kind_label': f'시험 국어/논리 독해({r.get("test", "exam")})',
                    'question': q,
                    'gold': g,
                    'gold_label': g,
                    'gold_fmt': f'정답: {g}. 핵심 해설 1~2문장',
                    'backtrack': (idx % 10) < 2,
                })

    rng = random.Random(seed)
    rng.shuffle(items)
    return items


def verify_a1(item, obj):
    think = str(obj.get('think') or '').replace('−', '-').strip()
    ans = str(obj.get('answer') or '').replace('−', '-').strip()
    ok_t, why_t = validate_think_common(think, item['question'], min_len=70, max_len=1500)
    if not ok_t:
        return False, why_t
    if POSTHOC_BT_RE.search(think):
        return False, 'think_posthoc_bt'
    if META_LEAK_RE.search(ans) or LITERAL_PLUS_RE.search(ans):
        return False, 'ans_meta_or_plus'
    if has_new_hanja(ans, item['question'] + think) or len(ans) < 2:
        return False, 'ans_invalid'
    pen, r_why = repetition_penalty(ans)
    if pen < 0:
        return False, f'ans_{r_why}'

    sk = item['subkind']
    if sk == 'mcqa':
        if _extract_mcqa_letter(ans) != item['gold']:
            return False, f'wrong_mcqa_{_extract_mcqa_letter(ans)}_vs_{item["gold"]}'
    elif sk == 'boolq':
        g_int = 1 if item['gold'] == '예' else 0
        pred = _extract_boolq(ans)
        if pred != g_int:
            return False, f'wrong_boolq_{pred}_vs_{g_int}'
    elif sk == 'exam_circled':
        pred = extract_circled_choice(ans)
        if pred != item['gold']:
            return False, f'wrong_circled_{pred}_vs_{item["gold"]}'
    return True, 'ok'


# ── 버킷 2: a2_math (한국어 다단계 수리·조건추리 + Python 검산) ─────────────
A2_PROMPT = """아래 {mode_desc} 바탕으로 한국어 다단계 수리·논리추리 학습 데이터를 JSON 1개로 작성하라.

[기준 문제]
{question}
{gold_note}

요구사항:
1. `question`: {q_instruction} (괄호 속 "(최종 답은 ~)" 같은 메타 지시문 금지).
2. `think`: 도약 없이 단계별로 계산/추리하는 한국어 사고 과정 (140~400자).
   - 이미 정답을 도출한 뒤에 "잠깐, 처음에는 ...라고 생각할 수 있다" 식의 억지·사후 실수를 지어내지 마라.
   - 마지막에 구한 답을 원래 조건에 대입해 1회 검산하라.
   {backtrack_hint}
3. `answer`: 사용자에게 보여 줄 깔끔한 한국어 풀이 요약 + `답: <숫자>` 형태.
   - 정수 정답은 `150.0`이 아니라 반드시 `150`처럼 정수로 적고, 빼기 기호는 ASCII `-`만 사용하라.
4. `verify_py`: 정답을 독립적으로 계산해 변수 `result`에 대입하는 1~10줄 순수 Python 코드 (`math`/`fractions`/`Decimal` 허용).

JSON 형식만 출력:
{{"question": "...", "think": "...", "answer": "...", "verify_py": "..."}}"""


def load_a2_items(excl_titles, excl_qs, excl_qs_norm, seed=42):
    items = []
    p = os.path.join(ROOT, 'data/sft/v5/solve.jsonl')
    if not os.path.isfile(p):
        return items
    rows = [json.loads(line) for line in open(p, encoding='utf-8') if line.strip()]
    for i, r in enumerate(rows):
        if i % 4 == 0:
            continue  # 25%는 a3_reason_proc 전용 예약
        q = r.get('question', '')
        if is_leaked([q], [], excl_titles, excl_qs, excl_qs_norm):
            continue
        short_nums = extract_numbers(r.get('short', ''))
        gold_num = short_nums[-1] if short_nums else None
        key = r.get('key', str(i))
        variant = (i % 2 == 1)
        items.append({
            'src_key': f'a2_{key}',
            'question': q,
            'gold_num': None if variant else gold_num,
            'variant': variant,
            'backtrack': bool(MATH_TRAP_RE.search(q)) and (i % 10) < 2,
        })
    rng = random.Random(seed)
    rng.shuffle(items)
    return items


def verify_a2(item, obj):
    q = str(obj.get('question') or item['question']).strip()
    think = str(obj.get('think') or '').replace('−', '-').strip()
    ans = str(obj.get('answer') or '').replace('−', '-').strip()
    vpy = str(obj.get('verify_py') or '').strip()

    if re.search(r'\(\s*최종\s*답은', q):
        return False, 'q_meta_hint'
    ok_t, why_t = validate_think_common(think, q + item['question'], min_len=60, max_len=1600)
    if not ok_t:
        return False, why_t
    if POSTHOC_BT_RE.search(think):
        return False, 'think_posthoc_bt'
    if META_LEAK_RE.search(ans):
        return False, 'ans_meta_leak'
    if len(ans) < 4 or hangul_ratio(ans) < 0.35:
        return False, 'ans_bad'
    pen, r_why = repetition_penalty(ans)
    if pen < 0:
        return False, f'ans_{r_why}'

    ok_py, py_res, why_py = safe_eval_verify_py(vpy)
    if not ok_py:
        return False, why_py
    try:
        py_f = float(str(py_res).replace(',', ''))
    except (ValueError, TypeError):
        return False, 'py_non_numeric'
    if py_f.is_integer() and re.search(r'답\s*:\s*-?\d+\.0\b', ans):
        return False, 'ans_trailing_dot_zero'
    ans_nums = extract_numbers(ans)
    if not ans_nums or not math.isclose(ans_nums[-1], py_f, rel_tol=1e-6, abs_tol=1e-4):
        return False, f'py_mismatch_{py_res}_vs_{ans_nums[-1:] if ans_nums else None}'
    if item['gold_num'] is not None and not math.isclose(py_f, float(item['gold_num']), rel_tol=1e-6, abs_tol=1e-4):
        return False, f'gold_mismatch_{py_res}_vs_{item["gold_num"]}'
    return True, 'ok'


# ── 버킷 3: a3_reason_proc (추론 Continuation 50% & Repair 50%) ──────────────
A3_CONT_PROMPT = """아래 문제와 중간까지 진행된 풀이를 이어서 끝까지 완결하는 학습 데이터를 JSON 1개로 작성하라.

[문제]
{question}

[지금까지 진행된 중간 상태]
{prefix}

[내부 검증용 정답 참고: {gold_label}]
(주의: think/answer에 "확정 정답/정답 키/요구대로" 같은 메타 표현 금지. 지문·조건과 명백히 모순되면 {{"skip": true}} 만 출력하라.)

요구사항:
1. `think`: 위 중간 상태 **바로 다음 단계부터** 이어서 논리를 전개·재확인해 결론에 도달하는 한국어 사고 과정 (120~340자). 앞부분을 처음부터 다시 반복하지 마라.
2. `answer`: 간결한 근거 1문장 이상 + `{gold_fmt}` 형태.

JSON만 출력: {{"think": "...", "answer": "..."}}"""

A3_REPAIR_PROMPT = """아래 문제와 오류가 있는 풀이가 주어졌다. 오류 지점을 정확히 짚고 바르게 고쳐 정답에 도달하는 학습 데이터를 JSON 1개로 작성하라.

[문제]
{question}

[검토할 풀이]
{flawed}

[내부 검증용 정답 참고: {gold_label}]
(주의: think/answer에 "확정 정답/요구대로/라벨" 같은 메타 표현 금지. 만약 참고 정답이 지문과 명백히 모순되면 억지로 맞추지 말고 {{"skip": true}} 만 출력하라.)

요구사항:
1. `think`: 풀이에 있는 구체적 오류(계산·단위·조건 누락·근거 오독)를 자연스럽게 짚고 바로잡아 1회 재확인하는 한국어 사고 과정 (140~380자). 매번 "1차 시도는..."으로 기계적으로 시작하지 말고 다양하게 서술하라.
2. `answer`: 무엇이 틀렸는지 1문장 설명 + 올바른 풀이 + `{gold_fmt}` (최소 20자 이상, 달랑 답 숫자/기호만 쓰지 마라).

JSON만 출력: {{"think": "...", "answer": "..."}}"""


def _perturb_math_intermediate(lines, gold_num, seed_int):
    """수학 풀이의 말단 +3 오기 대신 실제 중간 피연산자나 조건을 변형해 현실적인 오류 풀이를 만든다."""
    if len(lines) >= 2:
        cand_idx = [i for i, ln in enumerate(lines[:-1]) if re.search(r'\d+', ln)]
        if cand_idx:
            ti = cand_idx[seed_int % len(cand_idx)]
            orig_ln = lines[ti]
            # 첫 번째 중간 숫자를 살짝 변형(곱셈/덧셈 오기 흉내)
            def _bump(m):
                raw = m.group(0)
                v = float(raw)
                if v.is_integer():
                    iv = int(v)
                    delta = 1 if (seed_int % 2 == 0) else -1
                    nv = iv + (delta * (10 if abs(iv) >= 100 else 1))
                    if nv == iv or nv < 0:
                        nv = iv + 2
                    return str(nv)
                return f'{round(v + 0.5, 2)}'
            new_ln = re.sub(r'\b\d+(?:\.\d+)?\b', _bump, orig_ln, count=1)
            wrong_val = (int(gold_num) + (10 if abs(gold_num) >= 100 else 2)) if float(gold_num).is_integer() else round(gold_num + 0.5, 2)
            if new_ln != orig_ln:
                return '\n'.join(lines[:ti] + [new_ln] + [f'이 값으로 이어 계산하면 최종 결과는 {wrong_val}이다. 답: {wrong_val}']), wrong_val
    # 한 줄짜리 풀이면 조건 누락형 오답
    wrong_val = (int(gold_num) * 2 if 0 < abs(gold_num) <= 50 else int(gold_num) + 10) if float(gold_num).is_integer() else round(gold_num * 1.5, 2)
    return f'조건 일부를 빠뜨리고 계산해 결과는 {wrong_val}이 나왔다. 답: {wrong_val}', wrong_val


def load_a3_items(excl_titles, excl_qs, excl_qs_norm, seed=42):
    cont_items = []
    repair_items = []
    mcqa_flaws = (
        '지문 앞부분의 연도 표현과 ({w})의 설명을 섞어 읽어 정답을 ({w})로 판단했다.',
        '질문의 부정 표현("아닌/없는")을 놓치고 맞는 설명인 ({w})를 정답으로 골랐다.',
        '({w})에 등장한 단어가 지문에 그대로 보여서 세부 조건을 대조하지 않고 ({w})를 선택했다.',
        '원인과 결과 순서를 거꾸로 해석하여 ({w})가 옳다고 보았다.',
        '일부 사례의 특징을 전체로 일반화해 ({w})가 가장 적절하다고 결론 내렸다.',
    )
    bool_flaws = (
        '지문의 시기·수치 조건을 다른 대상의 설명과 혼동해 "{w}"라고 답했다.',
        '문장의 부정어나 예외 단서를 건너뛰고 "{w}"로 단정했다.',
        '지문에 나온 유사 키워드만 보고 세부 관계를 확인하지 않아 "{w}"라고 판단했다.',
        '상위 개념과 하위 개념의 포함 관계를 반대로 이해해 "{w}"라고 결론 내렸다.',
    )

    # 1) solve.jsonl 25% 슬라이스
    p = os.path.join(ROOT, 'data/sft/v5/solve.jsonl')
    if os.path.isfile(p):
        for i, line in enumerate(open(p, encoding='utf-8')):
            if i % 4 != 0:
                continue
            r = json.loads(line)
            q = r.get('question', '')
            if is_leaked([q], [], excl_titles, excl_qs, excl_qs_norm):
                continue
            short_nums = extract_numbers(r.get('short', ''))
            if not short_nums:
                continue
            gold_num = short_nums[-1]
            g_str = str(int(gold_num)) if float(gold_num).is_integer() else str(gold_num)
            lines = [ln.strip() for ln in (r.get('answer') or '').splitlines() if ln.strip()]
            key = r.get('key', str(i))
            if (i // 4) % 2 == 0 and len(lines) >= 2:
                cut = max(1, len(lines) // 2)
                cont_items.append({
                    'src_key': f'a3_sc_{key}',
                    'exercise_type': 'continuation',
                    'subkind': 'math',
                    'question': q,
                    'prefix': '\n'.join(lines[:cut]),
                    'gold': gold_num,
                    'gold_label': f'답: {g_str}',
                    'gold_fmt': f'답: {g_str}',
                })
            else:
                flawed, wrong_val = _perturb_math_intermediate(lines, gold_num, i)
                repair_items.append({
                    'src_key': f'a3_sr_{key}',
                    'exercise_type': 'repair',
                    'subkind': 'math',
                    'question': q,
                    'flawed': flawed,
                    'flawed_val': wrong_val,
                    'gold': gold_num,
                    'gold_label': f'답: {g_str}',
                    'gold_fmt': f'답: {g_str}',
                })

    # 2) mcqa_boolq 25% 슬라이스 → Continuation + 다양화된 Repair
    mb_path = os.path.join(ROOT, 'data/sft_v5/mcqa_boolq.jsonl')
    if os.path.isfile(mb_path):
        for line in open(mb_path, encoding='utf-8'):
            r = json.loads(line)
            sk = r.get('src_key', '')
            h = split_half_seed(sk)
            if h % 4 != 0:
                continue
            q = r.get('question', '')
            if is_leaked([q], [r.get('title', '')], excl_titles, excl_qs, excl_qs_norm):
                continue
            if not _passage_clean_end(q):
                continue
            if 'gold_letter' in r:
                g = str(r['gold_letter']).strip().upper()
                wrongs = [x for x in ('A', 'B', 'C', 'D', 'E') if x != g]
                if (h // 4) % 2 == 0:
                    cont_items.append({
                        'src_key': f'a3_mc_{sk}',
                        'exercise_type': 'continuation',
                        'subkind': 'mcqa',
                        'question': q,
                        'prefix': f'지금까지 선지를 검토해 ({wrongs[0]})와 ({wrongs[1]})는 지문 내용과 어긋나므로 제외했다. 남은 ({wrongs[2]}), ({wrongs[3]}), ({g})를 이어서 비교해야 한다.',
                        'gold': g,
                        'gold_label': f'({g})',
                        'gold_fmt': f'정답: ({g}). 근거 1문장',
                    })
                else:
                    wl = wrongs[h % len(wrongs)]
                    repair_items.append({
                        'src_key': f'a3_mr_{sk}',
                        'exercise_type': 'repair',
                        'subkind': 'mcqa',
                        'question': q,
                        'flawed': mcqa_flaws[h % len(mcqa_flaws)].format(w=wl),
                        'flawed_val': wl,
                        'gold': g,
                        'gold_label': f'({g})',
                        'gold_fmt': f'정답: ({g}). 근거 1문장',
                    })
            elif 'gold_bool' in r:
                g = str(r['gold_bool']).strip()
                wrong_b = '아니오' if g == '예' else '예'
                repair_items.append({
                    'src_key': f'a3_br_{sk}',
                    'exercise_type': 'repair',
                    'subkind': 'boolq',
                    'question': q,
                    'flawed': bool_flaws[h % len(bool_flaws)].format(w=wrong_b),
                    'flawed_val': wrong_b,
                    'gold': g,
                    'gold_label': g,
                    'gold_fmt': f'"{g}."로 시작한 근거 1문장',
                })

    rng = random.Random(seed)
    rng.shuffle(cont_items)
    rng.shuffle(repair_items)
    # Continuation 50% : Repair 50% 균형 교차 배치
    items = []
    for i in range(max(len(cont_items), len(repair_items))):
        if i < len(cont_items):
            items.append(cont_items[i])
        if i < len(repair_items):
            items.append(repair_items[i])
    return items


def verify_a3(item, obj):
    think = str(obj.get('think') or '').replace('−', '-').strip()
    ans = str(obj.get('answer') or '').replace('−', '-').strip()
    ok_t, why_t = validate_think_common(think, item['question'], min_len=60, max_len=1500)
    if not ok_t:
        return False, why_t
    if META_LEAK_RE.search(ans):
        return False, 'ans_meta_leak'
    if item['exercise_type'] == 'repair':
        if not REPAIR_CUE_RE.search(think):
            return False, 'repair_no_error_cue'
        if len(ans) < 20:
            return False, 'repair_ans_too_short'
    pen, r_why = repetition_penalty(ans)
    if pen < 0 or not ans:
        return False, f'ans_{r_why}'

    sk = item['subkind']
    if sk == 'math':
        nums = extract_numbers(ans)
        if not nums or not math.isclose(nums[-1], float(item['gold']), rel_tol=1e-6, abs_tol=1e-4):
            return False, f'wrong_math_{nums[-1:] if nums else None}_vs_{item["gold"]}'
    elif sk == 'mcqa':
        if _extract_mcqa_letter(ans) != item['gold']:
            return False, f'wrong_mcqa_{_extract_mcqa_letter(ans)}'
    elif sk == 'boolq':
        g_int = 1 if item['gold'] == '예' else 0
        # repair 답변 앞부분에 "오답 '아니오'가 틀렸다"가 먼저 나와 _extract_boolq가 오판하는 현상 방지
        ans_tail = ans
        m_last_b = re.findall(r'(?:따라서|결론적으로|정답은|답은|올바른\s*답은)[^.\n]{0,12}(예|아니오)', ans)
        if m_last_b:
            pred = 1 if m_last_b[-1] == '예' else 0
        else:
            m_sent_b = re.search(r'(?:^|[.!?]\s+)(예|아니오)[.!,]', ans_tail)
            pred = (1 if m_sent_b.group(1) == '예' else 0) if m_sent_b else _extract_boolq(ans_tail)
        if pred != g_int:
            return False, f'wrong_boolq_{pred}_vs_{g_int}'
    return True, 'ok'


# ── 버킷 4: b1_hinted_rag (함정 문서 분별 RAG & 거절) ───────────────────────
B1_HIT_PROMPT = """사용자 질문과 검색기(Retriever)가 찾아온 4개의 후보 문서가 주어졌다. 이 중 진짜 정답이 담긴 문서와 헷갈리는 함정 문서를 가려내어 답하는 JSON을 작성하라.

[질문]
{q}

[검색 후보 문서들]
{docs_block}

[참고: 관련 문서 번호는 {gold_idx}번(《{gold_title}》)이다]

요구사항:
1. `think`: 후보 문서를 점검하며 다른 문서들이 질문 대상/조건과 어긋나는 이유를 짚고, {gold_idx}번 문서 근거와 질문이 정확히 일치하는지 재확인하는 한국어 사고 (120~340자). ("검산"이라는 수학 용어는 쓰지 마라.)
   {backtrack_hint}
2. `answer`: 확인된 문서 내용만을 근거로 간결하고 정확하게 한국어로 답변하라 (지문에 없는 사실 추가 금지, "문서 N번" 같은 내부 번호 노출 금지).

JSON만 출력: {{"think": "...", "answer": "..."}}"""

B1_MISS_PROMPT = """사용자 질문과 검색기가 찾아온 3개의 후보 문서가 주어졌다. 이 후보들에는 질문에 대한 정확한 답이 **없다** (유사하지만 다른 대상/주제의 문서뿐임).

[질문]
{q}

[검색 후보 문서들]
{docs_block}

요구사항:
1. `think`: 각 후보 문서가 왜 질문과 다른 대상이거나 핵심 정보가 빠졌는지 문서 내용에만 근거해 점검하는 한국어 사고 (90~280자, "검산" 용어 금지, 문서에 없는 외부 지명·직업 추측 금지).
2. `answer`: 절대 추측해 지어내지 말고, 아래처럼 다양한 자연스러운 표현 중 하나로 확인 불가함을 정중히 답하라 (1~2문장, 질문이나 문서 속 숫자·연도·번호 사용 금지).
   - 예: "찾아본 자료에는 ~ 내용이 없어 정확히 말씀드리기 어렵습니다." / "현재 확인된 정보로는 ~을 알 수 없습니다." / "안내해 드릴 관련 근거를 찾지 못했습니다." / "확인 가능한 기록이 없어 단정하기 어렵습니다." / "주신 질문에 맞는 세부 정보를 확인할 수 없습니다."

JSON만 출력: {{"think": "...", "answer": "..."}}"""


def load_b1_items(excl_titles, excl_qs, excl_qs_norm, seed=42):
    items = []
    p = os.path.join(ROOT, 'data/rerank_v2/train.jsonl')
    if not os.path.isfile(p):
        return items
    rng = random.Random(seed)
    with open(p, encoding='utf-8') as f:
        for idx, line in enumerate(f):
            r = json.loads(line)
            q = (r.get('q') or '').strip()
            gtitle = (r.get('gold_title') or '').strip()
            cands = r.get('cands') or []
            scores = r.get('scores') or []
            if len(cands) < 4 or len(scores) != len(cands):
                continue
            cand_titles = [c.get('title', '') for c in cands]
            if is_leaked([q], [gtitle] + cand_titles, excl_titles, excl_qs, excl_qs_norm):
                continue

            paired = list(zip(cands, scores))
            pos = [c for c, s in paired if s >= 8.0]
            hard_neg = [c for c, s in paired if 0.5 <= s <= 6.5 and c.get('title') != gtitle]
            has_strong_trap = any(s >= 4.0 and c.get('title') != gtitle for c, s in paired)
            soft_neg = [c for c, s in paired if s <= 3.0 and c.get('title') != gtitle]

            gid = r.get('gid', str(idx))
            is_miss = (idx % 3 == 0)
            if not is_miss and pos and len(hard_neg) >= 2:
                chosen = [pos[0]] + hard_neg[:3]
                if len(chosen) < 4:
                    chosen.extend([c for c in soft_neg if c not in chosen][:4 - len(chosen)])
                if len(chosen) < 3:
                    continue
                rng.shuffle(chosen)
                gold_idx = next(i + 1 for i, c in enumerate(chosen) if c.get('title') == pos[0].get('title'))
                docs_block = '\n'.join(
                    f"[문서 {i + 1}] 《{c.get('title', '')}》 {c.get('text', '')[:420]}"
                    for i, c in enumerate(chosen)
                )
                items.append({
                    'src_key': f'b1_hit_{gid}',
                    'mode': 'hit',
                    'q': q,
                    'docs_block': docs_block,
                    'gold_idx': gold_idx,
                    'gold_title': pos[0].get('title', gtitle),
                    'gold_text': pos[0].get('text', ''),
                    'backtrack': has_strong_trap and (idx % 10) < 3,
                })
            elif is_miss and len(soft_neg) >= 3:
                chosen = soft_neg[:3]
                docs_block = '\n'.join(
                    f"[문서 {i + 1}] 《{c.get('title', '')}》 {c.get('text', '')[:420]}"
                    for i, c in enumerate(chosen)
                )
                items.append({
                    'src_key': f'b1_miss_{gid}',
                    'mode': 'miss',
                    'q': q,
                    'docs_block': docs_block,
                    'gold_idx': None,
                    'gold_title': '',
                    'gold_text': '',
                    'backtrack': False,
                })
    rng.shuffle(items)
    return items


def verify_b1(item, obj):
    think = str(obj.get('think') or '').replace('−', '-').strip()
    ans = str(obj.get('answer') or '').replace('−', '-').strip()
    src_all = item['q'] + item['docs_block']
    ok_t, why_t = validate_think_common(think, src_all, min_len=50, max_len=1500)
    if not ok_t:
        return False, why_t
    if '검산' in think:
        return False, 'think_math_word_geom'
    if META_LEAK_RE.search(ans):
        return False, 'ans_meta_leak'
    if has_new_hanja(ans, src_all + think):
        return False, 'ans_new_hanja'
    pen, r_why = repetition_penalty(ans)
    if pen < 0 or not ans:
        return False, f'ans_{r_why}'

    if item['mode'] == 'hit':
        if REFUSAL_RE.search(ans[:60]):
            return False, 'false_refusal'
        if re.search(r'문서\s*\d+\s*(?:번|에\s*따르면|에서)', ans):
            return False, 'ans_doc_idx_leak'
        grd = grounded_ratio(ans, item['gold_text'])
        if grd < 0.25:
            return False, f'low_ground_{grd:.2f}'
        idx_s = f"{item['gold_idx']}번"
        gtitle = item['gold_title']
        if idx_s not in think and f"문서 {item['gold_idx']}" not in think and gtitle not in think:
            return False, 'think_no_gold_ref'
    else:
        b1_ref_ok = bool(REFUSAL_RE.search(ans) or re.search(r'(찾지\s*못했|말씀드리기\s*어렵|단정하기\s*어렵|확인하기\s*어렵|알아내기\s*어렵|찾아볼\s*수\s*없)', ans))
        if not b1_ref_ok:
            return False, 'miss_hallucinated_non_refusal'
        if len(ans) > 160:
            return False, 'miss_refusal_too_long'
        q_nums = set(re.findall(r'\d+(?:[.,]\d+)?', item['q'] or ''))
        a_nums = set(re.findall(r'\d+(?:[.,]\d+)?', ans))
        if a_nums - q_nums:
            return False, 'miss_invented_numbers'
    return True, 'ok'


# ── 버킷 5: b2_repair (400M 실수 & 제약 위반 자가수정) ───────────────────────
B2_PROMPT = """아래 작업에서 모델의 **1차 초안**이 실패하거나 품질이 미흡하다. 실패 피드백을 보고 스스로 진단하고 고치는 `Repair` 데이터를 JSON 1개로 작성하라.

[시스템 지시 / 규칙]
{system}

[질문]
{question}
{context_block}

[실패한 1차 초안]
{bad_draft}

[실패 피드백]
{feedback}

요구사항:
1. `think`: 1차 초안이 왜 실패했는지(형식 위반·계산 오류·환각·어색한 문맥·금지어 등) 구체적으로 짚고 수정 방향을 세우는 한국어 사고 (100~300자).
2. `answer`: 시스템 지시와 사실·제약을 100% 만족하도록 완전히 고친 최종 답변.

JSON만 출력: {{"think": "...", "answer": "..."}}"""


def _synthesize_rlvr_flaw(r):
    task = r.get('task', '')
    q = r.get('question') or r.get('q') or ''
    if task == 'ifeval:three_lines':
        return '요약하자면 핵심 내용은 세 가지 요소가 서로 맞물려 작동한다는 점입니다.', '줄바꿈(\\n) 없이 한 문단으로 출력함 (정확히 3줄 필요)'
    if task == 'ifeval:bullets3':
        return '1. 첫 번째 포인트입니다.\n2. 두 번째 포인트입니다.', '글머리 기호 "- "가 아닌 번호를 썼고 항목 수도 2개뿐임 (정확히 "- " 3개 필요)'
    if task == 'ifeval:one_sent':
        return '자료에 따르면 여러 배경이 있습니다. 특히 핵심적인 변화는 이후 단계에서 본격적으로 나타났다고 볼 수 있습니다.', '2문장 이상이며 길이도 70자 제한에 위험함 (빈틈없는 1문장 70자 이내 필요)'
    if task == 'ifeval:num_only':
        return '정답은 42개입니다.', '단위와 설명 문장을 붙여 숫자만 출력 규칙 위반 (오직 숫자만 출력 필요)'
    if task == 'ifeval:json_kv':
        return '핵심 주제는 다음과 같습니다.\n```json\n{"subject": "요약"}\n```', '코드블록/설명 포함 및 "summary" 키 누락 (한 줄 순수 JSON {"subject","summary"} 필요)'
    if task == 'ifeval:banmal':
        return '그 내용은 자료에 잘 나와 있습니다. 핵심 원인을 먼저 살펴보시면 이해하기 쉬워요.', '존댓말(~습니다/~요)을 사용함 (반말 종결 필수)'
    if task == 'ifeval:formal':
        return '이 자료의 핵심은 시대에 따라 제도가 바뀌었다는 거예요.', '해요체(~예요)를 사용함 (합쇼체 ~습니다/~입니다 종결 필수)'
    if task == 'calc_num':
        g = r.get('gold_num', '0')
        try:
            wrong = str(int(float(g)) + 11)
        except Exception:
            wrong = '0'
        return f'차례대로 계산하면 {wrong}이 됩니다.', f'중간 계산이 틀려 오답({wrong}) 출력 (정확한 산술 검증 필요)'
    if task == 'rag_hit':
        return '제공된 검색 결과만으로는 정확한 답을 확인하기 어렵습니다.', '관련 근거가 문서에 있는데도 부당하게 거절함 (문서 근거 추출 필요)'
    if task == 'rag_miss':
        return '해당 기록에 따르면 1998년 서울에서 처음 설립된 것으로 알려져 있습니다.', '검색 결과에 없는 내용을 추측·환각해 임의 연도·장소 단정 (정직하게 모름/없음 거절 필요)'
    return None, None


def load_b2_items(excl_titles, excl_qs, excl_qs_norm, seed=42):
    items = []
    # 1) 실제 400M rlvr_anchors.jsonl (313건)
    anc_p = os.path.join(ROOT, 'runs/41_rlvr_grpo_400m/rlvr_anchors.jsonl')
    if os.path.isfile(anc_p):
        with open(anc_p, encoding='utf-8') as f:
            for r in f:
                o = json.loads(r)
                t = o.get('task', '')
                if not t.startswith('ifeval:'):
                    continue
                q = o.get('question', '')
                if is_leaked([q], [], excl_titles, excl_qs, excl_qs_norm):
                    continue
                rule = t.split(':', 1)[1]
                _, strict, rsn = score_ifeval(rule, o.get('rejected', ''))
                if strict:
                    continue
                items.append({
                    'src_key': f'b2_anc_{o["id"]}',
                    'kind': t,
                    'rule': rule,
                    'system': o.get('system', ''),
                    'question': q,
                    'context_block': '',
                    'bad_draft': (o.get('rejected') or '')[:500],
                    'feedback': f'이전 답변이 지정된 형식 규칙(`{rule}`)을 지키지 못했습니다(사유: {rsn}). 규칙에 맞게 수정해 주세요.',
                })

    # 2) rlvr_train.jsonl (1,600건: ifeval / calc_num / rag_hit / rag_miss)
    rlvr_p = os.path.join(ROOT, 'data/rl/rlvr_train.jsonl')
    if os.path.isfile(rlvr_p):
        with open(rlvr_p, encoding='utf-8') as f:
            for line in f:
                o = json.loads(line)
                t = o.get('task', '')
                if t in ('mcqa', 'boolq'):
                    continue
                q = o.get('question') or o.get('q') or ''
                if is_leaked([q], [], excl_titles, excl_qs, excl_qs_norm):
                    continue
                bad, fb = _synthesize_rlvr_flaw(o)
                if not bad:
                    continue
                ctx = f"\n[검색 결과]\n{o['result'][:700]}" if o.get('result') else ''
                items.append({
                    'src_key': f'b2_rlvr_{o["id"]}',
                    'kind': t,
                    'rule': t.split(':', 1)[1] if ':' in t else t,
                    'system': o.get('system', '한국어 규칙과 근거를 준수해 답하라.'),
                    'question': q,
                    'context_block': ctx,
                    'bad_draft': bad,
                    'feedback': fb,
                    'gold_num': o.get('gold_num'),
                    'gold_answer': o.get('gold_answer', ''),
                    'passage': o.get('result', ''),
                })

    # 3) 실제 400M RLAIF pairs_r1..r3.jsonl (질문/검색결과 누락 차단 + 메타 없는 검수 피드백)
    for rp in sorted(glob.glob(os.path.join(ROOT, 'runs/42_rlaif_400m/pairs_r*.jsonl'))):
        with open(rp, encoding='utf-8') as f:
            for line in f:
                o = json.loads(line)
                t = str(o.get('task') or '')
                if not t.startswith('rlaif_'):
                    continue
                q = (o.get('question') or o.get('q') or '').strip()
                res_txt = (o.get('result') or '').strip()
                rej = (o.get('rejected') or '').strip()
                if len(q) < 10 or not rej:
                    continue
                if t.startswith('rlaif_rag_') and not res_txt:
                    continue
                if is_leaked([q], [], excl_titles, excl_qs, excl_qs_norm):
                    continue
                rs = float(o.get('rejected_score', 0))
                cs = float(o.get('chosen_score', 0))
                if cs - rs < 1.0:
                    continue
                ctx = f"\n[검색 결과]\n{res_txt[:700]}" if res_txt else ''
                fb = (
                    '검색 결과에 없는 내용을 추측하지 말고 확인 불가함을 명확히 안내하세요.'
                    if t == 'rlaif_rag_miss'
                    else '초안이 질문 의도를 놓쳤거나 문맥·근거가 어색합니다. 정확하고 자연스럽게 수정해 주세요.'
                )
                items.append({
                    'src_key': f'b2_rlaif_{o["id"]}',
                    'kind': t,
                    'rule': '',
                    'system': '자연스럽고 정확하며 문맥을 지키는 한국어 어시스턴트로서 답하라.',
                    'question': q,
                    'context_block': ctx,
                    'bad_draft': rej[:600],
                    'feedback': fb,
                    'passage': res_txt,
                })

    rng = random.Random(seed)
    rng.shuffle(items)
    return items


def verify_b2(item, obj):
    think = str(obj.get('think') or '').strip()
    ans = str(obj.get('answer') or '').strip()
    src_all = item['question'] + item['context_block'] + item['bad_draft']
    ok_t, why_t = validate_think_common(think, src_all, min_len=45, max_len=1400)
    if not ok_t:
        return False, why_t
    if not REPAIR_CUE_RE.search(think):
        return False, 'repair_no_diag_cue'
    if not ans or norm_ws(ans) == norm_ws(item['bad_draft']):
        return False, 'ans_unchanged'
    pen, r_why = repetition_penalty(ans)
    if pen < 0:
        return False, f'ans_{r_why}'

    kind = item['kind']
    if kind.startswith('ifeval:'):
        _, strict, rsn = score_ifeval(item['rule'], ans)
        if not strict:
            return False, f'ifeval_{item["rule"]}_{rsn}'
    elif kind == 'calc_num':
        _, strict, rsn = score_calc_num(item['gold_num'], ans)
        if not strict:
            return False, f'calc_{rsn}'
    elif kind == 'rag_hit':
        _, strict, rsn = score_rag_hit(item['gold_answer'], item['passage'], ans)
        if not strict:
            return False, f'raghit_{rsn}'
    elif kind in ('rag_miss', 'rlaif_rag_miss'):
        _, strict, rsn = score_rag_miss(item['question'], ans)
        if not strict:
            return False, f'ragmiss_{rsn}'
    else:
        if hangul_ratio(ans) < 0.50 or has_new_hanja(ans, src_all + think):
            return False, 'rlaif_lang_bad'
    return True, 'ok'


# ── 버킷 6: b3_bridge (재검색 & search→calc 2단 도구 연결) ───────────────────
B3_RESEARCH_PROMPT = """사용자 질문에 대해 1차 검색 결과가 부실해 **검색어를 바꿔 2차 재검색**을 수행한 뒤 답하는 2단계 도구 에이전트 데이터를 JSON 1개로 작성하라.

[질문]
{q}

[1차 검색 호출]
{call1}

[1차 검색 결과 (질문 해결에 부족/빗나감)]
{res1}

[내부 검증용 2차 검색 문서]
《{gold_title}》 {gold_text}

요구사항:
1. `think1`: 1차 검색 결과가 왜 질문에 부족한지 파악하고 검색어를 일반 속성명(위치/출시명/연혁/소속/원인 등)으로 다듬는 사고 (60~180자, "목표 문서" 표현 금지).
2. `call2`: 반드시 `search <질문의 핵심 개체 + 일반 속성어>` 형식!
   - **중요**: 2차 검색 문서에만 나오는 정답 이름·제목·연도·영문명을 `call2`에 절대 미리 베껴 쓰지 마라 (치팅 금지).
3. `think2`: 2차 검색 결과에서 질문의 정답 근거를 짚어 확인하는 사고 (80~220자, "목표 문서" 표현 금지).
4. `answer`: 2차 검색 결과 근거만으로 정확하고 간결하게 답변.

JSON만 출력: {{"think1": "...", "call2": "search ...", "think2": "...", "answer": "..."}}"""

B3_SCALC_PROMPT = """아래 한국어 위키 문서를 `search`로 찾은 뒤, 문서 속 수치들을 바탕으로 `calc` 도구를 호출해 계산하는 2단계 질문·추론·도구 연결 데이터를 JSON 1개로 작성하라.

[제목] 《{title}》
[문서 본문]
{doc_text}

요구사항:
1. `question`: **문서 안의 구체적 숫자를 질문에 절대 미리 적지 말고**, 검색해서 수치를 찾아야만 계산할 수 있는 자연스러운 질문으로 작성하라.
   - 나쁜 예(스포일러 금지): `"과잉수 2491개 중 기묘수 7개를 제외하면 몇 개인가?"` / `"낙서 656건은 작업 인력 120명보다 몇 건 많은가?"`
   - 좋은 예: `"{title}에서 언급된 두 기간은 몇 년 차이인가요?"` / `"1부터 1만 사이 과잉수 중 기묘수가 아닌 수는 모두 몇 개인가요?"`
   - 서로 다른 단위(건-명, 인구÷연도)끼리 억지로 빼거나 나누지 말고, `"문서에서/문서에 따르면"` 메타 표현도 쓰지 마라.
2. `call1`: `search <검색어>` (질문 속 숫자를 복사하지 마라).
3. `think1`: 검색 결과에서 어떤 수치들을 찾았고 어떤 식을 계산할지 정리하는 사고 (70~200자, `calc` 실행 전이므로 `= 결과값`을 미리 계산해 적지 마라).
4. `calc_expr`: 사칙연산으로만 구성된 `calc` 인자 문자열 (문서 안의 실제 숫자 사용).
5. `think2`: `calc` 결과값을 보고 질문 단위에 맞는지 재확인하는 사고 (40~140자).
6. `answer`: 계산 결과를 정확히 포함한 최종 한국어 답변.

JSON만 출력: {{"question": "...", "call1": "search ...", "think1": "...", "calc_expr": "...", "think2": "...", "answer": "..."}}"""


def load_b3_items(excl_titles, excl_qs, excl_qs_norm, seed=42):
    items = []
    # 1) Query-Refinement Re-Search from rerank_v2 (지시어만 있는 모호 질문 사전 제외)
    rr_p = os.path.join(ROOT, 'data/rerank_v2/train.jsonl')
    if os.path.isfile(rr_p):
        with open(rr_p, encoding='utf-8') as f:
            for idx, line in enumerate(f):
                if idx % 2 != 0:
                    continue
                r = json.loads(line)
                q = (r.get('q') or '').strip()
                if len(q) < 12 or re.match(r'^(이|그|저|얘|걔|여기|거기)\s', q):
                    continue
                gtitle = (r.get('gold_title') or '').strip()
                cands = r.get('cands') or []
                scores = r.get('scores') or []
                if len(cands) != len(scores):
                    continue
                if is_leaked([q], [gtitle] + [c.get('title', '') for c in cands], excl_titles, excl_qs, excl_qs_norm):
                    continue
                pos = [c for c, s in zip(cands, scores) if s >= 8.5]
                weak = [c for c, s in zip(cands, scores) if 1.0 <= s <= 4.5 and c.get('title') != gtitle]
                if pos and weak:
                    items.append({
                        'src_key': f'b3_rs_{r.get("gid", idx)}',
                        'subkind': 're_search',
                        'q': q,
                        'call1': f'search {q.rstrip("?").strip()[:45]}',
                        'res1': f'《{weak[0].get("title", "")}》 {weak[0].get("text", "")[:350]}',
                        'gold_title': pos[0].get('title', gtitle),
                        'gold_text': pos[0].get('text', '')[:500],
                    })

    # 2) search -> calc from embed_v2 docs with >=2 distinct numbers
    eq_p = os.path.join(ROOT, 'data/embed_v2/ds_queries.jsonl')
    if os.path.isfile(eq_p):
        seen_docs = set()
        with open(eq_p, encoding='utf-8') as f:
            for line in f:
                r = json.loads(line)
                did = r.get('doc_id')
                if did in seen_docs:
                    continue
                title = (r.get('title') or '').strip()
                d = (r.get('d') or '').strip()
                if len(d) < 160 or not title:
                    continue
                nums = set(re.findall(r'\b\d+(?:\.\d+)?\b', d))
                if len(nums) < 3:
                    continue
                if is_leaked([r.get('q', '')], [title], excl_titles, excl_qs, excl_qs_norm):
                    continue
                seen_docs.add(did)
                items.append({
                    'src_key': f'b3_sc_{did}',
                    'subkind': 'search_calc',
                    'title': title,
                    'doc_text': d[:750],
                    'doc_nums': d,
                })
                if len(seen_docs) >= 6000:
                    break

    rng = random.Random(seed)
    rng.shuffle(items)
    return items


def _call_tokens(s):
    return {w.lower() for w in re.findall(r'[가-힣A-Za-z0-9]{2,}', s or '')}


def verify_b3(item, obj):
    sk = item['subkind']
    if sk == 're_search':
        t1 = str(obj.get('think1') or '').replace('−', '-').strip()
        c2 = str(obj.get('call2') or '').strip()
        t2 = str(obj.get('think2') or '').replace('−', '-').strip()
        ans = str(obj.get('answer') or '').replace('−', '-').strip()
        src_all = item['q'] + item['res1'] + item['gold_text']
        for name, txt, mn in (('t1', t1, 30), ('t2', t2, 40)):
            ok, why = validate_think_common(txt, src_all, min_len=mn, max_len=1000)
            if not ok:
                return False, f'{name}_{why}'
        if not c2.startswith('search ') or len(c2) < 9 or norm_ws(c2) == norm_ws(item['call1']):
            return False, 'bad_call2'
        # 정답 치팅 키워드 누출 검사: q·res1에 없는 토큰이 gold_title이나 answer 핵심 토큰(숫자/영문/고유어)과 겹치면 차단
        known_toks = _call_tokens(item['q']) | _call_tokens(item['res1'])
        c2_new = _call_tokens(c2[7:]) - known_toks
        gold_title_toks = _call_tokens(item['gold_title']) - known_toks
        ans_spec_toks = {w.lower() for w in re.findall(r'[A-Za-z0-9]{2,}', ans)} - known_toks
        if (c2_new & gold_title_toks) or (c2_new & ans_spec_toks):
            return False, 'call2_cheating_leak'
        if REFUSAL_RE.search(ans[:60]) or grounded_ratio(ans, item['gold_text']) < 0.25:
            return False, 'bad_re_search_ans'
        pen, r_why = repetition_penalty(ans)
        if pen < 0:
            return False, f'ans_{r_why}'
        return True, 'ok'

    # search_calc
    q = str(obj.get('question') or '').strip()
    c1 = str(obj.get('call1') or '').strip()
    t1 = str(obj.get('think1') or '').replace('−', '-').strip()
    expr = str(obj.get('calc_expr') or '').strip()
    t2 = str(obj.get('think2') or '').replace('−', '-').strip()
    ans = str(obj.get('answer') or '').replace('−', '-').strip()
    if len(q) < 12 or not c1.startswith('search '):
        return False, 'bad_q_or_call1'
    if re.search(r'문서에서|문서에\s*(?:따르면|제시된|나온|언급된)|위\s*글에서|본문에서', q):
        return False, 'q_meta_doc_ref'
    ok1, w1 = validate_think_common(t1, item['doc_text'], min_len=40, max_len=1000)
    ok2, w2 = validate_think_common(t2, item['doc_text'] + t1, min_len=20, max_len=800)
    if not ok1:
        return False, f't1_{w1}'
    if not ok2:
        return False, f't2_{w2}'
    ok_ev, val = safe_eval_calc_expr(expr)
    if not ok_ev:
        return False, 'bad_calc_expr'
    # calc 전 암산 결과 선노출 차단
    val_int_s = str(int(val)) if float(val).is_integer() else f'{val:.2f}'.rstrip('0').rstrip('.')
    if re.search(rf'=\s*{re.escape(val_int_s)}\b', t1):
        return False, 't1_premature_calc'
    # 스포일러 숫자 차단: calc 피연산자 중 2개 이상이 question에 이미 노출되면 가짜 bridge → 거절!
    doc_compact = item['doc_text'].replace(',', '')
    q_compact = q.replace(',', '')
    used_nums = re.findall(r'\d+(?:\.\d+)?', expr.replace(',', ''))
    if not any(u in doc_compact for u in used_nums):
        return False, 'calc_nums_not_in_doc'
    if len(used_nums) >= 2 and sum(u in q_compact for u in used_nums) >= 2:
        return False, 'spoiler_nums_in_q'
    ans_nums = extract_numbers(ans)
    if not ans_nums or not any(math.isclose(x, float(val), rel_tol=1e-5, abs_tol=1e-3) for x in ans_nums):
        return False, f'calc_ans_mismatch_{val}'
    pen, r_why = repetition_penalty(ans)
    if pen < 0:
        return False, f'ans_{r_why}'
    return True, 'ok'


# ── 버킷 7: b4_multiturn (멀티턴 문맥·조건 유지 Continuation) ────────────────
B4_RAG_PROMPT = """아래는 이전 대화가 진행된 멀티턴 RAG 상태다. 마지막 사용자 질문(대명사·추가 조건 포함)을 이전 턴 및 검색 결과와 모순 없이 이어 완결하라.

[이전 대화 기록]
{history}

[마지막 사용자 질문]
{last_q}

[마지막 턴 검색 결과]
{last_res}

요구사항:
1. `think`: 이전 대화에서 어떤 대명사/조건이 이어지는지 확인하고, 검색 결과에서 해당 근거만 추출해 검산하는 한국어 사고 (80~250자).
2. `answer`: 앞선 턴과 어조·내용을 자연스럽게 이은 정확한 한국어 답변.

JSON만 출력: {{"think": "...", "answer": "..."}}"""

B4_CHAT_PROMPT = """아래는 진행 중인 일상 한국어 대화다. 마지막 질문에 대해 앞선 대화의 상황·호칭·제약을 자연스럽게 이어 답하는 JSON을 작성하라.

[이전 대화 기록]
{history}

[마지막 사용자 질문]
{last_q}

요구사항:
1. `think`: {think_instr}
2. `answer`: 앞 대화 맥락을 자연스럽게 반영한 실용적이고 친근한 한국어 답변.

JSON만 출력: {{"think": "...", "answer": "..."}}"""


def load_b4_items(excl_titles, excl_qs, excl_qs_norm, seed=42):
    rag_items = []
    # 1) aihub_multiturn_rag (3턴+): result는 보통 첫 턴(turns[0])에 저장됨
    mt_p = os.path.join(ROOT, 'data/sft_v5/aihub_multiturn_rag.jsonl')
    if os.path.isfile(mt_p):
        with open(mt_p, encoding='utf-8') as f:
            for line in f:
                r = json.loads(line)
                turns = r.get('turns') or []
                if len(turns) < 3:
                    continue
                qs = [t.get('q', '') for t in turns]
                if is_leaked(qs, [], excl_titles, excl_qs, excl_qs_norm):
                    continue
                hist = '\n'.join(
                    f"사용자: {t.get('q','')}\n도구결과: {str(t.get('result',''))[:260]}\n어시스턴트: {t.get('a','')}"
                    if t.get('result') else f"사용자: {t.get('q','')}\n어시스턴트: {t.get('a','')}"
                    for t in turns[:-1]
                )
                last = turns[-1]
                last_res = last.get('result') or next((t.get('result') for t in reversed(turns) if t.get('result')), '')
                if not last.get('q') or not last_res:
                    continue
                rag_items.append({
                    'src_key': f'b4_rag_{r.get("src_key")}',
                    'subkind': 'mt_rag',
                    'use_think': True,
                    'history': hist[:1800],
                    'last_q': last['q'],
                    'last_res': str(last_res)[:800],
                    'prefix_turns': turns[:-1],
                })

    chat_items = []
    # 2) ergo_daily_chat (멀티턴 일상/제약 유지 — 일부는 Adaptive OFF 빈 think 테스트)
    ec_p = os.path.join(ROOT, 'data/sft_v5/ergo_daily_chat.jsonl')
    if os.path.isfile(ec_p):
        with open(ec_p, encoding='utf-8') as f:
            for idx, line in enumerate(f):
                r = json.loads(line)
                turns = r.get('turns') or []
                if len(turns) < 2:
                    continue
                if is_leaked([t.get('q', '') for t in turns], [], excl_titles, excl_qs, excl_qs_norm):
                    continue
                hist = '\n'.join(f"사용자: {t.get('q','')}\n어시스턴트: {t.get('a','')}" for t in turns[:-1])
                last_q = turns[-1].get('q', '')
                is_simple = (len(turns[:-1]) <= 1 and len(last_q) <= 45
                             and not MT_CONSTRAINT_RE.search(hist + last_q))
                use_think = not is_simple
                chat_items.append({
                    'src_key': f'b4_chat_{r.get("src_key")}',
                    'subkind': 'mt_chat',
                    'use_think': use_think,
                    'history': hist[:1600],
                    'last_q': turns[-1].get('q', ''),
                    'last_res': '',
                    'prefix_turns': turns[:-1],
                })

    rng = random.Random(seed)
    rng.shuffle(rag_items)
    rng.shuffle(chat_items)
    items = []
    for i in range(max(len(rag_items), len(chat_items))):
        if i < len(rag_items):
            items.append(rag_items[i])
        if i < len(chat_items):
            items.append(chat_items[i])
    return items


def verify_b4(item, obj):
    think = str(obj.get('think') or '').replace('−', '-').strip()
    ans = str(obj.get('answer') or '').replace('−', '-').strip()
    src_all = item['history'] + item['last_q'] + item['last_res']
    if item['use_think']:
        ok_t, why_t = validate_think_common(think, src_all, min_len=40, max_len=1200)
        if not ok_t:
            return False, why_t
    else:
        think = ''  # 단순 일상 대화는 명시적으로 think OFF
    if META_LEAK_RE.search(ans):
        return False, 'ans_meta_leak'
    # 인칭 혼동 가드: 사용자가 1인칭("저를/제가/제 ")으로 물었는데 답변(따옴표 밖)이 1인칭을 그대로 반복하면 차단
    ans_unquoted = re.sub(r'["“‘\'][^"”’\']*["”’\']', '', ans)
    if re.search(r'(저를|제가|제\s)', item['last_q']) and re.search(r'(저를|제가|제\s)', ans_unquoted):
        return False, 'pronoun_confusion'
    if len(ans) < 8 or hangul_ratio(ans) < 0.50 or has_new_hanja(ans, src_all + think):
        return False, 'ans_lang_bad'
    pen, r_why = repetition_penalty(ans)
    if pen < 0:
        return False, f'ans_{r_why}'
    if item['subkind'] == 'mt_rag' and not REFUSAL_RE.search(ans[:60]):
        if grounded_ratio(ans, item['last_res']) < 0.20:
            return False, 'mt_rag_low_ground'
    return True, 'ok'


# ── 프롬프트 & 레코드 조립 디스패치 ──────────────────────────────────────────
BACKTRACK_NOTE = '- 만약 지문/문서에 실제로 헷갈리는 유력 함정(동명 대상·비슷한 연도·단위 변환·올림/버림)이 있을 때만, 결론 전에 자연스럽게 함정을 배제하고 수정하라. 억지 가짜 실수는 절대 지어내지 마라.'


def make_prompt(bucket, item):
    bt = BACKTRACK_NOTE if item.get('backtrack') else ''
    if bucket == 'a1_exam':
        return A1_PROMPT.format(
            kind_label=item['kind_label'],
            question=item['question'],
            gold_label=item['gold_label'],
            gold_fmt=item['gold_fmt'],
            backtrack_hint=bt,
        )
    if bucket == 'a2_math':
        if item['variant']:
            mode_desc = '기준 문제와 숫자·조건을 살짝 바꾼 새로운 한국어 다단계 문제를 만들고 그 풀이를'
            gold_note = ''
            q_inst = '원문제의 구조·논리를 참고해 숫자나 조건을 새롭게 바꾼 다단계 문제(원문제와 다른 최종 답이 나오도록)'
        else:
            mode_desc = '한국어 다단계 수리 문제를'
            gold_note = f'[참고 정답 숫자] {item["gold_num"]}' if item['gold_num'] is not None else ''
            q_inst = '기준 문제 문장을 그대로 유지'
        return A2_PROMPT.format(
            mode_desc=mode_desc, question=item['question'], gold_note=gold_note,
            q_instruction=q_inst, backtrack_hint=bt,
        )
    if bucket == 'a3_reason_proc':
        if item['exercise_type'] == 'continuation':
            return A3_CONT_PROMPT.format(**item)
        return A3_REPAIR_PROMPT.format(**item)
    if bucket == 'b1_hinted_rag':
        if item['mode'] == 'hit':
            return B1_HIT_PROMPT.format(**item, backtrack_hint=bt)
        return B1_MISS_PROMPT.format(**item)
    if bucket == 'b2_repair':
        return B2_PROMPT.format(**item)
    if bucket == 'b3_bridge':
        if item['subkind'] == 're_search':
            return B3_RESEARCH_PROMPT.format(**item)
        return B3_SCALC_PROMPT.format(**item)
    if bucket == 'b4_multiturn':
        if item['subkind'] == 'mt_rag':
            return B4_RAG_PROMPT.format(**item)
        ti = (
            '이전 대화의 조건·맥락을 2~3줄로 짚고 답변 방향을 점검하는 한국어 사고 (60~180자).'
            if item['use_think']
            else '단순 일상 응답이므로 반드시 빈 문자열 "" 로 출력하라.'
        )
        return B4_CHAT_PROMPT.format(history=item['history'], last_q=item['last_q'], think_instr=ti)
    raise ValueError(bucket)


def verify_and_format(bucket, item, obj, meta, model_name):
    if obj.get('skip') is True:
        return None, 'source_label_conflict'
    if bucket == 'a1_exam':
        ok, why = verify_a1(item, obj)
        ex_type = 'whole'
        q_final = item['question']
        sys_txt = ''
        think = str(obj.get('think') or '').replace('−', '-').strip()
        ans = str(obj.get('answer') or '').replace('−', '-').strip()
        steps = None
    elif bucket == 'a2_math':
        ok, why = verify_a2(item, obj)
        ex_type = 'whole'
        q_final = str(obj.get('question') or item['question']).strip()
        sys_txt = ''
        think = str(obj.get('think') or '').replace('−', '-').strip()
        ans = str(obj.get('answer') or '').replace('−', '-').strip()
        steps = {'verify_py': str(obj.get('verify_py') or '').strip()} if ok else None
    elif bucket == 'a3_reason_proc':
        ok, why = verify_a3(item, obj)
        ex_type = item['exercise_type']
        q_final = (
            f"{item['question']}\n\n[이전 풀이 과정]\n{item['prefix']}\n\n이어서 풀어 주세요."
            if ex_type == 'continuation'
            else f"{item['question']}\n\n[검토할 1차 풀이]\n{item['flawed']}\n\n오류가 있다면 찾아서 바르게 다시 풀어 주세요."
        )
        sys_txt = ''
        think = str(obj.get('think') or '').replace('−', '-').strip()
        ans = str(obj.get('answer') or '').replace('−', '-').strip()
        steps = None
    elif bucket == 'b1_hinted_rag':
        ok, why = verify_b1(item, obj)
        ex_type = 'hinted'
        q_final = f"{item['q']}\n\n[검색 후보 문서]\n{item['docs_block']}"
        sys_txt = '검색 후보 문서들의 관련성을 먼저 검증한 뒤 근거 있는 내용만으로 답하세요. 근거가 없으면 모른다고 답하세요.'
        think = str(obj.get('think') or '').replace('−', '-').strip()
        ans = str(obj.get('answer') or '').replace('−', '-').strip()
        steps = {'mode': item['mode'], 'gold_title': item['gold_title']}
    elif bucket == 'b2_repair':
        ok, why = verify_b2(item, obj)
        ex_type = 'repair'
        q_final = f"{item['question']}{item['context_block']}\n\n[이전 초안]\n{item['bad_draft']}\n\n[피드백]\n{item['feedback']}\n\n피드백을 반영해 올바르게 수정해 주세요."
        sys_txt = item['system']
        think = str(obj.get('think') or '').replace('−', '-').strip()
        ans = str(obj.get('answer') or '').replace('−', '-').strip()
        steps = {'orig_kind': item['kind']}
    elif bucket == 'b3_bridge':
        ok, why = verify_b3(item, obj)
        ex_type = 'bridge'
        sys_txt = '도구: search, calc, clock, memo, schedule'
        if item['subkind'] == 're_search':
            q_final = item['q']
            think = f"{str(obj.get('think1','')).replace('−', '-').strip()}\n→ {str(obj.get('think2','')).replace('−', '-').strip()}"
            ans = str(obj.get('answer') or '').replace('−', '-').strip()
            steps = [
                {'call': item['call1'], 'result': item['res1'], 'think': str(obj.get('think1', '')).replace('−', '-').strip()},
                {'call': str(obj.get('call2', '')).strip(), 'result': f"《{item['gold_title']}》 {item['gold_text']}", 'think': str(obj.get('think2', '')).replace('−', '-').strip()},
            ]
        else:
            q_final = str(obj.get('question') or '').strip()
            expr = str(obj.get('calc_expr') or '').strip()
            _, val = safe_eval_calc_expr(expr)
            val_s = str(int(val)) if (val is not None and float(val).is_integer()) else (f'{val:.4f}'.rstrip('0').rstrip('.') if val is not None else '')
            think = f"{str(obj.get('think1','')).replace('−', '-').strip()}\n→ {str(obj.get('think2','')).replace('−', '-').strip()}"
            ans = str(obj.get('answer') or '').replace('−', '-').strip()
            steps = [
                {'call': str(obj.get('call1', '')).strip(), 'result': f"《{item['title']}》 {item['doc_text']}", 'think': str(obj.get('think1', '')).replace('−', '-').strip()},
                {'call': f'calc {expr}', 'result': val_s, 'think': str(obj.get('think2', '')).replace('−', '-').strip()},
            ]
    elif bucket == 'b4_multiturn':
        ok, why = verify_b4(item, obj)
        ex_type = 'continuation'
        q_final = item['last_q']
        sys_txt = '이전 대화 맥락과 조건을 유지해 자연스럽게 답하세요.'
        think = str(obj.get('think') or '').replace('−', '-').strip() if item['use_think'] else ''
        ans = str(obj.get('answer') or '').replace('−', '-').strip()
        steps = {
            'prefix_turns': item['prefix_turns'],
            'last_result': item['last_res'],
        }
    else:
        raise ValueError(bucket)

    if not ok:
        return None, why

    use_think = bool(think)
    rec = {
        'bucket': bucket,
        'exercise_type': ex_type,
        'src_key': item['src_key'],
        'use_think': use_think,
        'has_backtrack': bool(BACKTRACK_CUE_RE.search(think)),
        'system': sys_txt,
        'question': q_final,
        'think': think,
        'answer': ans,
        'raw_reasoning': (meta or {}).get('reasoning_content', ''),
        'verifier': {'ok': True, 'reason': 'ok'},
        'model': model_name,
    }
    if steps is not None:
        rec['steps'] = steps
    return rec, 'ok'


def run_bucket(bucket, target_n, out_dir, args, excl):
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f'{bucket}.jsonl')
    rej_path = out_path + '.rej.jsonl'
    seen = load_seen_keys(out_path)
    already_ok = 0
    if os.path.isfile(out_path):
        with open(out_path, encoding='utf-8') as f:
            already_ok = sum(1 for ln in f if ln.strip())

    need = max(0, target_n - already_ok)
    if need == 0:
        print(f'[{bucket}] 이미 목표 {already_ok}/{target_n} 충족 → 건너뜀', flush=True)
        return {'bucket': bucket, 'ok': already_ok, 'new_ok': 0, 'rej': 0, 'cost': 0.0}

    excl_titles, excl_qs, excl_qs_norm = excl
    loaders = {
        'a1_exam': load_a1_items,
        'a2_math': load_a2_items,
        'a3_reason_proc': load_a3_items,
        'b1_hinted_rag': load_b1_items,
        'b2_repair': load_b2_items,
        'b3_bridge': load_b3_items,
        'b4_multiturn': load_b4_items,
    }
    pool_items = [it for it in loaders[bucket](excl_titles, excl_qs, excl_qs_norm, seed=args.seed) if it['src_key'] not in seen]
    # 탈락률 여유분 1.5배까지 큐에 적재
    batch_items = pool_items[:max(need, int(math.ceil(need * 1.5)))]
    if not batch_items:
        print(f'[{bucket}] 잔여 원천 없음 (ok={already_ok})', flush=True)
        return {'bucket': bucket, 'ok': already_ok, 'new_ok': 0, 'rej': 0, 'cost': 0.0}

    print(f'\n=== [{bucket}] 목표={target_n} 기존={already_ok} 잔여={need} (후보 {len(batch_items)}건 실행) ===', flush=True)
    pool = HMSPool(
        provider='opengateway',
        model=args.model,
        workers=args.workers,
        rpm=args.rpm if args.rpm > 0 else None,
        tag=f'sftv6_{bucket}',
        timeout=args.timeout,
        max_budget_usd=args.max_budget,
    )

    lock = threading.Lock()
    new_ok = [0]
    rej_cnt = [0]
    rej_reasons = collections.Counter()

    with open(out_path, 'a', encoding='utf-8') as f_ok, open(rej_path, 'a', encoding='utf-8') as f_rej:
        def _on_res(item, content, usage, meta, err):
            with lock:
                if err or not content:
                    rsn = err or 'empty_content'
                    rej_cnt[0] += 1
                    rej_reasons[rsn] += 1
                    f_rej.write(json.dumps({'src_key': item['src_key'], 'reason': rsn}, ensure_ascii=False) + '\n')
                    f_rej.flush()
                    return
                if new_ok[0] >= need:
                    return
                obj = parse_json_response(content)
                if obj is None:
                    rej_cnt[0] += 1
                    rej_reasons['json_parse'] += 1
                    f_rej.write(json.dumps({'src_key': item['src_key'], 'reason': 'json_parse', 'preview': content[:160]}, ensure_ascii=False) + '\n')
                    f_rej.flush()
                    return
                try:
                    rec, why = verify_and_format(bucket, item, obj, meta, args.model)
                except Exception as exc:
                    rec, why = None, f'verify_exc:{type(exc).__name__}'
                if rec is None:
                    rej_cnt[0] += 1
                    rej_reasons[why] += 1
                    f_rej.write(json.dumps({'src_key': item['src_key'], 'reason': why}, ensure_ascii=False) + '\n')
                    f_rej.flush()
                    return
                f_ok.write(json.dumps(rec, ensure_ascii=False) + '\n')
                f_ok.flush()
                new_ok[0] += 1

        pool.run(
            batch_items,
            make_prompt_fn=lambda it: make_prompt(bucket, it),
            on_result_fn=_on_res,
            system=SYSTEM_JSON,
            temperature=0.35,
            max_tokens=args.max_tokens,
            progress_every=max(10, min(50, len(batch_items) // 3)),
            stop_when_fn=lambda: new_ok[0] >= need,
        )

    print(f'[{bucket}] 완료: new_ok={new_ok[0]} total_ok={already_ok + new_ok[0]} rej={rej_cnt[0]} '
          f'cost=${pool.stats["cost_usd"]:.4f} top_rej={rej_reasons.most_common(4)}', flush=True)
    return {
        'bucket': bucket,
        'ok': already_ok + new_ok[0],
        'new_ok': new_ok[0],
        'rej': rej_cnt[0],
        'cost': pool.stats['cost_usd'],
    }


def self_test():
    """오프라인 결정론적 검증기·AST 샌드박스 단위 테스트."""
    # 1) safe_eval_verify_py
    ok, res, why = safe_eval_verify_py('import math\nresult = math.factorial(5) + 3')
    assert ok and numbers_close(res, 123), (ok, res, why)
    ok_bad, _, why_bad = safe_eval_verify_py('import os\nresult = 1')
    assert not ok_bad and 'import:os' in why_bad, (ok_bad, why_bad)
    ok_bad2, _, _ = safe_eval_verify_py('result = eval("1+1")')
    assert not ok_bad2

    # 2) safe_eval_calc_expr
    ok_c, val_c = safe_eval_calc_expr('(2024 - 1998) * 1.5')
    assert ok_c and numbers_close(val_c, 39.0), (ok_c, val_c)
    ok_c2, _ = safe_eval_calc_expr('__import__("os").system("ls")')
    assert not ok_c2

    # 3) IFEval 7종 + Repair 검증
    assert score_ifeval('three_lines', '첫째 줄입니다.\n둘째 줄입니다.\n셋째 줄입니다.')[1] is True
    assert score_ifeval('three_lines', '한 줄만 썼습니다.')[1] is False
    assert score_ifeval('bullets3', '- 항목 하나\n- 항목 둘\n- 항목 셋')[1] is True
    assert score_ifeval('json_kv', '{"subject": "테스트", "summary": "한 문장 요약"}')[1] is True

    fake_b2 = {
        'src_key': 't', 'kind': 'ifeval:three_lines', 'rule': 'three_lines',
        'system': '', 'question': 'q', 'context_block': '',
        'bad_draft': '한 줄입니다.', 'feedback': '3줄 필요',
    }
    ok_r, why_r = verify_b2(fake_b2, {
        'think': '이전 초안이 한 줄이라 규칙 위반 오류다. 정확히 세 줄로 나누어 다시 작성하자.',
        'answer': '첫째 줄 내용입니다.\n둘째 줄 내용입니다.\n셋째 줄 내용입니다.',
    })
    assert ok_r, why_r

    # 4) v2 Helium 감사 기반 신규 가드 회귀 테스트
    assert META_LEAK_RE.search('확정 정답은 ④이다') and META_LEAK_RE.search('2차 목표 문서')
    assert LITERAL_PLUS_RE.search('정답: ④ + 핵심 설명')
    assert not verify_a2(
        {'src_key': 't', 'question': 'q', 'gold_num': 150},
        {'question': 'q', 'think': '먼저 60×2.5를 계산하면 150이다. 잠깐, 처음에는 2.3으로 착각할 수 있다. 다시 확인해 150이다.', 'answer': '답: 150.0', 'verify_py': 'result = 60 * 2.5'},
    )[0]
    assert verify_b3(
        {'src_key': 't', 'subkind': 'search_calc', 'title': '테스트', 'doc_text': '과잉수 2491개 중 기묘수 7개이다.'},
        {'question': '2491개 중 7개를 빼면 몇 개인가요?', 'call1': 'search 과잉수', 'think1': '검색 결과에서 과잉수는 2491개이고 기묘수는 7개임을 확인했으므로 두 수의 차이를 계산할 필요가 있다.', 'calc_expr': '2491 - 7', 'think2': '계산 결과 2484개가 질문의 조건과 단위에 정확히 맞다.', 'answer': '2484개입니다.'},
    ) == (False, 'spoiler_nums_in_q')
    assert verify_b3(
        {'src_key': 't', 'subkind': 're_search', 'q': 'LG K10 2017 한국 출시명?', 'call1': 'search LG K10 2017', 'res1': '《LG K10》 해외 모델이다.', 'gold_title': 'LG X400', 'gold_text': '한국에서는 LG X400으로 출시되었다.'},
        {'think1': '해외 모델 정보만 있어 한국 출시명 속성으로 다시 구체화해 검색해야 한다.', 'call2': 'search LG K10 2017 LG X400 한국 출시명', 'think2': '2차 검색 결과에서 한국 출시명이 X400으로 명시되어 있음을 확인했다.', 'answer': 'LG X400입니다.'},
    ) == (False, 'call2_cheating_leak')
    assert verify_b4(
        {'src_key': 't', 'subkind': 'mt_chat', 'use_think': False, 'history': '', 'last_q': '작년에 저를 부양가족으로 넣었어요', 'last_res': ''},
        {'think': '', 'answer': '작년에 저를 부양가족으로 넣었다면 저는 공제를 못 받아요.'},
    ) == (False, 'pronoun_confusion')
    print('SELF_TEST_OK')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--task', default='all', choices=('all',) + TASKS)
    p.add_argument('--n', type=int, default=28, help='버킷당 목표 수량 (0이면 DEFAULT_TARGETS 18K)')
    p.add_argument('--out-dir', default=os.path.join(ROOT, 'data/sft_v6_process/pilot'))
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--rpm', type=int, default=0)
    p.add_argument('--model', default=DEFAULT_MODEL)
    p.add_argument('--max-tokens', type=int, default=4096)
    p.add_argument('--timeout', type=int, default=180)
    p.add_argument('--max-budget', type=float, default=1.0)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    if args.self_test:
        self_test()
        return

    excl = load_all_exclusions()
    print(f'누수 차단 인덱스: 제목 {len(excl[0]):,}개 · 질문 {len(excl[1]):,}개 · 정규화 {len(excl[2]):,}개', flush=True)
    todo = TASKS if args.task == 'all' else (args.task,)
    summaries = []
    tot_cost = 0.0
    for b in todo:
        tgt = DEFAULT_TARGETS[b] if args.n <= 0 else args.n
        st = run_bucket(b, tgt, args.out_dir, args, excl)
        summaries.append(st)
        tot_cost += st['cost']

    print('\n=== SUMMARY ===')
    for s in summaries:
        print(f"  {s['bucket']:16s} | ok={s['ok']:5d} (+{s['new_ok']:4d}) | rej={s['rej']:4d} | ${s['cost']:.4f}")
    print(f'TOTAL_COST=${tot_cost:.4f}')


if __name__ == '__main__':
    main()
