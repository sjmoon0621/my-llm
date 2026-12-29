"""공개 영문 추론 원천 4종 → 한국어 Cooldown 논리·추론 코퍼스 생성기 (Amazon Ergo 99%).

    # 60건 파일럿 (트랙당 15건, 예산 상한 $0.05)
    .venv/bin/python -u src/distill/make_cooldown_reason_ergo.py \
        --out-dir data/midtrain_ko_reason/pilot --per-track 15 --workers 4 --max-budget-usd 0.05

    # 본 실행 예시 (트랙별 건수 직접 지정, --resume으로 안전 재개)
    .venv/bin/python -u src/distill/make_cooldown_reason_ergo.py \
        --out-dir data/midtrain_ko_reason/full \
        --track-counts t1_stem=38000,t2_math=26000,t3_code=15000,t4_logic=6500 \
        --workers 8 --max-budget-usd 2.75 --resume

설계 원칙:
  1. Ergo에게 어려운 문제를 새로 풀게 하지 않고, 이미 검증된 영문 풀이·코드·라벨을
     자연스러운 한국어 교과서·해설지 `~다`체 문서로 재구성한다.
  2. bpe_v6_32k 토크나이저 최적화(평문 수식 통일):
     - 유니코드 위·아래첨자(⁰~⁹, ₀~₉) → `n^2`, `10^22`, `CBr4`, `H2O`
     - 3바이트 폴백 기호(≠, ∑, ∫) 및 복잡한 LaTeX($$, \\frac, \\text, \\[ \\], \\( \\)) 금지
     - 평문 기호(`<=`, `>=`, `!=`, `≈`, `×`, `(a+b)/c`) 사용
  3. 결정론적 검증으로 오류·누락·LaTeX 잔재·코드 문법 오류·라벨 불일치를 `.rej.jsonl`로 분리한다.
  4. 공개 라이선스 원천만 사용한다 (Apache-2.0, CC-BY-4.0, ODC-BY, CC).
"""
import argparse
import ast
import collections
import json
import os
import random
import re
import sys
import threading
import time

import certifi

os.environ.setdefault('SSL_CERT_FILE', certifi.where())

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'src', 'distill'))

from bpe import BPE  # noqa: E402
from ergo_common import CLICHE_RE, DEFAULT_MODEL  # noqa: E402
from hms_pool import HMSPool  # noqa: E402

TOKENIZER_PATH = os.path.join(ROOT, 'data', 'tokenizer', 'bpe_v6_32k.json')
SPECIAL_TAG_RE = re.compile(r'<\|[a-zA-Z_]+\|>')
CODE_FENCE_RE = re.compile(r'(```[\w+-]*\n.*?```)', re.S)
PY_BLOCK_RE = re.compile(r'```(?:python|py)\s*\n(.*?)```', re.S | re.I)
HANGUL_RE = re.compile(r'[가-힣]')
FOREIGN_RE = re.compile(r'[\u4e00-\u9fff\u3040-\u30ff\u0400-\u04ff]')
SOURCE_ECHO_RE = re.compile(r'\[원문\s*(?:질문|풀이|문제|과제|해답|전제|명제|정답)|<source_')
BAD_LATEX_RE = re.compile(r'\\frac\{|\\text\{|\$\$|\\\[|\\\]')
BAD_FALLBACK_RE = re.compile(r'[∑∫]')
SIMPLE_FRAC_RE = re.compile(r'\\d?frac\{([^{}]+)\}\{([^{}]+)\}')
SIMPLE_SQRT_RE = re.compile(r'\\sqrt\{([^{}]+)\}')
UNIT_TAIL_RE = re.compile(r'(?<=[\d)π])\s*(?:cm\^3|cm\^2|cm|m|kg|g|mol|개|명|원|도|%|시간|분|초)$')

SUP_MAP = str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹', '0123456789')
SUB_MAP = str.maketrans('₀₁₂₃₄₅₆₇₈₉', '0123456789')
SUP_RUN_RE = re.compile(r'[⁰¹²³⁴⁵⁶⁷⁸⁹]+')
SUB_RUN_RE = re.compile(r'[₀₁₂₃₄₅₆₇₈₉]+')

SYSTEM_PROMPT = (
    '너는 한국어 교과서 및 해설지를 집필하는 편집자다. '
    '주어진 영문 문제·풀이·코드·논리 자료의 사실과 결론을 100% 보존해 자연스러운 한국어 `~다`체 학습 문서로 재구성한다. '
    '채팅 말투나 상투어("물론입니다", "도움이 되셨길"), 특수 태그(<|...|>)는 절대 쓰지 않는다. '
    '한자·일본어 가나를 절대 쓰지 않는다. 입력으로 주어진 영문 원문이나 <source...> 태그는 출력에 절대 복사하지 않는다. '
    '수식은 반드시 평문 표기만 사용한다: 거듭제곱은 `n^2`, `10^22`, 화학식 첨자는 `CBr4`, `H2O`, '
    '분수는 `(a+b)/c`, 부등호·기호는 `<=`, `>=`, `!=`, `≈`, `×`를 쓴다. '
    '유니코드 위·아래첨자(⁰~⁹, ₀~₉), `≠`, `∑`, `∫`, 그리고 LaTeX(`$$`, `\\frac`, `\\text`, `\\[ \\]`, `\\( \\)`)는 절대 쓰지 않는다.'
)


def parse_track_counts(spec, per_track):
    tracks = ['t1_stem', 't2_math', 't3_code', 't4_logic']
    if not spec:
        return {t: per_track for t in tracks}
    out = {t: 0 for t in tracks}
    for part in spec.split(','):
        part = part.strip()
        if not part:
            continue
        k, v = part.split('=', 1)
        k = k.strip()
        if k not in out:
            raise ValueError(f'알 수 없는 트랙: {k}')
        out[k] = max(0, int(v))
    return out


def load_seen_ids(out_dir, track):
    seen = set()
    for suf in ('.jsonl', '.rej.jsonl'):
        p = os.path.join(out_dir, f'{track}{suf}')
        if not os.path.isfile(p):
            continue
        with open(p, encoding='utf-8') as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    sid = json.loads(s).get('src_id')
                    if sid:
                        seen.add(sid)
                except Exception:
                    continue
    return seen


def collect_items_for_track(track, need_n, seen_ids, seed=42):
    if need_n <= 0:
        return []
    from datasets import load_dataset

    items = []
    if track == 't1_stem':
        ds = load_dataset('TIGER-Lab/WebInstructSub', split='train', streaming=True)
        for idx, row in enumerate(ds):
            q = (row.get('question') or '').strip()
            a = (row.get('answer') or '').strip()
            if not (30 <= len(q) <= 800 and 120 <= len(a) <= 3000):
                continue
            sid = f"t1_{row.get('index', idx)}"
            if sid in seen_ids:
                continue
            items.append({
                'track': track,
                'src_id': sid,
                'source': f"WebInstructSub:{row.get('source', '')}",
                'question': q,
                'answer': a,
            })
            if len(items) >= need_n:
                break

    elif track == 't2_math':
        ds = load_dataset('nvidia/OpenMathInstruct-2', split='train_1M', streaming=True)
        for idx, row in enumerate(ds):
            prob = (row.get('problem') or '').strip()
            sol = (row.get('generated_solution') or '').strip()
            exp = str(row.get('expected_answer') or '').strip()
            if not (25 <= len(prob) <= 1000 and 100 <= len(sol) <= 3000):
                continue
            if not exp or len(exp) > 40 or '\n' in exp:
                continue
            sid = f't2_{idx}'
            if sid in seen_ids:
                continue
            items.append({
                'track': track,
                'src_id': sid,
                'source': f"OpenMathInstruct-2:{row.get('problem_source', '')}",
                'problem': prob,
                'solution': sol,
                'expected_answer': exp,
            })
            if len(items) >= need_n:
                break

    elif track == 't3_code':
        ds = load_dataset('bigcode/self-oss-instruct-sc2-exec-filter-50k', split='train', streaming=True)
        for idx, row in enumerate(ds):
            inst = (row.get('instruction') or '').strip()
            resp = (row.get('response') or '').strip()
            if not (30 <= len(inst) <= 1000 and 150 <= len(resp) <= 3500):
                continue
            blocks = PY_BLOCK_RE.findall(resp)
            if not blocks:
                continue
            try:
                for b in blocks:
                    ast.parse(b)
            except SyntaxError:
                continue
            sid = f"t3_{row.get('id', idx)}"
            if sid in seen_ids:
                continue
            items.append({
                'track': track,
                'src_id': sid,
                'source': 'self-oss-instruct-sc2-exec-filter-50k',
                'instruction': inst,
                'response': resp,
            })
            if len(items) >= need_n:
                break

    elif track == 't4_logic':
        ds = load_dataset('tasksource/logiqa-2.0-nli', split='train', streaming=True)
        for idx, row in enumerate(ds):
            prem = (row.get('premise') or '').strip()
            hyp = (row.get('hypothesis') or '').strip()
            lbl = (row.get('label') or '').strip().lower()
            if len(prem) < 60 or len(hyp) < 20 or lbl not in ('entailment', 'not-entailment'):
                continue
            sid = f"t4_{row.get('id', idx)}"
            if sid in seen_ids:
                continue
            items.append({
                'track': track,
                'src_id': sid,
                'source': 'logiqa-2.0-nli',
                'premise': prem,
                'hypothesis': hyp,
                'label': lbl,
            })
            if len(items) >= need_n:
                break

    return items


def make_prompt(item):
    t = item['track']
    if t == 't1_stem':
        return (
            '다음 `<source_...>` 영문 STEM/범용 문제와 풀이를 한국어 교과서·해설지 `~다`체 문서로 재구성하라.\n'
            '출력은 반드시 아래 4개 구획 헤더만 사용하고, 추가 인사말이나 영문 원문/`<source_...>` 태그는 절대 복사하지 마라.\n'
            '수식은 평문(`n^2`, `10^22`, `CBr4`, `(a+b)/c`, `<=`, `>=`, `!=`, `≈`, `×`)만 쓰고 LaTeX/유니코드 첨자/한자는 금지한다.\n\n'
            '형식:\n[주제]\n한 줄 제목\n\n[문제]\n한국어 문제\n\n[풀이]\n단계별 논리 풀이\n\n[결론]\n핵심 결론 한두 문장\n\n'
            f'<source_question>\n{item["question"]}\n</source_question>\n\n'
            f'<source_answer>\n{item["answer"]}\n</source_answer>'
        )
    if t == 't2_math':
        return (
            '다음 `<source_...>` 영문 수학 문제와 검증된 풀이를 한국어 교과서·해설지 `~다`체 문서로 재구성하라.\n'
            '최종 정답은 `<source_expected_answer>`와 반드시 일치해야 하며, `[정답]` 줄에는 값만 간결하게 적어라.\n'
            '영문 원문/`<source_...>` 태그/한자를 절대 복사하지 마라.\n'
            '수식은 평문(`n^2`, `10^22`, `(a+b)/c`, `<=`, `>=`, `!=`, `≈`, `×`, `sqrt(x)`, `π`)만 쓰고 LaTeX(`$$`, `\\frac`, `\\text`, `\\[`)/유니코드 첨자는 절대 쓰지 마라.\n\n'
            '형식:\n[주제]\n한 줄 제목\n\n[문제]\n한국어 문제\n\n[풀이]\n단계별 풀이(마지막에 간단 검산 포함)\n\n[정답]\n정답 값\n\n'
            f'<source_problem>\n{item["problem"]}\n</source_problem>\n\n'
            f'<source_solution>\n{item["solution"]}\n</source_solution>\n\n'
            f'<source_expected_answer>{item["expected_answer"]}</source_expected_answer>'
        )
    if t == 't3_code':
        return (
            '다음 `<source_...>` 영문 Python 구현 과제와 실행 검증 통과 해답을 한국어 알고리즘·구현 해설 `~다`체 문서로 재구성하라.\n'
            '원문 Python 코드 블록(```python ... ```)의 변수명·로직·구문을 훼손하지 말고 그대로 보존하되, 설명·원리·주의점만 자연스러운 한국어로 풀어 써라.\n'
            '영문 원문 설명/`<source_...>` 태그/한자는 절대 복사하지 마라.\n\n'
            '형식:\n[주제]\n한 줄 제목\n\n[과제]\n한국어 과제 설명\n\n[구현 및 원리]\n동작 원리 설명 + ```python 코드 블록 + 핵심 포인트/복잡도·주의점\n\n'
            f'<source_instruction>\n{item["instruction"]}\n</source_instruction>\n\n'
            f'<source_response>\n{item["response"]}\n</source_response>'
        )
    # t4_logic
    lbl_ko = '성립함' if item['label'] == 'entailment' else '성립하지 않음'
    return (
        '다음 `<source_...>` 영문 연역 논리 지문·검토 명제·정답 판정을 한국어 논리 분석 `~다`체 문서로 재구성하라.\n'
        f'정답 판정은 반드시 `{lbl_ko}`으로 유지하고, 전제 조건을 명제와 하나씩 대조해 왜 그런지 논리적으로 설명하라.\n'
        '한자(예: 大量 등)·일본어 가나·영문 원문/`<source_...>` 태그는 출력에 절대 포함하지 마라.\n\n'
        f'형식:\n[주제]\n한 줄 제목\n\n[전제]\n한국어 전제\n\n[검토 명제]\n한국어 검토 명제\n\n[논리 분석]\n조건 대조 및 반례·근거 분석\n\n[판정]\n{lbl_ko}\n\n'
        f'<source_premise>\n{item["premise"]}\n</source_premise>\n\n'
        f'<source_hypothesis>\n{item["hypothesis"]}\n</source_hypothesis>\n\n'
        f'<source_label>{item["label"]} ({lbl_ko})</source_label>'
    )


def normalize_plain_math(text):
    """코드 펜스 외부 구간만 평문 수식 표기로 정규화한다."""
    parts = CODE_FENCE_RE.split(text.replace('\r\n', '\n'))
    out = []
    for i, part in enumerate(parts):
        if i % 2 == 1:
            out.append(part)
            continue
        p = SUP_RUN_RE.sub(lambda m: '^' + m.group(0).translate(SUP_MAP), part)
        p = SUB_RUN_RE.sub(lambda m: m.group(0).translate(SUB_MAP), p)
        p = p.replace('≠', '!=').replace('≤', '<=').replace('≥', '>=')
        for _ in range(2):
            p = SIMPLE_FRAC_RE.sub(r'(\1)/(\2)', p)
            p = SIMPLE_SQRT_RE.sub(r'sqrt(\1)', p)
        p = (p.replace('\\times', '×')
             .replace('\\cdot', '×')
             .replace('\\pi', 'π')
             .replace('\\leq', '<=')
             .replace('\\le', '<=')
             .replace('\\geq', '>=')
             .replace('\\ge', '>=')
             .replace('\\neq', '!=')
             .replace('\\approx', '≈')
             .replace('\\(', '')
             .replace('\\)', ''))
        out.append(p)
    return ''.join(out).strip()


def _strip_math_wrappers(s):
    s = (s or '').strip()
    s = re.sub(r'^정답\s*[:：]?\s*', '', s)
    s = s.replace('$', '').replace(',', '').replace('\\pi', 'π').strip()
    s = re.sub(r'\\boxed\{([^}]*)\}', r'\1', s)
    s = re.sub(r'\\d?frac\{([^}]*)\}\{([^}]*)\}', r'(\1)/(\2)', s)
    s = re.sub(r'\\text\{([^}]*)\}', r'\1', s)
    s = s.rstrip('.。!！').strip()
    s = UNIT_TAIL_RE.sub('', s).strip()
    s = re.sub(r'\(([-\d.πa-zA-Z]+)\)', r'\1', s)
    return s


def _parse_numeric(s):
    s = _strip_math_wrappers(s).replace(' ', '')
    if not s:
        return None
    if re.fullmatch(r'-?\d+(?:\.\d+)?', s):
        return float(s)
    m = re.fullmatch(r'\(?(-?\d+(?:\.\d+)?)\)?/\(?(-?\d+(?:\.\d+)?)\)?', s)
    if m and float(m.group(2)) != 0:
        return float(m.group(1)) / float(m.group(2))
    return None


def math_answers_match(pred, gold):
    ps = _strip_math_wrappers(pred)
    gs = _strip_math_wrappers(gold)
    if not ps or not gs:
        return False
    if re.sub(r'\s+', '', ps).lower() == re.sub(r'\s+', '', gs).lower():
        return True
    fp, fg = _parse_numeric(ps), _parse_numeric(gs)
    if fp is not None and fg is not None:
        return abs(fp - fg) <= max(1e-3, 1e-3 * max(abs(fp), abs(fg)))
    # 괄호/단위 앞 첫 수치 또는 마지막 수치가 일치하는 경우 허용
    m_all = re.findall(r'-?\d+(?:\.\d+)?(?:\s*/\s*-?\d+(?:\.\d+)?)?', ps)
    if fg is not None and m_all:
        last_v = _parse_numeric(m_all[-1])
        if last_v is not None and abs(last_v - fg) <= max(1e-3, 1e-3 * max(abs(last_v), abs(fg))):
            return True
    return False


def has_severe_repetition(text):
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 25]
    if lines and collections.Counter(lines).most_common(1)[0][1] >= 3:
        return True
    compact = re.sub(r'\s+', '', text)
    if len(compact) >= 120:
        counts = collections.Counter(compact[i:i + 12] for i in range(0, len(compact) - 12, 6))
        if counts and counts.most_common(1)[0][1] >= 6:
            return True
    return False


def extract_section(text, header):
    m = re.search(rf'\[{re.escape(header)}\]\s*\n?(.*?)(?=\n\[[^\]\n]+\]|$)', text, re.S)
    return m.group(1).strip() if m else ''


def normalize_and_verify(item, raw_content):
    text = normalize_plain_math(raw_content or '')
    if not text or len(text) < 120:
        return False, text, 'too_short'
    if SPECIAL_TAG_RE.search(text):
        return False, text, 'special_tag'
    if SOURCE_ECHO_RE.search(text):
        return False, text, 'source_echo'
    if CLICHE_RE.search(text):
        return False, text, 'cliche'
    if has_severe_repetition(text):
        return False, text, 'repetition'

    non_code = CODE_FENCE_RE.sub('', text)
    if FOREIGN_RE.search(non_code):
        return False, text, 'foreign_char'
    if BAD_LATEX_RE.search(non_code):
        return False, text, 'residual_latex'
    if BAD_FALLBACK_RE.search(non_code):
        return False, text, 'fallback_symbol'

    # 한글 비율 검사 (t3_code는 코드 펜스 제외 본문 기준)
    base_for_ko = non_code if item['track'] == 't3_code' else text
    non_ws = re.sub(r'\s+', '', base_for_ko)
    ko_ratio = len(HANGUL_RE.findall(non_ws)) / max(1, len(non_ws))
    min_ko = 0.15 if item['track'] == 't3_code' else (0.20 if item['track'] == 't2_math' else 0.25)
    if ko_ratio < min_ko:
        return False, text, f'low_ko:{ko_ratio:.2f}'

    t = item['track']
    if t == 't1_stem':
        for h in ('주제', '문제', '풀이', '결론'):
            if not extract_section(text, h):
                return False, text, f'missing_sec:{h}'
    elif t == 't2_math':
        for h in ('주제', '문제', '풀이', '정답'):
            if not extract_section(text, h):
                return False, text, f'missing_sec:{h}'
        pred_ans = extract_section(text, '정답').splitlines()[0].strip()
        if not math_answers_match(pred_ans, item['expected_answer']):
            return False, text, f'math_mismatch:{pred_ans[:24]}!={item["expected_answer"][:24]}'
    elif t == 't3_code':
        for h in ('주제', '과제', '구현 및 원리'):
            if not extract_section(text, h):
                return False, text, f'missing_sec:{h}'
        blocks = PY_BLOCK_RE.findall(text)
        if not blocks:
            return False, text, 'no_python_block'
        try:
            for b in blocks:
                ast.parse(b)
        except SyntaxError as e:
            return False, text, f'py_syntax:{e.msg}'
    elif t == 't4_logic':
        for h in ('주제', '전제', '검토 명제', '논리 분석', '판정'):
            if not extract_section(text, h):
                return False, text, f'missing_sec:{h}'
        verdict = extract_section(text, '판정').splitlines()[0].strip()
        if item['label'] == 'entailment':
            if '성립함' not in verdict or '성립하지' in verdict or '비성립' in verdict:
                return False, text, f'label_mismatch:{verdict[:20]}'
        else:
            if '성립하지 않음' not in verdict and '성립하지' not in verdict:
                return False, text, f'label_mismatch:{verdict[:20]}'

    return True, text, 'ok'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--per-track', type=int, default=15)
    ap.add_argument('--track-counts', default='', help='예: t1_stem=38000,t2_math=26000,t3_code=15000,t4_logic=6500')
    ap.add_argument('--model', default=DEFAULT_MODEL)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--max-budget-usd', type=float, default=0.05)
    ap.add_argument('--max-tokens', type=int, default=2048)
    ap.add_argument('--temperature', type=float, default=0.2)
    ap.add_argument('--reasoning-effort', default='none', help='none/low/medium/high 또는 default(미지정)')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--no-cache-sources', action='store_true', help='_source_cache.jsonl 사용/저장 비활성화')
    ap.add_argument('--no-omo', action='store_true')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    counts = parse_track_counts(args.track_counts, args.per_track)
    print(f'PLAN out_dir={args.out_dir} model={args.model} workers={args.workers} budget=${args.max_budget_usd:.2f} counts={counts}', flush=True)

    cache_path = os.path.join(args.out_dir, '_source_cache.jsonl')
    use_cache = not args.no_cache_sources
    all_items = []
    seen_by_track = {t: (load_seen_ids(args.out_dir, t) if args.resume else set()) for t in counts}

    if use_cache and os.path.isfile(cache_path) and os.path.getsize(cache_path) > 0:
        print(f'  [cache] {cache_path} 로드 중...', flush=True)
        picked = collections.Counter()
        with open(cache_path, encoding='utf-8') as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                it = json.loads(s)
                t = it.get('track')
                if t not in counts or counts[t] <= 0:
                    continue
                if it.get('src_id') in seen_by_track[t]:
                    continue
                if picked[t] + len(seen_by_track[t]) >= counts[t]:
                    continue
                all_items.append(it)
                picked[t] += 1
        print(f'  [cache] 신규 대기 항목 로드 완료: {len(all_items):,}건 ({dict(picked)})', flush=True)
    else:
        for track, target_n in counts.items():
            if target_n <= 0:
                continue
            seen = seen_by_track[track]
            need = max(0, target_n - len(seen)) if args.resume else target_n
            if need <= 0:
                print(f'  [{track}] 이미 {len(seen)}건 완료 → 건너뜀', flush=True)
                continue
            print(f'  [{track}] HF 스트리밍 수집 중 (need={need}, seen={len(seen)})...', flush=True)
            fetched = collect_items_for_track(track, need, seen)
            print(f'  [{track}] 수집 완료: {len(fetched)}건', flush=True)
            all_items.extend(fetched)
        if use_cache and all_items:
            tmp_cache = cache_path + '.tmp'
            with open(tmp_cache, 'w', encoding='utf-8') as cf:
                for it in all_items:
                    cf.write(json.dumps(it, ensure_ascii=False) + '\n')
            os.replace(tmp_cache, cache_path)
            print(f'  [cache] 저장 완료: {cache_path} ({len(all_items):,}건)', flush=True)

    if not all_items:
        print('처리할 신규 항목이 없습니다.', flush=True)
        return

    random.Random(42).shuffle(all_items)
    print(f'  [shuffle] 4트랙 균등 인터리빙 완료 (seed=42, total={len(all_items):,}건)', flush=True)

    lock = threading.Lock()
    f_ok = {}
    f_rej = {}
    track_stats = collections.defaultdict(lambda: {'ok': 0, 'rej': 0, 'err': 0, 'reasons': collections.Counter()})
    mode = 'a' if args.resume else 'w'
    for track in counts:
        f_ok[track] = open(os.path.join(args.out_dir, f'{track}.jsonl'), mode, encoding='utf-8')
        f_rej[track] = open(os.path.join(args.out_dir, f'{track}.rej.jsonl'), mode, encoding='utf-8')

    extra_body = None if args.reasoning_effort == 'default' else {'reasoning_effort': args.reasoning_effort}
    pool = HMSPool(
        provider='opengateway',
        model=args.model,
        workers=args.workers,
        tag='cooldown_reason_ergo',
        log_omo=not args.no_omo,
        max_budget_usd=args.max_budget_usd,
        timeout=180,
        extra_body=extra_body,
    )

    def on_result(item, content, usage, meta, err):
        t = item['track']
        with lock:
            if err is not None:
                track_stats[t]['err'] += 1
                f_rej[t].write(json.dumps({
                    'track': t, 'src_id': item['src_id'], 'source': item['source'],
                    'reason': f'api_err:{err}', 'err_body': (meta.get('err_body') or '')[:160],
                }, ensure_ascii=False) + '\n')
                f_rej[t].flush()
                return
            ok, norm_text, reason = normalize_and_verify(item, content)
            if ok:
                track_stats[t]['ok'] += 1
                rec = {
                    'track': t,
                    'src_id': item['src_id'],
                    'source': item['source'],
                    'model': meta.get('model', args.model),
                    'text': norm_text,
                }
                if t == 't2_math':
                    rec['expected_answer'] = item['expected_answer']
                elif t == 't4_logic':
                    rec['label'] = item['label']
                f_ok[t].write(json.dumps(rec, ensure_ascii=False) + '\n')
                f_ok[t].flush()
            else:
                track_stats[t]['rej'] += 1
                track_stats[t]['reasons'][reason.split(':', 1)[0]] += 1
                f_rej[t].write(json.dumps({
                    'track': t, 'src_id': item['src_id'], 'source': item['source'],
                    'reason': reason, 'expected_answer': item.get('expected_answer'),
                    'label': item.get('label'), 'text_preview': norm_text[:400],
                }, ensure_ascii=False) + '\n')
                f_rej[t].flush()

    t0 = time.time()
    try:
        pool_stats = pool.run(
            all_items,
            make_prompt_fn=make_prompt,
            on_result_fn=on_result,
            system=SYSTEM_PROMPT,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            progress_every=10 if len(all_items) <= 100 else 50,
        )
    finally:
        for f in list(f_ok.values()) + list(f_rej.values()):
            f.close()
    elapsed = round(time.time() - t0, 1)

    # BPE 토큰 및 바이트 폴백(<0x..>) 집계
    tok = BPE.load(TOKENIZER_PATH)
    tok_stats = {}
    grand_docs = 0
    grand_toks = 0
    grand_bf = 0
    for track in counts:
        p = os.path.join(args.out_dir, f'{track}.jsonl')
        n_doc = 0
        n_tok = 0
        n_bf = 0
        if os.path.isfile(p):
            with open(p, encoding='utf-8') as f:
                for line in f:
                    if not line.strip():
                        continue
                    txt = json.loads(line).get('text', '')
                    ids = tok.encode(txt)
                    n_doc += 1
                    n_tok += len(ids)
                    n_bf += sum(1 for tid in ids if str(tok.vocab[tid]).startswith('<0x'))
        tok_stats[track] = {
            'docs': n_doc,
            'tokens': n_tok,
            'avg_tokens': round(n_tok / n_doc, 1) if n_doc else 0.0,
            'byte_fallback_tokens': n_bf,
            'pass_rate': round(track_stats[track]['ok'] / max(1, track_stats[track]['ok'] + track_stats[track]['rej'] + track_stats[track]['err']), 3),
            'run_ok': track_stats[track]['ok'],
            'run_rej': track_stats[track]['rej'],
            'run_err': track_stats[track]['err'],
            'top_rej_reasons': dict(track_stats[track]['reasons'].most_common(5)),
        }
        grand_docs += n_doc
        grand_toks += n_tok
        grand_bf += n_bf

    summary = {
        'model': args.model,
        'reasoning_effort': args.reasoning_effort,
        'elapsed_sec': elapsed,
        'pool_stats': {
            'ok': pool_stats['ok'],
            'err': pool_stats['err'],
            'in_tok': pool_stats['in_tok'],
            'cache_tok': pool_stats['cache_tok'],
            'out_tok': pool_stats['out_tok'],
            'reas_tok': pool_stats['reas_tok'],
            'cost_usd': round(pool_stats['cost_usd'], 6),
        },
        'grand_docs': grand_docs,
        'grand_tokens': grand_toks,
        'grand_byte_fallback_tokens': grand_bf,
        'cost_per_1k_ok_usd': round(pool_stats['cost_usd'] / max(1, grand_docs) * 1000, 5),
        'est_docs_for_2_8_usd': int(2.8 / max(1e-9, pool_stats['cost_usd']) * grand_docs) if pool_stats['cost_usd'] > 0 else 0,
        'est_tokens_for_2_8_usd': int(2.8 / max(1e-9, pool_stats['cost_usd']) * grand_toks) if pool_stats['cost_usd'] > 0 else 0,
        'tracks': tok_stats,
        'omo_log': pool.logger._path,
    }
    sp = os.path.join(args.out_dir, 'summary.json')
    with open(sp, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print('\n=== COOLDOWN_REASON_ERGO_DONE ===', flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
