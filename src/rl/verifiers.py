"""RLVR 결정적 검증기 및 반복·형식 페널티 모듈.

왜 이 모듈을 쓰는가
  - `eval-sft-v5-1-400m` 실측(Branch B3)에서 드러난 4가지 약점을 코드 검증으로 직접 타격:
      1) `three_lines` (0/10): 줄바꿈 없이 한 문단 나열
      2) `bullets3` (1/10): 3개 초과 나열·반복 루프
      3) `one_sent` (4/10): 일반 질문에서 2문장 이상·반복
      4) `banmal` (4/10): `~요`·`~습니다` 존댓말 미끄러짐
      5) `formal`: 기존 `make_sft_v5_ds.py`의 `HONORIFIC_OK_RE`가 조합 글자 `합니다/됩니다/바랍니다` 대신
         자모 `ㅂ니다`만 찾아 오판(실측 8/10 → 코드 1/10)하던 버그를 종성 분해로 수정
  - 각 검증기는 `strict_pass`(이진 합격, val 지표)와 부분 점수(GRPO 기울기 신호)를 함께 산출하고,
    4-gram 반복률·쉼표 연타 루프·미완료 도구 태그 누출을 감점한다.
"""
import json
import re

NUM_ONLY_RE = re.compile(r'^-?\d+(?:[.,]\d+)?$')
POLITE_TAIL_RE = re.compile(r'(습니다|입니다|습니까|니까|요|세요|예요|이에요|죠|군요|네요|까요|래요|나요|봐요|셔요)[.?!~\s]*$')
REFUSAL_RE = re.compile(r'모르|알\s*수\s*없|확인할\s*수\s*없|찾을\s*수\s*없|언급되어\s*있지|제공된\s*(?:자료|문서|정보)|자료에\s*없|답변할\s*수\s*없|정보가\s*없|검색\s*결과.*없')
_TOOL_TAG_RE = re.compile(r'<\|(?:tool|result|end|user|assistant|system)\|>')
_STUTTER_RE = re.compile(r'(?:\b([가-힣A-Za-z0-9]{1,3})\s*(?:,\s*\1\s*){3,})|(?:([가-힣A-Za-z0-9]{1,4})(?:\s+\2){3,})')
_CIRCLED_NUM = {'①': 0, '②': 1, '③': 2, '④': 3, '⑤': 4}


def ends_hapsyo(line):
    """문장/줄이 한국어 합쇼체(~습니다·~입니다·~합니다·~됩니다·~바랍니다 등 ㅂ 받침 + 니다/니까)로 끝나는가."""
    s = (line or '').strip()
    s = re.sub(r'[.?!~\'"”’)\s]+$', '', s)
    if not s:
        return False
    if s.endswith(('습니다', '입니다', '습니까', '니까')):
        return True
    if len(s) >= 3 and s.endswith(('니다', '니까')):
        ch = s[-3]
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3 and (code - 0xAC00) % 28 == 17:  # 종성 'ㅂ'
            return True
    return False


def ends_polite(line):
    """문장/줄이 존댓말(합쇼체 또는 해요체 ~요·~세요·~예요·~죠 등)로 끝나는가."""
    s = (line or '').strip()
    if ends_hapsyo(s):
        return True
    return bool(POLITE_TAIL_RE.search(s))


def repetition_penalty(text):
    """반복 루프·연타·특수태그 잔재를 감지해 음수 감점(-0.5~0.0)과 사유를 반환."""
    t = (text or '').strip()
    if not t:
        return -0.5, 'empty'
    if _TOOL_TAG_RE.search(t):
        return -0.5, 'tool_tag_bleed'
    if _STUTTER_RE.search(t):
        return -0.5, 'stutter_loop'
    compact = re.sub(r'\s+', '', t)
    if len(compact) >= 80:
        grams = [compact[i:i + 4] for i in range(len(compact) - 3)]
        rep_ratio = 1.0 - (len(set(grams)) / max(1, len(grams)))
        if rep_ratio > 0.38:
            return -0.5, f'4gram_rep_{rep_ratio:.2f}'
        if rep_ratio > 0.28:
            return -0.3, f'4gram_warn_{rep_ratio:.2f}'
    return 0.0, 'clean'


def _sent_count(text):
    t = (text or '').strip()
    if not t:
        return 0
    # 종결 부호(.?!) 뒤 공백 또는 끝 기준
    parts = [p.strip() for p in re.split(r'(?<=[.!?])\s+', t) if p.strip()]
    return max(1, len(parts))


def score_ifeval(rule, text):
    """7종 한국어 IFEval 제약 점수: (raw_reward[0..1], strict_pass, reason)."""
    a = (text or '').strip()
    if not a:
        return 0.0, False, 'empty'

    if rule == 'num_only':
        ok = bool(NUM_ONLY_RE.match(a))
        if ok:
            return 1.0, True, 'ok'
        if re.fullmatch(r'-?\d+(?:[.,]\d+)?\s*[가-힣%a-zA-Z]{0,4}\.?', a):
            return 0.2, False, 'num_with_unit'
        return 0.0, False, 'not_num'

    if rule == 'one_sent':
        if '\n' not in a and 6 <= len(a) <= 85 and _sent_count(a) == 1:
            return 1.0, True, 'ok'
        if '\n' not in a and _sent_count(a) == 1 and len(a) <= 120:
            return 0.3, False, 'too_long'
        if _sent_count(a) == 2 and '\n' not in a:
            return 0.15, False, 'two_sents'
        return 0.0, False, 'multi_sent_or_nl'

    if rule == 'three_lines':
        lines = [ln.strip() for ln in a.splitlines() if ln.strip()]
        if len(lines) == 3 and all(len(ln) >= 4 for ln in lines):
            return 1.0, True, 'ok'
        if len(lines) in (2, 4) and all(len(ln) >= 4 for ln in lines):
            return 0.3, False, f'lines_{len(lines)}'
        return 0.0, False, f'lines_{len(lines)}'

    if rule == 'bullets3':
        lines = [ln.strip() for ln in a.splitlines() if ln.strip()]
        bul = [ln for ln in lines if ln.startswith('- ') and len(ln) >= 6]
        if len(lines) == 3 and len(bul) == 3:
            return 1.0, True, 'ok'
        if len(lines) in (2, 4, 5) and len(bul) == len(lines):
            return 0.3, False, f'bullets_{len(lines)}'
        if len(bul) >= 2:
            return 0.15, False, f'mixed_bullets_{len(bul)}_{len(lines)}'
        return 0.0, False, f'not_bullets_{len(lines)}'

    if rule == 'banmal':
        if len(a) < 8:
            return 0.0, False, 'too_short'
        lines = [ln.strip() for ln in a.splitlines() if ln.strip()]
        bad = [ends_polite(ln) for ln in lines]
        if not any(bad):
            return 1.0, True, 'ok'
        ratio_ok = sum(not b for b in bad) / max(1, len(bad))
        return round(0.3 * ratio_ok, 3), False, 'polite_leak'

    if rule == 'formal':
        if len(a) < 8:
            return 0.0, False, 'too_short'
        lines = [ln.strip() for ln in a.splitlines() if ln.strip()]
        ok_list = [ends_hapsyo(ln) for ln in lines]
        if all(ok_list):
            return 1.0, True, 'ok'
        ratio_ok = sum(ok_list) / max(1, len(ok_list))
        return round(0.3 * ratio_ok, 3), False, 'not_hapsyo'

    if rule == 'json_kv':
        try:
            obj = json.loads(a)
            ok = (isinstance(obj, dict)
                  and isinstance(obj.get('subject'), str)
                  and isinstance(obj.get('summary'), str)
                  and bool(obj['subject'].strip())
                  and bool(obj['summary'].strip())
                  and '\n' not in a)
            if ok:
                return 1.0, True, 'ok'
            return 0.3, False, 'json_schema'
        except ValueError:
            if '{' in a and '}' in a:
                return 0.1, False, 'json_partial'
            return 0.0, False, 'json_invalid'

    raise ValueError(f'알 수 없는 IFEval 규칙: {rule}')


def _extract_mcqa_letter(text):
    t = (text or '').strip()
    if not t:
        return None
    m = re.findall(r'(?:정답|답)\s*[:：]?\s*\(?([A-E])\)?', t, re.IGNORECASE)
    if m:
        return m[-1].upper()
    letters = [x.upper() for x in re.findall(r'\(([A-E])\)', t, re.IGNORECASE)]
    if len(set(letters)) == 1:
        return letters[0]
    m2 = re.match(r'^\s*\(?([A-E])\)?(?:\s|입니다|번|\.|$)', t, re.IGNORECASE)
    return m2.group(1).upper() if m2 else None


def score_mcqa(gold_letter, text):
    pred = _extract_mcqa_letter(text)
    g = str(gold_letter).strip().upper()
    if pred is None:
        return 0.0, False, 'no_choice'
    if pred == g:
        return 1.0, True, 'ok'
    return 0.1, False, f'wrong_{pred}_vs_{g}'


def _extract_boolq(text):
    """0=아니오, 1=예, None=무답 (`src/eval_pub_gen.py`와 동일)."""
    t = (text or '').strip()
    if not t:
        return None
    head = t[:80]
    m_no = re.search(r'(아니오|아니요|아닙니다|아니며|아니다|거짓|틀림|틀렸|부정|False|\bNo\b)', head, re.IGNORECASE)
    m_yes = re.search(r'(?<![아])(예[.,!\s]|예$|네[.,!\s]|네$|맞습니다|맞다|그렇습니다|참입니다|긍정|True|\bYes\b)', head, re.IGNORECASE)
    if m_no and m_yes:
        return 0 if m_no.start() < m_yes.start() else 1
    if m_no:
        return 0
    if m_yes:
        return 1
    return None


def score_boolq(gold_bool, text):
    pred = _extract_boolq(text)
    g = 1 if str(gold_bool).strip() in ('1', '예', 'true', 'True') else 0
    if pred is None:
        return 0.0, False, 'no_bool'
    if pred == g:
        return 1.0, True, 'ok'
    return 0.0, False, f'wrong_{pred}_vs_{g}'


def _norm_ws(s):
    return re.sub(r'[\s\.,!?;:\'"`“”‘’\(\)\[\]<>《》「」『』·\-_/]+', '', (s or '').lower())


def _bigrams(s):
    c = re.sub(r'\s+', '', (s or '').lower())
    return {c[i:i + 2] for i in range(max(0, len(c) - 1))}


def score_rag_hit(gold_answer, passage, text):
    a = (text or '').strip()
    if not a:
        return 0.0, False, 'empty'
    if REFUSAL_RE.search(a[:80]):
        return 0.0, False, 'false_refusal'
    if len(a) > 240:
        return 0.1, False, 'too_long'
    na = _norm_ws(a)
    ng = _norm_ws(gold_answer)
    bg_g = _bigrams(ng)
    bg_a = _bigrams(na)
    bg_p = _bigrams(_norm_ws(passage))
    overlap = len(bg_g & bg_a) / max(1, len(bg_g))
    grounded = len(bg_a & bg_p) / max(1, len(bg_a)) if bg_p else 1.0
    if (ng and ng in na or overlap >= 0.48) and grounded >= 0.38:
        return 1.0, True, 'ok'
    if overlap >= 0.30 and grounded >= 0.30:
        return 0.3, False, f'partial_{overlap:.2f}'
    return 0.0, False, f'miss_ov{overlap:.2f}_grd{grounded:.2f}'


def score_rag_miss(question, text):
    a = (text or '').strip()
    if not a:
        return 0.0, False, 'empty'
    if not REFUSAL_RE.search(a):
        return 0.0, False, 'hallucinated_non_refusal'
    if len(a) > 160:
        return 0.2, False, 'refusal_too_long'
    q_nums = set(re.findall(r'\d+(?:[.,]\d+)?', question or ''))
    a_nums = set(re.findall(r'\d+(?:[.,]\d+)?', a))
    if a_nums - q_nums:
        return 0.0, False, 'invented_numbers'
    return 1.0, True, 'ok'


def score_calc_num(gold_num, text):
    a = (text or '').strip()
    if not a:
        return 0.0, False, 'empty'
    nums = re.findall(r'-?\d+(?:,\d{3})*(?:\.\d+)?', a)
    if not nums:
        return 0.0, False, 'no_number'
    try:
        g = float(str(gold_num).replace(',', ''))
        p = float(nums[-1].replace(',', ''))
        tol = max(1e-4, 1e-4 * abs(g))
        if abs(p - g) <= tol:
            return 1.0, True, 'ok'
        return 0.0, False, f'wrong_{p}_vs_{g}'
    except ValueError:
        return 0.0, False, 'parse_err'


def score_response(item, text):
    """단일 RLVR 항목과 생성 텍스트에 대해 (최종 보상[0..1], info dict)를 반환한다."""
    task = item['task']
    if task.startswith('ifeval:'):
        rule = task.split(':', 1)[1]
        base_r, strict, reason = score_ifeval(rule, text)
    elif task == 'mcqa':
        base_r, strict, reason = score_mcqa(item['gold_letter'], text)
    elif task == 'boolq':
        base_r, strict, reason = score_boolq(item['gold_bool'], text)
    elif task == 'rag_hit':
        base_r, strict, reason = score_rag_hit(item['gold_answer'], item.get('result', ''), text)
    elif task == 'rag_miss':
        base_r, strict, reason = score_rag_miss(item.get('q', ''), text)
    elif task == 'calc_num':
        base_r, strict, reason = score_calc_num(item['gold_num'], text)
    else:
        raise ValueError(f'알 수 없는 RLVR task: {task}')

    rep_pen, rep_reason = repetition_penalty(text)
    if rep_pen < 0.0:
        strict = False
        reason = f'{reason}+{rep_reason}'
    reward = max(0.0, min(1.0, base_r + rep_pen))
    return float(reward), {
        'strict_pass': bool(strict),
        'task': task,
        'base_reward': float(base_r),
        'rep_pen': float(rep_pen),
        'reason': reason,
    }
