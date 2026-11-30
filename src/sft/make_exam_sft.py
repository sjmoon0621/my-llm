"""기출 지문 풀이 SFT (11-18 주인님: 긴 행 보강, 수능·LEET 등 고품질 지문) — DeepSeek(omo 경유)

    .venv/bin/python -u src/sft/make_exam_sft.py csat --workers 5 [--shard 0/2] [--slots-file F]

입력: data/sft/exam_src/csatqa.json (수능·모의평가 국어, 정답 포함)
출력: data/sft/exam/<src>.jsonl (학습) · <src>.rej.jsonl · <src>_heldout.json (평가용으로 뺀 시험 이름)

한 지문 = 한 행(다중 턴): 1턴에 지문 + 첫 문항, 다음 턴마다 같은 지문의 다음 문항.
교사에게 공식 정답을 주고 지문 근거 풀이를 쓰게 한 뒤, 마지막 줄 '정답: n'이 공식 정답과 다르면 그 문항을 뺀다.
최근 2개 연도 시험은 학습에서 빼고 평가용으로 남긴다(notes/25).
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_read_sft import ROOT, call_omo  # noqa: E402

MODEL = os.environ.get('DS_MODEL', 'hms/deepseek-v4.1-flash-free')
SRC = os.path.join(ROOT, 'data/sft/exam_src')
OUT = os.path.join(ROOT, 'data/sft/exam')
CIRCLE = '①②③④⑤'
PROMPT = """아래는 한국 {exam} 국어 독서 지문과 그 지문에 딸린 문항 {k}개, 그리고 각 문항의 공식 정답이다.
문항마다 수험생에게 설명하듯 풀이를 써라.
- 지문의 어느 부분이 근거인지 짚고, 정답 선지가 왜 맞는지와 헷갈리기 쉬운 오답 1~2개가 왜 틀린지 핵심만 쓴다(4~8문장).
- 지문에 없는 배경지식을 근거로 쓰지 않는다. 공식 정답과 다른 결론을 내지 않는다.
- 풀이 마지막 줄은 반드시 "정답: 번호" (예: 정답: ③).
출력은 JSONL {k}줄만. 각 줄: {{"id": 문항번호, "a": "풀이 … 정답: ③"}}

[지문]
{context}

{items}"""

RETRY = """

[다시 풀기] 위 문항들은 앞서 쓴 풀이가 공식 정답과 다른 결론이거나 마지막 줄 형식이 틀렸다.
지문을 다시 읽고, 공식 정답이 왜 맞는지 지문 근거로 처음부터 다시 풀어라. 마지막 줄은 반드시 "정답: 번호"."""


def items_of(qs):
    return '\n\n'.join('[문항 {}] (공식 정답 {})\n{}\n{}'.format(
        q['question_number'], CIRCLE[int(q['gold']) - 1], str(q['question']).strip(), opts(q)) for q in qs)


def solve(j, got=None, tries=2):
    """지문 하나를 풀고, 공식 정답과 다른 문항만 최대 tries번 다시 풀게 한다(11-18 주인님: 버리지 말고 다시)."""
    got = dict(got or {})
    if not got:
        for _ in range(2):
            out, err = call_omo(PROMPT.format(exam=j['exam'], k=len(j['qs']), context=j['context'], items=items_of(j['qs'])), MODEL)
            got = parse(out)
            if got:
                break
    fixed = 0
    for _ in range(tries):
        if not got:
            break
        _, bad = row(j, got)
        if not bad:
            break
        bq = [q for q in j['qs'] if str(q['question_number']) in bad]
        out, err = call_omo(PROMPT.format(exam=j['exam'], k=len(bq), context=j['context'], items=items_of(bq)) + RETRY, MODEL)
        g2 = {k: v for k, v in parse(out).items() if k in bad}
        got.update(g2)
        fixed += len(bad) - len(row(j, got)[1])
    return got, fixed


def opts(it):
    return '\n'.join('{} {}'.format(CIRCLE[i], str(it.get('option#%d' % (i + 1), '')).strip()) for i in range(5)
                     if str(it.get('option#%d' % (i + 1), '')).strip())


def load_csat():
    items = [json.loads(l) for l in open(os.path.join(SRC, 'csatqa.json'), encoding='utf-8') if l.strip()]
    groups = defaultdict(list)
    for it in items:
        ctx = (it.get('context') or '').strip()
        if len(ctx) >= 300 and str(it.get('gold', '')).strip() in '12345':
            groups[(it['test_name'], ctx)].append(it)
    years = sorted({int(m[0]) for name, _ in groups for m in [re.findall(r'(\d{4})', name)] if m})
    held = set(years[-2:])
    jobs, held_names = [], set()
    for (name, ctx), qs in groups.items():
        y = re.findall(r'(\d{4})', name)
        if y and int(y[0]) in held:
            held_names.add(name)
            continue
        qs.sort(key=lambda q: int(q['question_number']) if str(q['question_number']).isdigit() else 0)
        jobs.append({'key': hashlib.sha1((name + ctx[:200]).encode()).hexdigest()[:16], 'exam': '수능·모의평가',
                     'test': name, 'context': ctx, 'qs': qs})
    # 11-18: 같은 시험에서 지문 앞 200자가 같은 묶음(17키·64지문)이 키 충돌 → 충돌한 것만 지문 전체 해시로 구분
    dup = {k for k, c in Counter(j['key'] for j in jobs).items() if c > 1}
    for j in jobs:
        if j['key'] in dup:
            j['key'] = hashlib.sha1((j['test'] + j['context']).encode()).hexdigest()[:16]
    return jobs, sorted(held_names)


RAW = os.path.join(ROOT, 'data/exam_raw')
EXAM_NAME = {'csat': '수능', 'mock': '평가원 모의평가', 'leet': 'LEET 언어이해', 'meet': 'MEET·DEET 언어추론', 'peet': 'PEET 언어추론'}
# 평가용(학습 제외): 시험마다 최신 학년도. 수능 2022·2023은 csatqa 평가용과 맞춘다(11-21 2차 수집으로 원본이 들어옴)
HELD_RAW = {'csat': {2022, 2023, 2026, 2027}, 'mock': {2027}, 'leet': {2027}, 'edu': {2027}, 'psat': {2026}}
EXAM_NAME.update({'edu': '교육청 전국연합학력평가 국어', 'psat': 'PSAT 언어논리'})
PSAT_Q = re.compile(r'(?m)^\s*문?\s*(\d{1,2})\s*\.\s')     # PSAT는 문항마다 제 지문 → 문항 1개 = 1세트
SET_HEAD = re.compile(r'\[\s*(\d+)\s*[～~∼\-－]\s*(\d+)\s*\]')
# LEET 2024·2025·MEET 2005~2008은 '['가 따로 떨어져 뽑힌다(11-20) → 머리말이 하나도 없을 때만 '숫자~숫자] 다음'으로 찾는다
SET_HEAD2 = re.compile(r'(?m)^\s*\[?\s*(\d+)\s*[～~∼\-－]\s*(\d+)\s*\]\s*다음')
STRUCT = """아래는 {exam} 시험지 PDF에서 뽑은 텍스트 중 [{a}~{b}]번 한 세트다. 줄바꿈·쪽 번호·머리글 같은 잡음이 섞여 있다.
지문(들)과 문항을 원문 그대로 분리해라. 내용을 바꾸거나 요약·보충하지 말고, 잡음과 잘못 끊긴 줄바꿈만 고친다.
그림·표는 텍스트로 남은 만큼만 둔다. 문항의 <보기>는 발문(stem)에 포함한다.
출력은 JSONL만. 첫 줄: {{"id": "context", "text": "지문 전체"}}
그다음 문항마다 한 줄: {{"id": 문항번호, "stem": "발문(보기 포함)", "options": ["① 내용 없이 선지1", ..., "선지5"]}}

{raw}"""


def two_col(page):
    """pdftotext -layout 한 쪽을 2단으로 보고 왼쪽 단 → 오른쪽 단 순서로 펼친다(공백 열이 가장 긴 자리가 단 경계)."""
    ls = page.split('\n')
    w = max((len(l) for l in ls), default=0)
    if w < 60:
        return page
    c = max(range(int(w * .35), int(w * .65)), key=lambda c: sum(len(l) <= c or l[c - 1:c + 1] == '  ' for l in ls))
    return '\n'.join(l[:c].rstrip() for l in ls) + '\n' + '\n'.join(l[c:].strip() for l in ls)


def bigr(s):
    s = re.sub(r'\s+', '', s)
    return {s[i:i + 2] for i in range(len(s) - 1)}


def load_raw(only=''):
    jobs, held = [], []
    for l in open(os.path.join(RAW, 'manifest.jsonl'), encoding='utf-8'):
        m = json.loads(l) if l.strip() else {}
        pdf, ans = m.get('pdf'), m.get('answer')
        if m.get('status') != 'ok' or not pdf or not ans or only not in pdf:
            continue
        pdf, ans = [p if os.path.isabs(p) else os.path.join(RAW, p) for p in (pdf, ans)]
        tag = '{} {} {} {}'.format(m['exam'], m['year'], m.get('session'), m.get('subject'))
        if int(m['year']) in HELD_RAW.get(m['exam'], ()):
            held.append(tag)
            continue
        ocr = os.path.splitext(pdf)[0] + '.ocr.txt'
        txt = open(ocr, encoding='utf-8').read() if os.path.exists(ocr) else subprocess.run(
            ['pdftotext', '-layout', pdf, '-'], capture_output=True, text=True).stdout
        if not os.path.exists(ocr):     # OCR(tesseract)는 이미 단 순서로 읽는다
            txt = '\n'.join(two_col(p) for p in txt.split('\f'))
        if len(re.findall(r'[가-힣]', txt)) < 3000:
            continue
        gold = {str(k): int(v) for k, v in json.load(open(ans)).items()}
        if m['exam'] == 'psat':
            # 지문 안의 '1. 2. 3.' 목록을 문항 머리로 잘못 잡으면 지문이 잘린다(11-22: PSAT 178세트 실패) →
            # '문 N.' 꼴이 충분히 있으면 그것만, 그리고 번호가 1씩 커지는 순서로만 받는다
            strict = re.compile(r'(?m)^\s*문\s*(\d{1,2})\s*\.')
            pat = strict if len(strict.findall(txt)) >= 10 else PSAT_Q
            hs, want = [], min(int(k) for k in gold)
            for h in pat.finditer(txt):
                n = int(h[1])
                if h[1] in gold and want <= n <= want + 2:      # 한두 번호가 안 잡혔어도 이어 간다
                    hs.append(h)
                    want = n + 1
        else:
            hs = list(SET_HEAD.finditer(txt)) or list(SET_HEAD2.finditer(txt))
        for i, h in enumerate(hs):
            a, b = (int(h[1]), int(h[1])) if m['exam'] == 'psat' else (int(h[1]), int(h[2]))
            if not (0 if m['exam'] == 'psat' else 1) <= b - a <= 7 or not all(str(n) in gold for n in range(a, b + 1)):
                continue
            raw = txt[h.start(): hs[i + 1].start() if i + 1 < len(hs) else len(txt)]
            if m['exam'] == 'psat' and any(w in raw[:200] for w in ('위 글', '윗글', '위의 글')):
                continue    # 앞 문항 지문을 가리키는 문항 — 문항 단위 분할에서는 지문이 없다(11-22, 버림)
            jobs.append({'key': hashlib.sha1((tag + h[0]).encode()).hexdigest()[:16], 'exam': EXAM_NAME[m['exam']],
                         'test': tag, 'raw': raw[:20000], 'range': (a, b), 'gold': gold})
    return jobs, held


MERGED = STRUCT.replace('출력은 JSONL만.', '그리고 문항마다 수험생에게 설명하듯 풀이를 쓴다: 지문의 근거를 짚고 정답 선지가 왜 맞는지와 헷갈리기 쉬운 오답 1~2개가 왜 틀린지 핵심만(4~8문장). '
                         '지문에 없는 배경지식을 근거로 쓰지 않고 공식 정답과 다른 결론을 내지 않는다. 풀이 마지막 줄은 반드시 "정답: 번호".\n출력은 JSONL만.').replace(
    '"options": ["① 내용 없이 선지1", ..., "선지5"]}}', '"options": ["① 내용 없이 선지1", ..., "선지5"], "a": "풀이 … 정답: ③"}}') + '\n\n공식 정답: {answers}'


def min_ctx(j):
    """PSAT은 논리 퍼즐·대화형처럼 지문이 짧은 문항이 많다(11-22 실측: 남은 PSAT 다수가 300자 미만) → 120자."""
    return 120 if j.get('exam', '').startswith('PSAT') else int(os.environ.get('EXAM_MIN_CTX', 300))


def structure_solve(j):
    """11-22 호출 합치기: 한 번에 지문·문항 정리와 풀이. 원문 검사를 못 넘으면 옛 방식(structure → solve)으로."""
    a, b = j['range']
    ans = ', '.join('{}번 {}'.format(n, CIRCLE[j['gold'][str(n)] - 1]) for n in range(a, b + 1))
    out, err = call_omo(MERGED.format(exam=j['exam'], a=a, b=b, raw=j['raw'], answers=ans), MODEL)
    ctx, qs, got = '', [], {}
    for line in (out or '').replace('```json', '').replace('```', '').splitlines():
        try:
            g = json.loads(line.strip())
        except ValueError:
            continue
        if g.get('id') == 'context':
            ctx = str(g.get('text', '')).strip()
        elif str(g.get('id')).isdigit() and str(g['id']) in j['gold'] and len(g.get('options') or []) == 5:
            q = {'question_number': str(g['id']), 'question': str(g.get('stem', '')).strip(), 'gold': str(j['gold'][str(g['id'])])}
            q.update({'option#%d' % (k + 1): re.sub(r'^[①-⑤]\s*', '', str(o)).strip() for k, o in enumerate(g['options'])})
            qs.append(q)
            if g.get('a'):
                got[str(g['id'])] = str(g['a']).strip()
    if len(ctx) >= min_ctx(j) and qs and len(bigr(ctx) & bigr(j['raw'])) >= .85 * len(bigr(ctx)):
        j2 = dict(j, context=ctx, qs=sorted(qs, key=lambda q: int(q['question_number'])))
        got, fixed = solve(j2, got)
        return j2, got, fixed
    j2 = structure(j)
    if j2 is None:
        return None, {}, 0
    got, fixed = solve(j2)
    return j2, got, fixed


def structure(j):
    """시험지 날글 한 세트 → 지문·문항. 지문이 원문과 다르면(2글자 검사 85% 미만) 버린다."""
    a, b = j['range']
    for _ in range(2):
        out, err = call_omo(STRUCT.format(exam=j['exam'], a=a, b=b, raw=j['raw']), MODEL)
        ctx, qs = '', []
        for line in (out or '').replace('```json', '').replace('```', '').splitlines():
            try:
                g = json.loads(line.strip())
            except ValueError:
                continue
            if g.get('id') == 'context':
                ctx = str(g.get('text', '')).strip()
            elif str(g.get('id')).isdigit() and str(g['id']) in j['gold'] and len(g.get('options') or []) == 5:
                q = {'question_number': str(g['id']), 'question': str(g.get('stem', '')).strip(),
                     'gold': str(j['gold'][str(g['id'])])}
                q.update({'option#%d' % (k + 1): re.sub(r'^[①-⑤]\s*', '', str(o)).strip() for k, o in enumerate(g['options'])})
                qs.append(q)
        rb = bigr(j['raw'])
        if len(ctx) >= min_ctx(j) and qs and len(bigr(ctx) & rb) >= .85 * len(bigr(ctx)):
            return dict(j, context=ctx, qs=sorted(qs, key=lambda q: int(q['question_number'])))
    return None


def parse(out):
    got = {}
    for line in (out or '').replace('```json', '').replace('```', '').splitlines():
        line = line.strip()
        if line.startswith('{'):
            try:
                g = json.loads(line)
                got[str(g['id']).strip()] = str(g['a']).strip()
            except (ValueError, KeyError, TypeError):
                pass
    return got


def row(j, got):
    turns, bad = [], []
    for q in j['qs']:
        n = str(q['question_number'])
        a = got.get(n, '')
        m = re.search(r'정답\s*[:：]\s*([①②③④⑤1-5])', a.splitlines()[-1] if a else '')
        ans = None if not m else (CIRCLE.index(m[1]) + 1 if m[1] in CIRCLE else int(m[1]))
        if ans != int(q['gold']) or re.search(r'https?://', a):
            bad.append(n)
            continue
        body = '{}\n{}'.format(str(q['question']).strip(), opts(q))
        if not turns:
            body = '다음 글을 읽고 물음에 답하시오.\n\n{}\n\n{}'.format(j['context'], body)
        turns.append({'q': body, 'a': a})
    return turns, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src', choices=['csat', 'raw'])
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--pilot', type=int, default=0)
    ap.add_argument('--shard', default='')
    ap.add_argument('--merged', action='store_true', help='정리와 풀이를 한 번 호출로 (11-22)')
    ap.add_argument('--from-end', action='store_true', help='남은 세트를 뒤에서부터 (시범이 본 생성과 안 겹치게)')
    ap.add_argument('--max-jobs', type=int, default=0)
    ap.add_argument('--key', default='', help='이 키 세트만 (재시도용)')
    ap.add_argument('--only', default='', help='raw: PDF 경로에 이 글자가 든 시험지만 (OCR 시범)')
    ap.add_argument('--slots-file', default='')
    ap.add_argument('--redo', action='store_true', help='이미 만든 결과에서 버려진 문항·탈락 지문만 다시 풀어 <이름>.redo.jsonl에 씀')
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    jobs, held = load_csat() if a.src == 'csat' else load_raw(a.only)
    json.dump(held, open(os.path.join(OUT, a.src + '_heldout.json'), 'w'), ensure_ascii=False, indent=1)
    name = a.src + ('_pilot' if a.pilot else '')
    out_p, rej_p = os.path.join(OUT, name + '.jsonl'), os.path.join(OUT, name + '.rej.jsonl')
    done = set()
    for p in (out_p, rej_p):
        if os.path.exists(p):
            done |= {json.loads(l)['key'] for l in open(p, encoding='utf-8') if l.strip()}
    if a.redo:
        need = set()
        if os.path.exists(out_p):
            need |= {r['key'] for r in map(json.loads, open(out_p, encoding='utf-8')) if r.get('dropped_q')}
        if os.path.exists(rej_p):
            need |= {json.loads(l)['key'] for l in open(rej_p, encoding='utf-8') if l.strip()}
        redo_p = os.path.join(OUT, name + '.redo.jsonl')
        if os.path.exists(redo_p):
            for l in open(redo_p, encoding='utf-8'):
                need.discard(json.loads(l)['key'])
        jobs = [j for j in jobs if j['key'] in need]
        out_p = redo_p
    else:
        # 옛 충돌 키로 이미 쓴 행은 키가 달라졌으니 지문 본문으로 '이미 함'을 판단한다
        seen = set()
        if os.path.exists(out_p):
            seen = {json.loads(l)['turns'][0]['q'] for l in open(out_p, encoding='utf-8') if l.strip()}
        jobs = [j for j in jobs if j['key'] not in done
                and not (j.get('context') and any(j['context'] in q for q in seen if q.startswith('다음 글을 읽고')))]
        # 11-22 PSAT 분할 수정으로 키가 바뀜 → 이미 만든 PSAT 행의 지문이 이 원문 덩어리에 들어 있으면(2글자 85%) 다시 만들지 않는다
        if os.path.exists(out_p) and any(j['test'].startswith('psat') for j in jobs):
            old = [bigr(json.loads(l)['turns'][0]['q']) for l in open(out_p, encoding='utf-8')
                   if json.loads(l).get('test', '').startswith('psat')]
            def covered(j):
                rb = bigr(j['raw'])
                return any(len(o & rb) >= .85 * len(o) for o in old if o)
            jobs = [j for j in jobs if not (j['test'].startswith('psat') and covered(j))]
    if a.key:
        jobs = [j for j in jobs if j['key'] == a.key]
    if a.shard:
        si, sn = map(int, a.shard.split('/'))
        jobs = [j for j in jobs if int(j['key'], 16) % sn == si]
    if a.from_end:
        jobs = jobs[::-1]
    if a.pilot:
        jobs = jobs[:a.pilot]
    if a.max_jobs:      # 본 결과 파일에 쓰면서 앞에서 N세트만 (남은 세트 시범, 11-22)
        jobs = jobs[:a.max_jobs]
    print('{} · 지문 {:,} · 이미 {:,} · 평가용으로 뺀 시험 {}개'.format(name, len(jobs), len(done), len(held)), flush=True)
    fo, fr = open(out_p, 'a', encoding='utf-8'), open(rej_p, 'a', encoding='utf-8')
    st = {'ok': 0, 'rej': 0, 'qok': 0, 'qbad': 0, 'noreply': 0, 'done': 0, 'active': 0}
    lock, cond, t0 = threading.Lock(), threading.Condition(), time.time()

    def slots():
        try:
            return max(0, min(a.workers, int(open(a.slots_file).read().strip()))) if a.slots_file else a.workers
        except (OSError, ValueError):
            return a.workers

    def work(j):
        with cond:
            while st['active'] >= slots():
                cond.wait(15)
            st['active'] += 1
        try:
            if 'raw' in j and a.merged:
                j, got, fixed = structure_solve(j)
                if j is None:
                    raise StopIteration
            elif 'raw' in j:
                j = structure(j)
                if j is None:
                    got, fixed = {}, 0
                    raise StopIteration
                got, fixed = solve(j)
            else:
                got, fixed = solve(j)
        except StopIteration:
            pass
            st['fixed'] = st.get('fixed', 0) + fixed
        finally:
            with cond:
                st['active'] -= 1
                cond.notify_all()
        with lock:
            if not got:
                st['noreply'] += 1
            else:
                turns, bad = row(j, got)
                st['qok'] += len(turns)
                st['qbad'] += len(bad)
                if turns:
                    fo.write(json.dumps({'kind': 'exam', 'source': 'exam-' + a.src, 'test': j['test'], 'key': j['key'],
                                         'turns': turns, 'dropped_q': bad}, ensure_ascii=False) + '\n')
                    st['ok'] += 1
                else:
                    fr.write(json.dumps({'key': j['key'], 'why': '모든 문항 정답 불일치', 'bad': bad}, ensure_ascii=False) + '\n')
                    st['rej'] += 1
                fo.flush()
                fr.flush()
            st['done'] += 1
            print('EXAM {} {}/{} · 지문 통과 {} · 문항 통과 {} · 다시 풀어 맞힘 {} · 정답 불일치 {} · 응답 없음 {} · {:.0f}분'.format(
                a.src, st['done'], len(jobs), st['ok'], st['qok'], st.get('fixed', 0), st['qbad'], st['noreply'],
                (time.time() - t0) / 60), flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, jobs))
    print('EXTRA_DONE exam {} · 통과 {} · 탈락 {} · 응답 없음 {}'.format(a.src, st['ok'], st['rej'], st['noreply']), flush=True)


if __name__ == '__main__':
    main()
