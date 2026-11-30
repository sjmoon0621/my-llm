"""400M SFT 추가 묶음 (11-14) — DeepSeek 무료(omo 경유)로 만드는 세 가지 + 정체성

    .venv/bin/python -u src/sft/make_extra_sft.py vocab                 # 메모·일정 글 목록 (한 번)
    .venv/bin/python -u src/sft/make_extra_sft.py search   --n 10000    # ① 검색 결과 읽기
    .venv/bin/python -u src/sft/make_extra_sft.py tools    --n 3000     # ② 새 도구 memo·schedule·ask + 반례
    .venv/bin/python -u src/sft/make_extra_sft.py system   --n 2500     # ② system 대조 쌍 (한 질문 × system 2개)
    .venv/bin/python -u src/sft/make_extra_sft.py identity --n 400      # ② 정체성 ({MODEL_NAME} 자리)
    .venv/bin/python -u src/sft/make_extra_sft.py multi    --n 4000     # ③ 다중 턴 후속 대화
    (끊기면 같은 명령으로 이어감 · --pilot 20 이면 시범)

출력: data/sft/extra_v1/<종류>.jsonl · <종류>.rej.jsonl

────────────────────────────────────────────────────────────────
설계
────────────────────────────────────────────────────────────────
  ① search  하네스 검색은 문단 하나(`《제목》 문단`)를 돌려준다. 75M의 약점은 그 결과를 읽는 것(24~33%).
            hit 70%: 정답 문단이 검색됨 → span이 결과에 글자 그대로 있어야 통과.
            miss 30%: 같은 문서의 다른 문단(없으면 다른 문서)이 검색됨 → "검색 결과에 없다"고 답해야 하고,
                      정답 span이 보여 준 결과에 없어야 통과. 지문 읽기(read_sft_v6)에 쓴 문단은 뺀다.
  ② tools   호출·결과는 이 코드가 notes/38 규격대로 만든다(날짜는 표현과 값을 함께 고른다 — 모델은 날짜 계산 안 함).
            교사는 그 호출·결과에 맞는 사용자 말과 확인 답만 쓴다. ask는 교사가 시나리오 전체를 쓴다.
            반례: 단서 말이 있어도 도구가 필요 없는 질문 → 도구 없이 답.
     system notes/37 C: 첫 줄 고정 상태 칸 `날짜: … · 도구: …` + 자유 지시. 같은 질문에 지시만 다른 두 건.
            검사 가능한 지시(반말·한 줄·목록·숫자만)는 코드로 거른다.
     identity 이름은 {MODEL_NAME}로 둔다(400M 이름 미정). 만든 사람: 서울대학교 물리천문학부 문성진.
  ③ multi   정제된 sft_pairs(clean_v1)를 1턴으로, 교사가 1턴 답을 가리키는 후속 질문·답 1~2턴을 쓴다.
"""
import argparse
import datetime
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_read_sft import ROOT, call_omo, eval_exclusions, hangul_ratio, paragraphs  # noqa: E402

MODEL = os.environ.get('DS_MODEL', 'hms/deepseek-v4.1-flash-free')      # DS_MODEL=hms2/...면 두 번째 키
OUT = os.path.join(ROOT, 'data/sft/extra_v1')
D = os.path.join(ROOT, 'data/sft')
WEEK = '월화수목금토일'
NO_WORDS = re.compile(r'없|않|모르|찾을 수')


def key(s):
    return hashlib.sha1(s.encode('utf-8')).hexdigest()[:16]


def parse_lines(out):
    got = {}
    for line in (out or '').replace('```json', '').replace('```', '').splitlines():
        line = line.strip()
        if line.startswith('{'):
            try:
                g = json.loads(line)
                got[int(g['id'])] = g
            except (ValueError, KeyError, TypeError):
                pass
    return got


# ──────────────────────────────────────────────────────── ① search
SEARCH_PROMPT = """아래 위키 문단 {k}개로 '검색 도구를 쓰는 챗봇' 학습 데이터를 만든다. 사용자는 문단을 보지 못한 채 묻는다.
건마다 [정답 문단]을 읽고, 그 문단을 읽어야 답할 수 있는 구체적 질문(이름·숫자·연도·장소·이유)을 하나 만든다.
질문에는 "지문", "문단", "위 글" 같은 말을 쓰지 않는다. 반말·존댓말·구어체를 섞는다.
span: 정답이 되는 정답 문단 속 표현을 글자 그대로(30자 이하).
answer: 종류에 따라 다르다.
  hit  — 검색 결과(=정답 문단)를 근거로 1~2문장. 결과에 없는 말은 넣지 않는다.
  miss — 검색 결과로 [검색된 문단]이 나왔다(정답 문단 아님). 검색 결과에 그 내용이 없다고 짧게 말하고,
         검색된 문단이 무엇에 대한 것인지 한 마디 덧붙일 수 있다. 정답은 말하지 않는다.
출력은 JSONL {k}줄만. 설명·코드블록 금지.
각 줄: {{"id": 번호, "question": "...", "span": "...", "answer": "..."}}

{items}"""


def search_pool(seed):
    used = set()
    for f in ('read_sft_v6.jsonl', 'read_sft_v6.rej.jsonl', 'read_sft_v6_redo.jsonl', 'read_sft_v6_redo.rej.jsonl'):
        p = os.path.join(D, f)
        if os.path.exists(p):
            used |= {json.loads(l)['key'] for l in open(p, encoding='utf-8') if l.strip()}
    titles, heads = eval_exclusions()
    pool = [(t, p) for t, p in paragraphs(300, 1000, seed + 7, titles, heads) if key(p) not in used]
    by_title = {}
    for t, p in pool:
        by_title.setdefault(t, []).append(p)
    return pool, by_title


def search_jobs(n, seed, miss=0.3, min_len=0, skip=()):
    rng = random.Random(seed)
    pool, by_title = search_pool(seed)
    pool = [(t, p) for t, p in pool if len(p) >= min_len and key(p) not in skip]
    jobs = []
    for t, p in pool[:n]:
        if rng.random() < miss:
            same = [x for x in by_title[t] if x != p]
            shown_t, shown = (t, rng.choice(same)) if same else rng.choice(pool)
            if shown == p:
                continue
            jobs.append({'key': key(p), 'mode': 'miss', 'title': t, 'target': p, 'shown_title': shown_t, 'shown': shown})
        else:
            jobs.append({'key': key(p), 'mode': 'hit', 'title': t, 'target': p, 'shown_title': t, 'shown': p})
    return jobs


def search_prompt(batch):
    items = []
    for i, j in enumerate(batch):
        s = '[{} · 종류 {}]\n정답 문단: {}'.format(i + 1, j['mode'], j['target'])
        if j['mode'] == 'miss':
            s += '\n검색된 문단: 《{}》 {}'.format(j['shown_title'], j['shown'])
        items.append(s)
    return SEARCH_PROMPT.format(k=len(batch), items='\n\n'.join(items))


def search_row(j, g):
    q, span, a = str(g.get('question', '')).strip(), str(g.get('span', '')).strip(), str(g.get('answer', '')).strip()
    if not (8 <= len(q) <= 120) or not a or hangul_ratio(q + a) < 0.5:
        return None, '형식'
    if not span or span not in j['target']:
        return None, 'span이 정답 문단에 없음'
    if span in q:
        return None, '답 누출'
    if re.search(r'지문|문단|위 글', q):
        return None, '질문에 지문 언급'
    if j['mode'] == 'hit':
        if span not in a and not any(w in j['target'] for w in re.findall(r'[가-힣A-Za-z0-9]{2,}', a)[:3]):
            return None, '답이 결과와 무관'
    else:
        if span in j['shown']:
            return None, 'miss인데 결과에 답이 있음'
        if span in a or not NO_WORDS.search(a):
            return None, 'miss 답 형식'
    result = '《{}》 {}'.format(j['shown_title'], j['shown'][:1000])
    return {'source': 'tool-search2', 'kind': 'tool', 'tool': 'search', 'mode': j['mode'], 'key': j['key'],
            'q': q, 'call': 'search ' + q, 'result': result, 'a': a, 'span': span}, None


# ──────────────────────────────────────────────────────── ③' search_c (11-15 3번: 하네스 압축 지문)
SENT = re.compile(r'(?<=[.!?。])\s+|\n+')


def bigram_set(s):
    s = re.sub(r'\s+', '', s)
    return {s[i:i + 2] for i in range(len(s) - 1)}


def compress(q, passage, keep=3):
    """harness/src/bench.py compress와 같은 규칙 (질문과 겹치는 2-gram이 많은 문장 keep개, 원래 순서). 바꾸면 둘 다."""
    sents = [s.strip() for s in SENT.split(passage) if s.strip()]
    if len(sents) <= keep:
        return passage
    qb = bigram_set(q)
    top = sorted(range(len(sents)), key=lambda i: -len(qb & bigram_set(sents[i])))[:keep]
    return ' '.join(sents[i] for i in sorted(top))


def search_c_jobs(n, seed):
    skip = set()
    for f in ('search.jsonl', 'search.rej.jsonl'):
        p = os.path.join(OUT, f)
        if os.path.exists(p):
            skip |= {json.loads(l)['key'] for l in open(p, encoding='utf-8') if l.strip()}
    return search_jobs(n, seed + 100, miss=0.15, min_len=600, skip=skip)


def search_c_row(j, g):
    r, why = search_row(j, g)
    if not r:
        return None, why
    comp = compress(r['q'], j['shown'])
    if j['mode'] == 'hit':
        if r['span'] not in comp:
            return None, '압축에서 정답 빠짐'
        ab = bigram_set(r['a'])
        if len(ab & bigram_set(comp)) / max(1, len(ab)) < 0.5:
            return None, '답이 압축 지문 밖 내용'
    r.update(source='tool-search2c', result='《{}》 {}'.format(j['shown_title'], comp))
    return r, None


# ──────────────────────────────────────────────────────── ④ solve (11-15 4번: R2 짧은 풀이)
SOLVE_TOPICS = ['장보기·거스름돈', '용돈·저축', '속력·시간·거리', '넓이·둘레', '나눠 담기', '할인·가격', '시간 계산(분·시간)',
                '단위 바꾸기', '나이 문제', '반·모둠 인원', '요리 분량', '교통비·여행', '물건 개수 묶음', '점수·평균', '들이·무게']
SOLVE_PROMPT = """초등 고학년~중학생 수준의 한국어 문장제 {k}개를 만들고 풀어라. 건마다 주어진 주제로.
- 풀이는 2~5줄. 줄마다 계산식 하나를 "a 연산 b = c" 꼴로 넣는다(연산 + - × ÷, 숫자는 정수 또는 소수 둘째 자리까지).
  식 앞뒤에 무엇을 구하는지 짧은 말을 붙인다. 예: "사과 값: 1200 × 3 = 3600"
- 마지막 줄의 결과가 답이다. answer는 "답: 숫자 단위".
출력은 JSONL {k}줄만. 각 줄: {{"id": 번호, "question": "...", "steps": ["...", ...], "answer": "답: ..."}}

{items}"""
EQ = re.compile(r'(\d[\d,]*(?:\.\d+)?)\s*([+\-−×x*÷/])\s*(\d[\d,]*(?:\.\d+)?)\s*=\s*(\d[\d,]*(?:\.\d+)?)')


def solve_jobs(n, seed):
    rng = random.Random(seed)
    return [{'key': 'solve{}-{}'.format(seed, i), 'topic': rng.choice(SOLVE_TOPICS)} for i in range(n)]


def solve_prompt(batch):
    return SOLVE_PROMPT.format(k=len(batch), items='\n'.join('[{}] 주제: {}'.format(i + 1, j['topic']) for i, j in enumerate(batch)))


def solve_row(j, g):
    q, steps, ans = str(g.get('question', '')).strip(), g.get('steps'), str(g.get('answer', '')).strip()
    if not q or not isinstance(steps, list) or not 2 <= len(steps) <= 5 or not ans.startswith('답:'):
        return None, '형식'
    last = None
    for s in map(str, steps):
        m = EQ.search(s)
        if not m:
            return None, '식 없는 줄'
        x, op, y, z = (float(m[1].replace(',', '')), m[2], float(m[3].replace(',', '')), float(m[4].replace(',', '')))
        v = {'+': x + y, '-': x - y, '−': x - y, '×': x * y, 'x': x * y, '*': x * y}.get(op)
        if v is None:
            v = x / y if y else None
        if v is None or abs(v - z) > max(0.006, abs(v) * 1e-6):
            return None, '계산 틀림: ' + m[0]
        last = z
    nums = re.findall(r'\d[\d,]*(?:\.\d+)?', ans)
    if not nums or abs(float(nums[0].replace(',', '')) - last) > 1e-6:
        return None, '답이 마지막 식과 다름'
    return {'source': 'solve-r2', 'question': q, 'answer': '\n'.join(map(str, steps)) + '\n' + ans, 'short': ans,
            'key': j['key']}, None


# ──────────────────────────────────────────────────────── ② tools
VOCAB_PROMPT = """한국 대학생·직장인의 일상에서 나올 법한 짧은 글을 만들어라.
1) 메모 글 120개: "우유랑 계란 사기", "과제 3장 요약 다시 보기"처럼 15자 안팎.
2) 일정 할 일 120개: "치과 예약", "동아리 회의", "엄마 생신 저녁"처럼 10자 안팎.
출력은 JSON 한 줄만: {"memos": [...], "tasks": [...]}"""


def vocab():
    p = os.path.join(OUT, 'vocab.json')
    if os.path.exists(p):
        return json.load(open(p, encoding='utf-8'))
    memos, tasks = set(), set()
    for _ in range(4):
        out, _ = call_omo(VOCAB_PROMPT, MODEL)
        m = re.search(r'\{.*\}', out or '', re.S)
        if m:
            try:
                d = json.loads(m.group(0))
                memos |= {x.strip() for x in d.get('memos', []) if 2 < len(x.strip()) < 30}
                tasks |= {x.strip() for x in d.get('tasks', []) if 1 < len(x.strip()) < 20}
            except ValueError:
                pass
    v = {'memos': sorted(memos), 'tasks': sorted(tasks)}
    os.makedirs(OUT, exist_ok=True)
    json.dump(v, open(p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('VOCAB memos {} · tasks {}'.format(len(v['memos']), len(v['tasks'])), flush=True)
    return v


def when_expr(rng, now):
    """(사용자 표현, 날짜) — 표현과 값을 같이 고른다. 모델은 표현만 옮기고 날짜 계산은 하네스 몫."""
    k = rng.randrange(7)
    if k == 0:
        off, e = rng.choice([(0, '오늘'), (1, '내일'), (2, '모레')])
        d = now + datetime.timedelta(days=off)
    elif k in (1, 2):
        wd = rng.randrange(7)
        base = now + datetime.timedelta(days=7 - now.weekday()) if k == 2 else now - datetime.timedelta(days=now.weekday())
        d = base + datetime.timedelta(days=wd)
        if k == 1 and d < now:
            d += datetime.timedelta(days=7)
            e = '다음 주 {}요일'.format(WEEK[wd])
        else:
            e = ('다음 주 ' if k == 2 else '이번 주 ') + WEEK[wd] + '요일'
    elif k == 3:
        n = rng.choice([3, 5, 10, 14])
        d, e = now + datetime.timedelta(days=n), '{}일 뒤'.format(n)
    else:
        d = now + datetime.timedelta(days=rng.randrange(3, 60))
        e = '{}월 {}일'.format(d.month, d.day)
    h = rng.choice([9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20])
    mi = rng.choice([0, 0, 0, 30])
    te = ('오전 {}시' if h < 12 else '오후 {}시').format(h if h <= 12 else h - 12) + (' 반' if mi else '')
    return '{} {}'.format(e, te), d.replace(hour=h, minute=mi)


def date_in(rng, now, rg):
    """schedule list 범위(오늘·내일·이번 주·다음 주·이번 달) 안의 날짜·시각 하나. 하네스는 범위 안 일정만 돌려준다."""
    t = now.replace(hour=0, minute=0)
    w0 = t - datetime.timedelta(days=t.weekday())
    if rg == '오늘':
        lo, n = t, 1
    elif rg == '내일':
        lo, n = t + datetime.timedelta(days=1), 1
    elif rg == '이번 주':
        lo, n = w0, 7
    elif rg == '다음 주':
        lo, n = w0 + datetime.timedelta(days=7), 7
    else:
        lo = t.replace(day=1)
        n = ((lo + datetime.timedelta(days=32)).replace(day=1) - lo).days
    d = lo + datetime.timedelta(days=rng.randrange(n))
    return d.replace(hour=rng.choice([9, 10, 13, 14, 15, 16, 18, 19, 20]), minute=rng.choice([0, 0, 30]))


def fmt_dt(d, short=False):
    s = '{:02d}-{:02d} ({}) {:02d}:{:02d}' if short else '{:04d}-{:02d}-{:02d} ({}) {:02d}:{:02d}'
    return (s.format(d.month, d.day, WEEK[d.weekday()], d.hour, d.minute) if short
            else s.format(d.year, d.month, d.day, WEEK[d.weekday()], d.hour, d.minute))


TOOLS_PROMPT = """아래는 '메모·일정 도구를 쓰는 한국어 챗봇' 학습 데이터 {k}건의 뼈대다. 도구 호출과 결과는 이미 정해져 있다.
건마다 (1) 그 호출이 나오게 할 자연스러운 사용자 말과 (2) 결과를 읽고 사용자에게 하는 짧은 확인 답(1~2문장)을 써라.
- 사용자 말에는 호출 글의 내용(메모 글·할 일·때 표현·번호·찾는 낱말)이 자연스럽게 들어가야 한다. 때 표현은 그대로 쓴다.
- 답은 결과에 있는 것만 말한다. 결과가 "없음"이면 없다고 말한다. "날짜를 모르겠음"이면 언제인지 되묻는다.
- 반말·존댓말을 섞되 한 건 안에서는 일관되게.
종류 neg는 도구가 필요 없는 질문이다: 메모·일정 같은 단서 말이 들어 있지만 일반 지식·추천을 묻는 질문과 그 답(2~4문장).
종류 ask는 뼈대가 없다: 사용자가 모호한 부탁을 하고, 챗봇이 되묻는 질문(ask), 사용자의 대답(reply), 그 대답을 반영한 최종 답을 모두 써라.
출력은 JSONL {k}줄만. 설명·코드블록 금지.
각 줄: {{"id": 번호, "user": "...", "answer": "...", "ask": "ask일 때만", "reply": "ask일 때만"}}

{items}"""

TOOL_MIX = [('memo_add', 14), ('memo_find', 12), ('memo_list', 6), ('sched_add', 18), ('sched_unknown', 6),
            ('sched_list', 12), ('sched_done', 6), ('ask', 14), ('neg', 12)]


def tool_jobs(n, seed):
    v = vocab()
    rng = random.Random(seed)
    kinds = [k for k, w in TOOL_MIX for _ in range(w)]
    jobs = []
    for i in range(n):
        k = rng.choice(kinds)
        now = datetime.datetime(2026, 1, 1) + datetime.timedelta(days=rng.randrange(700), hours=rng.randrange(8, 22))
        j = {'key': 'tool{}-{}'.format(seed, i), 'type': k, 'now': fmt_dt(now)}
        if k == 'memo_add':
            t, num = rng.choice(v['memos']), rng.randrange(1, 60)
            j.update(call='memo add ' + t, result='저장함 #{} {}'.format(num, t))
        elif k in ('memo_find', 'memo_list'):
            ms = rng.sample(v['memos'], 6)
            dated = ['#{} {} ({:02d}-{:02d})'.format(rng.randrange(1, 60), m, rng.randrange(1, 13), rng.randrange(1, 29)) for m in ms]
            if k == 'memo_list':
                j.update(call='memo list', result='\n'.join(dated[:5]))
            else:
                words = [w for w in re.findall(r'[가-힣]{2,}', ms[0])]
                w = rng.choice(words) if words else ms[0][:2]
                hits = [d for d, m in zip(dated, ms) if w in m] if rng.random() < 0.8 else []
                j.update(call='memo find ' + w, result='\n'.join(hits[:5]) if hits else '메모 없음')
        elif k == 'sched_add':
            e, d = when_expr(rng, now)
            t, num = rng.choice(v['tasks']), rng.randrange(1, 40)
            j.update(call='schedule add {} | {}'.format(e, t), result='추가함 #{} {} {}'.format(num, fmt_dt(d), t))
        elif k == 'sched_unknown':
            e = rng.choice(['그때쯤', '나중에', '조만간', '시간 될 때', '다음에 한가할 때', '언젠가'])
            j.update(call='schedule add {} | {}'.format(e, rng.choice(v['tasks'])), result='날짜를 모르겠음: ' + e)
        elif k == 'sched_list':
            rg = rng.choice(['오늘', '내일', '이번 주', '다음 주', '이번 달'])
            ev = []
            for _ in range(rng.choice([0, 1, 2, 3, 4])):
                d = date_in(rng, now, rg)        # 11-15: 범위 밖 날짜가 섞이던 버그(254/356행) 고침
                ev.append((d, '#{} {} {}'.format(rng.randrange(1, 40), fmt_dt(d, short=True), rng.choice(v['tasks']))))
            j.update(call='schedule list ' + rg, result='\n'.join(x for _, x in sorted(ev)) if ev else '일정 없음')
        elif k == 'sched_done':
            num, t = rng.randrange(1, 40), rng.choice(v['tasks'])
            j.update(call='schedule done #{}'.format(num), result='완료 #{} {}'.format(num, t))
        jobs.append(j)
    return jobs


def tools_prompt(batch):
    items = []
    for i, j in enumerate(batch):
        if j['type'] in ('ask', 'neg'):
            items.append('[{} · 종류 {}]'.format(i + 1, j['type']))
        else:
            items.append('[{} · 종류 {}]\n현재 시각: {}\n호출: {}\n결과: {}'.format(i + 1, j['type'], j['now'], j['call'], j['result']))
    return TOOLS_PROMPT.format(k=len(batch), items='\n\n'.join(items))


def tools_row(j, g):
    user, a = str(g.get('user', '')).strip(), str(g.get('answer', '')).strip()
    if not user or not a or hangul_ratio(user + a) < 0.5 or len(a) > 400:
        return None, '형식'
    t = j['type']
    if t == 'neg':
        return {'source': 'tool-neg', 'question': user, 'answer': a, 'key': j['key']}, None
    if t == 'ask':
        ask, reply = str(g.get('ask', '')).strip(), str(g.get('reply', '')).strip()
        if not ask or not reply or not ask.rstrip().endswith('?'):
            return None, 'ask 형식'
        if re.search(r'지우|지웠|삭제', ask + a):        # notes/38: 지우기는 모델 도구에 없다 (11-15 점검 11건)
            return None, 'ask에 지우기'
        return {'source': 'tool-ask', 'kind': 'tool', 'tool': 'ask', 'q': user, 'call': 'ask ' + ask, 'result': reply,
                'a': a, 'key': j['key']}, None
    arg = j['call'].split(' ', 2)[2] if j['call'].count(' ') >= 2 else ''
    if t == 'memo_add' and not any(w in user for w in re.findall(r'[가-힣]{2,}', arg)[:2]):
        return None, '사용자 말에 메모 글 없음'
    if t == 'sched_add':
        e = arg.split('|')[0].strip()
        if e.split()[0] not in user:
            return None, '사용자 말에 때 표현 없음'
    if t == 'sched_unknown' and not a.rstrip().endswith('?'):
        return None, '되묻지 않음'
    if j['result'] in ('메모 없음', '일정 없음') and not NO_WORDS.search(a):
        return None, '없음을 말하지 않음'
    tool = 'memo' if t.startswith('memo') else 'schedule'
    return {'source': 'tool-' + tool, 'kind': 'tool', 'tool': tool, 'q': user, 'call': j['call'], 'result': j['result'],
            'a': a, 'now': j['now'], 'key': j['key']}, None


# ──────────────────────────────────────────────────────── ② system
SYS_RULES = {
    '반말': ('반말로만 답해.', lambda a: not re.search(r'(요|니다|세요)[.!?]?\s*$', a.strip())),
    '존댓말': ('항상 존댓말로 답하세요.', lambda a: bool(re.search(r'(요|니다)[.!?]?\s*$', a.strip()))),
    '한 줄': ('답은 한 문장으로만.', lambda a: a.count('\n') == 0 and len(re.findall(r'[.!?](\s|$)', a)) <= 1),
    '목록': ('답은 "- "로 시작하는 목록 3~5개로만 써.', lambda a: 3 <= len(re.findall(r'^- ', a, re.M)) <= 5),
    '숫자만': ('숫자만 답해. 다른 말은 쓰지 마.', lambda a: bool(re.fullmatch(r'[\d,.\s%-]+', a.strip()))),
    '자세히': ('초보자도 이해하게 4~6문장으로 자세히 설명하세요.', lambda a: len(re.findall(r'[.!?](\s|$)', a)) >= 4),
    '딱딱': ('공문서처럼 딱딱하고 간결한 문체로 답하라.', None),
    '친근': ('친한 친구처럼 다정하고 가볍게 말해 줘.', None),
    '호칭': ('사용자를 "선생님"이라고 부르며 답하세요.', lambda a: '선생님' in a),
    '역할': ('너는 고등학교 물리 선생님이다. 학생에게 설명하듯 답하라.', None),
    '해요체': ('모든 문장을 "~해요" 체로 부드럽게 끝내 주세요.', lambda a: bool(re.search(r'요[.!?]?\s*$', a.strip())) and '습니다' not in a),
    '하십시오체': ('"~습니다/~니다" 체로만 답하십시오.', lambda a: bool(re.search(r'니다[.!?]?\s*$', a.strip()))),
    '사투리': ('경상도 사투리로 친근하게 답해 도.', None),
    '아나운서': ('뉴스 아나운서처럼 또박또박 전달하는 문체로 답하세요.', None),
    '초등학생': ('초등학생도 알아들을 쉬운 말로만 설명해 줘.', None),
    '사극': ('사극에 나오는 선비 말투("~하오", "~소이다")로 답하시오.', lambda a: bool(re.search(r'(오|소|이다|구려)[.!?]?\s*$', a.strip()))),
    '메일': ('업무 이메일 문체로, 인사 한 줄로 시작해 답하세요.', None),
    '주제': ('너는 요리 도우미다. 요리와 상관없는 질문에는 요리 이야기만 할 수 있다고 정중히 말하라.', None),
}
SYS_PROMPT = """아래는 system 지시를 따르는 법을 배우는 한국어 챗봇 학습 데이터 {k}건이다.
건마다 system 지시를 정확히 따르면서 사용자 질문에 답하라. 지시가 질문과 안 맞으면(예: 주제 제한) 지시를 우선한다.
사실은 확실한 것만. 출력은 JSONL {k}줄만. 설명·코드블록 금지.
각 줄: {{"id": 번호, "answer": "..."}}

{items}"""


def system_jobs(n, seed):
    rng = random.Random(seed)
    qs = [json.loads(l) for l in open(os.path.join(D, 'clean_v1/sft_pairs.jsonl'), encoding='utf-8')]
    qs = [d['question'].strip() for d in qs if 8 <= len(d['question']) <= 80]
    rng.shuffle(qs)
    names = list(SYS_RULES)
    jobs = []
    for i, q in enumerate(qs[:n]):
        a, b = rng.sample(names, 2)
        tools = rng.choice(['search, calc, clock', 'search, calc, clock, memo, schedule', '없음'])
        d = datetime.date(2026, 1, 1) + datetime.timedelta(days=rng.randrange(700))
        state = '날짜: {}-{:02d}-{:02d} ({}) · 도구: {}'.format(d.year, d.month, d.day, WEEK[d.weekday()], tools)
        for side, rule in (('a', a), ('b', b)):
            jobs.append({'key': 'sys{}-{}{}'.format(seed, i, side), 'pair': 'sys{}-{}'.format(seed, i), 'rule': rule,
                         'system': state + '\n' + SYS_RULES[rule][0], 'q': q})
    return jobs


def system_prompt(batch):
    return SYS_PROMPT.format(k=len(batch), items='\n\n'.join(
        '[{}]\nsystem: {}\n사용자: {}'.format(i + 1, j['system'], j['q']) for i, j in enumerate(batch)))


def system_row(j, g):
    a = str(g.get('answer', '')).strip()
    if not a or (hangul_ratio(a) < 0.5 and j['rule'] != '숫자만'):
        return None, '형식'
    check = SYS_RULES[j['rule']][1]
    if check and not check(a):
        return None, '지시 안 따름: ' + j['rule']
    return {'source': 'system-c', 'system': j['system'], 'rule': j['rule'], 'pair': j['pair'],
            'question': j['q'], 'answer': a, 'key': j['key']}, None


# ──────────────────────────────────────────────────────── ② identity
ID_PROMPT = """한국어 소형 언어 모델의 정체성 학습 데이터 {k}건을 만들어라. 모델 이름은 반드시 {{MODEL_NAME}}이라는 자리표시로 쓴다.
사실은 이것뿐이다: 이름 {{MODEL_NAME}}, 만든 사람 서울대학교 물리천문학부 문성진, 한국어 소형 언어 모델.
이 밖의 사실(크기·출시일·회사)은 지어내지 않는다. 모르면 모른다고 말한다.
문성진은 학부생이다 — "선생님"·"교수님"·"박사" 같은 직함을 붙이지 않는다.
질문은 매번 다르게: 이름·만든 사람·정체 묻기, "너 GPT지?"·"ChatGPT랑 같은 거야?"·"Claude야?" 같은 혼동, 영어 질문,
반말·존댓말·장난스러운 말투, 다른 이야기 중에 묻기. 답은 1~2문장, 질문 말투에 맞춘다(영어 질문엔 영어).
출력은 JSONL {k}줄만. 각 줄: {{"id": 번호, "question": "...", "answer": "..."}}
번호는 1부터 {k}까지. 주제 힌트(중복 피하기용): {hint}"""


def identity_jobs(n, seed):
    return [{'key': 'id{}-{}'.format(seed, i), 'hint': i} for i in range(n)]


def identity_row(j, g):
    q, a = str(g.get('question', '')).strip(), str(g.get('answer', '')).strip()
    if not q or not a or '{MODEL_NAME}' not in a + q and '만든' not in a and '문성진' not in a:
        return None, '형식'
    if re.search(r'문성진\s*(선생|교수|박사|님)', a):
        return None, '직함 지어냄'
    if re.search(r'OpenAI|Anthropic|구글이 만든|메타가 만든', a):
        return None, '다른 회사 사칭'
    return {'source': 'identity-v2', 'question': q, 'answer': a, 'key': j['key']}, None


# ──────────────────────────────────────────────────────── ③ multi
MULTI_PROMPT = """아래는 1턴 대화 {k}건이다. 건마다 사용자가 1턴 답을 읽고 이어서 묻는 후속 질문과 답을 {turns}턴 써라.
- 후속 질문은 1턴 답의 특정 내용을 가리킨다("방금 말한 ~", "그럼 ~는?", "두 번째 거 더 자세히").
- 답은 앞 대화와 어긋나지 않게 2~4문장, 확실한 사실만. 말투는 1턴과 맞춘다. 출처·링크 금지.
출력은 JSONL {k}줄만. 각 줄: {{"id": 번호, "turns": [{{"q": "...", "a": "..."}}, ...]}}  (후속 턴만)

{items}"""


def multi_jobs(n, seed):
    rng = random.Random(seed)
    qs = [json.loads(l) for l in open(os.path.join(D, 'clean_v1/sft_pairs.jsonl'), encoding='utf-8')]
    qs = [d for d in qs if len(d['answer']) <= 700]
    rng.shuffle(qs)
    return [{'key': key(d['question']), 'q': d['question'], 'a': d['answer'], 'n': 2 if rng.random() < 0.35 else 1}
            for d in qs[:n]]


def multi_prompt(batch):
    return MULTI_PROMPT.format(k=len(batch), turns='1~2', items='\n\n'.join(
        '[{} · 후속 {}턴]\n1턴 질문: {}\n1턴 답: {}'.format(i + 1, j['n'], j['q'], j['a']) for i, j in enumerate(batch)))


def multi_row(j, g):
    ts = g.get('turns')
    if not isinstance(ts, list) or not ts:
        return None, '형식'
    ts = [{'q': str(t.get('q', '')).strip(), 'a': str(t.get('a', '')).strip()} for t in ts if isinstance(t, dict)][:j['n']]
    if any(not t['q'] or not t['a'] or hangul_ratio(t['q'] + t['a']) < 0.5 or re.search(r'https?://', t['a']) for t in ts):
        return None, '턴 형식'
    return {'kind': 'followup2', 'source': 'multi-v2', 'turns': [{'q': j['q'], 'a': j['a']}] + ts, 'key': j['key']}, None


# ──────────────────────────────────────────────────────── 공통 실행
CHAT_TOPICS = ['일상 잡담(날씨·주말·음식)', '진로 고민', '인간관계 고민', '공부·시험 고민', '스트레스·지침 공감',
               '생활 습관 조언', '운동·건강 생활(일반적인 것만)', '시간 관리', '책·영화·음악 추천', '여행·나들이 계획',
               '메뉴·요리 고르기', '짧은 편지·축하 문자 쓰기', '문장 다듬기', '자기소개·인사말 쓰기', '선물·이름 아이디어',
               '쉬운 비유로 설명 부탁', '취미 이야기', '말장난·가벼운 농담', '결정 고민(A냐 B냐)', '돈 관리·절약 요령']
CHAT_TONE = ['반말', '존댓말', '짧은 구어체', '정중한 문어체']
CHAT_PROMPT = """한국어 챗봇의 일반 대화 학습 데이터 {k}건을 만들어라. 건마다 주어진 주제·턴 수·사용자 말투로.
- 사용자는 실제 사람처럼 구체적인 사정을 넣어 말한다. 2턴 이상이면 뒤 질문은 앞 답을 이어받는다.
- 답은 사용자 말투에 맞추고 따뜻하고 구체적으로. 보통 2~6문장, 글쓰기 부탁은 결과물을 본문으로.
- 챗봇은 사람인 척하지 않는다(“저도 어제 먹었어요” 같은 지어낸 경험 금지). 확실하지 않은 사실은 단정하지 않는다.
- 건강·법·돈 문제는 일반적인 조언만 하고 필요하면 전문가를 권한다. 링크·출처 금지.
출력은 JSONL {k}줄만. 각 줄: {{"id": 번호, "turns": [{{"q": "...", "a": "..."}}, ...]}}

{items}"""
NOT_AI = re.compile(r'ChatGPT|OpenAI|GPT-?\d|AI 언어 모델|https?://', re.I)


def chat_jobs(n, seed):
    rng = random.Random(seed)
    return [{'key': 'chat{}-{}'.format(seed, i), 'topic': rng.choice(CHAT_TOPICS), 'tone': rng.choice(CHAT_TONE),
             'n': rng.choices([1, 2, 3], [55, 30, 15])[0]} for i in range(n)]


def chat_prompt(batch):
    return CHAT_PROMPT.format(k=len(batch), items='\n'.join('[{}] 주제: {} · {}턴 · 사용자 말투: {}'.format(
        i + 1, j['topic'], j['n'], j['tone']) for i, j in enumerate(batch)))


def chat_row(j, g):
    ts = g.get('turns')
    if not isinstance(ts, list) or len(ts) != j['n']:
        return None, '턴 수'
    ts = [{'q': str(t.get('q', '')).strip(), 'a': str(t.get('a', '')).strip()} for t in ts if isinstance(t, dict)]
    if len(ts) != j['n'] or any(not t['q'] or not t['a'] or hangul_ratio(t['q'] + t['a']) < 0.5 for t in ts):
        return None, '턴 형식'
    if any(NOT_AI.search(t['a']) for t in ts):
        return None, '정체성·링크'
    return {'kind': 'chat', 'source': 'chat-v1', 'topic': j['topic'], 'turns': ts, 'key': j['key']}, None


KINDS = {'search': (search_jobs, search_prompt, search_row, 10),
         'tools': (tool_jobs, tools_prompt, tools_row, 10),
         'system': (system_jobs, system_prompt, system_row, 10),
         'identity': (identity_jobs, None, identity_row, 20),
         'multi': (multi_jobs, multi_prompt, multi_row, 8),
         'search_c': (search_c_jobs, search_prompt, search_c_row, 10),
         'solve': (solve_jobs, solve_prompt, solve_row, 10),
         'chat': (chat_jobs, chat_prompt, chat_row, 8),     # 11-16 주인님: 일반 대화 1.5만
         'sched_fix': (lambda n, seed: [j for j in tool_jobs(n * 8, seed + 500) if j['type'] == 'sched_list'][:n],
                       tools_prompt, tools_row, 10)}   # 11-15: tools.jsonl 범위 밖 schedule list 254행 대체분


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=list(KINDS) + ['vocab'])
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--pilot', type=int, default=0)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=20261114)
    ap.add_argument('--slots-file', default='')     # 스케줄러가 쓰는 동시 수(묶음마다 다시 읽음, 0이면 대기)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.kind == 'vocab':
        vocab()
        return
    make, prompt, row, bs = KINDS[a.kind]
    name = a.kind + ('_pilot' if a.pilot else '')
    out_p, rej_p = os.path.join(OUT, name + '.jsonl'), os.path.join(OUT, name + '.rej.jsonl')
    done = set()
    for p in (out_p, rej_p):
        if os.path.exists(p):
            done |= {json.loads(l)['key'] for l in open(p, encoding='utf-8') if l.strip()}
    jobs = [j for j in make(a.pilot or a.n, a.seed) if j['key'] not in done]
    batches = [jobs[i:i + bs] for i in range(0, len(jobs), bs)]
    print('{} · 대상 {:,} · 이미 {:,} · 묶음 {:,}'.format(name, len(jobs), len(done), len(batches)), flush=True)
    fo, fr = open(out_p, 'a', encoding='utf-8'), open(rej_p, 'a', encoding='utf-8')
    st = {'ok': 0, 'rej': 0, 'noreply': 0, 'done': 0, 'active': 0}
    t0 = time.time()
    cond = threading.Condition()

    def slots():
        if not a.slots_file:
            return a.workers
        try:
            return max(0, min(a.workers, int(open(a.slots_file).read().strip())))
        except (OSError, ValueError):
            return a.workers

    def work(batch):
        if a.kind == 'identity':
            text = ID_PROMPT.format(k=len(batch), hint=batch[0]['hint'] // len(batch))
        else:
            text = prompt(batch)
        got = {}
        with cond:
            while st['active'] >= slots():
                cond.wait(15)
            st['active'] += 1
        try:
            for _ in range(2):
                out, err = call_omo(text, MODEL)
                got = parse_lines(out)
                if got:
                    break
        finally:
            with cond:
                st['active'] -= 1
                cond.notify_all()
        for i, j in enumerate(batch):
            g = got.get(i + 1)
            if g is None:
                st['noreply'] += 1          # 기록하지 않는다 → 다음 실행에서 다시 보낸다
                continue
            r, why = row(j, g)
            if r:
                fo.write(json.dumps(r, ensure_ascii=False) + '\n')
                st['ok'] += 1
            else:
                fr.write(json.dumps({'key': j['key'], 'why': why, 'got': g}, ensure_ascii=False) + '\n')
                st['rej'] += 1
        fo.flush(); fr.flush()
        st['done'] += 1
        print('EXTRA {} {}/{} · 통과 {} · 탈락 {} · 응답 없음 {} · {:.0f}분'.format(
            a.kind, st['done'], len(batches), st['ok'], st['rej'], st['noreply'], (time.time() - t0) / 60), flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, batches))
    print('EXTRA_DONE {} · 통과 {} · 탈락 {} · 응답 없음 {}'.format(a.kind, st['ok'], st['rej'], st['noreply']), flush=True)


if __name__ == '__main__':
    main()
