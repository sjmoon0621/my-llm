"""지문 읽기 SFT 데이터 (400M, notes/37) — 위키 문단 → 교사가 질문·정답, 답 없는 질문 섞기

    .venv/bin/python -u src/sft/make_read_sft.py --n 200            # 시범
    .venv/bin/python -u src/sft/make_read_sft.py --n 20000          # 본 생성 (끊기면 같은 명령으로 이어감)

출력: data/sft/read_sft_v6.jsonl   (train_sft.py가 읽는 question/answer + 재료 passage·q·span·a)
      같은 이름 .rej.jsonl          (탈락분과 이유 — 이어 하기 때 다시 안 보낸다)

────────────────────────────────────────────────────────────────
rag_sft(75M, make_rag_sft.py)와 다른 점
────────────────────────────────────────────────────────────────
  ① 답 없는 질문 12%: 문단 주제와 가깝지만 문단에 없는 것을 묻고, 답은 "지문에 없다".
     bench2에서 지문이 틀렸을 때 지어내는 것이 가장 큰 오답이었다.
  ② 답을 두 겹으로: span(문단 속 표현 그대로, 30자 이하) + a(한 문장 답).
     span이 문단에 글자 그대로 있어야 통과 — "찾아 읽기"만 가르치고 "지어내기"는 안 가르친다.
  ③ 평가 문서 제외: data/bench/*.jsonl, rag_eval, wiki_gold_eval*에 나오는 문서 제목·문단은 뺀다.
     기존 rag_sft 문단도 뺀다(같은 문단에 질문만 바뀐 중복 방지).
  ④ 교사: opencode 무료 deepseek-v4.1-flash·glm-5.3-flash 번갈아. 위키 문단만 보낸다(NIKL은 외부 전송 안 함).
     부하는 낮게: 동시 2개, 한도 초과로 보이면 5분 쉬고, 세 번 연속이면 멈춘다 (notes/37 출처 기록).

────────────────────────────────────────────────────────────────
검사 (하나라도 걸리면 .rej로)
────────────────────────────────────────────────────────────────
  JSON 파싱 · 질문 길이 8~120자 · 한글 비율 50% 이상
  답 있음: span이 문단에 글자 그대로 · span이 질문에 그대로 없음(답 누출) · a의 핵심어 절반 이상이 문단에
  답 없음: span 비어 있음 · a에 "없/않/모르/알 수" 중 하나
"""
import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import ssl
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import certifi

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def prefer_local(rel):
    """data/local_src/<rel>(data/와 같은 구조)에 맥 사본이 있으면 그걸 쓴다 — T9(외장 SSD)를 뽑아도 밤새 돌게 (11-12)."""
    local = os.path.join(ROOT, 'data/local_src', rel)
    return local if os.path.exists(local) else os.path.join(ROOT, 'data', rel)


SRC = prefer_local('cleaned/wiki_v2/wiki.jsonl')
DST = os.path.join(ROOT, 'data/sft/read_sft_v6.jsonl')
MODELS = ['hms/deepseek-v4.1-flash-free']   # 11-13 opencode → 100milionseek 무료 API (시범 20문단 18 통과, 호출당 약 20초·7.7천 토큰)
# 이전: ['opencode/deepseek-v4.1-flash-free', 'opencode/inkling-2-small-free'] — 무료 등급이 호출 ~40번마다 수 시간씩 막혔다
NO_ANSWER = 0.12

PROMPT = """아래 한국어 문단 {k}개를 읽고, 문단마다 질문 하나와 답을 만들어라. 문단마다 종류가 정해져 있다.

종류 A(답 있음): 그 문단을 읽어야만 답할 수 있는 질문. 문단 속 구체적 사실(이름·숫자·연도·장소·이유)을 묻는다.
  - span: 답이 되는 문단 속 표현을 **글자 그대로** 복사 (30자 이하)
  - answer: 한 문장 답. 문단에 없는 내용은 절대 넣지 않는다.
종류 N(답 없음): 문단 주제와 가깝지만 **문단에 나오지 않는** 사실을 묻는 질문.
  - span: 빈 문자열
  - answer: 지문에 그 내용이 없다고 짧게 말하는 한 문장 (표현은 매번 다르게)

공통: 질문은 반말·존댓말·구어체를 섞는다. 질문에 답 표현을 그대로 넣지 않는다.

출력은 JSONL {k}줄만. 설명·코드블록 금지.
각 줄: {{"id": 문단번호, "question": "...", "span": "...", "answer": "..."}}

{passages}"""

ANSI = re.compile(r'\x1b\[[0-9;]*[A-Za-z]')
HANJA = re.compile(r'[\u4e00-\u9fff]')                   # 교사가 "最初" 같은 중국어를 섞는다 (11-10 검증 시범)
NO_ANSWER_WORDS = re.compile(r'없|않|모르|알 수')     # "언급되어 있지 않습니다"·"나오지 않는다"도 답 없음
RATE = re.compile(r'429|rate.?limit|too many requests|usage limit|quota', re.I)


def key(passage):
    return hashlib.sha1(passage.encode('utf-8')).hexdigest()[:16]


def _strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from _strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from _strings(v)


def eval_exclusions():
    """평가에 쓰는 문서 제목, 그리고 평가 파일에 나오는 문단들의 앞 80자 집합."""
    files = [os.path.join(ROOT, 'data/bench', f) for f in os.listdir(os.path.join(ROOT, 'data/bench'))
             if f.endswith('.jsonl')]
    files += [prefer_local('sft/' + f) for f in
              ('rag_eval.jsonl', 'wiki_gold_eval.jsonl', 'wiki_gold_eval_v2.jsonl', 'rag_sft.jsonl')]
    titles, heads = set(), set()
    for path in files:
        if not os.path.exists(path):
            continue
        for line in open(path, encoding='utf-8'):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if isinstance(d, dict) and isinstance(d.get('title'), str):
                titles.add(d['title'])
            for s in _strings(d):
                for part in s.split('\n\n'):
                    part = part.strip()
                    if len(part) >= 80:
                        heads.add(part[:80])
    return titles, heads


def paragraphs(lo, hi, seed, titles, heads):
    out = []
    for line in open(SRC, encoding='utf-8'):
        d = json.loads(line)
        if d.get('lang') != 'ko' or d['title'] in titles:
            continue
        for p in d['text'].split('\n\n'):
            p = p.strip()
            if lo <= len(p) <= hi and p.count('\n') <= 6 and p[:80] not in heads:
                out.append((d['title'], p))
    random.Random(seed).shuffle(out)
    return out


def hangul_ratio(s):
    letters = re.findall(r'[가-힣A-Za-z]', s)
    return sum('가' <= c <= '힣' for c in letters) / max(1, len(letters))


def grounded(answer, passage):
    keys = re.findall(r'[가-힣A-Za-z0-9]{2,}', answer)
    return bool(keys) and sum(k in passage for k in keys) / len(keys) >= 0.5


def check(row, passage, kind):
    q, span, a = row.get('question', ''), row.get('span', ''), row.get('answer', '')
    if not (isinstance(q, str) and isinstance(span, str) and isinstance(a, str)):
        return '형식'
    if not 8 <= len(q) <= 120:
        return '질문 길이'
    if hangul_ratio(q + a) < 0.5:
        return '한글 비율'
    if any(c not in passage for c in HANJA.findall(q + a)):
        return '문단에 없는 한자'
    if kind == 'A':
        if not span or len(span) > 30 or span not in passage:
            return 'span이 문단에 없음'
        if span in q:
            return '답 누출'
        if not grounded(a, passage):
            return '근거 없음'
    else:
        if span or not NO_ANSWER_WORDS.search(a):
            return '답 없음 형식'
    return None


HMS_URL = 'https://100milionseek.top/v1/chat/completions'
SSL_CTX = ssl.create_default_context(cafile=certifi.where())   # python.org 파이썬은 시스템 인증서를 못 찾는다
HMS_KEY_FILE = os.path.expanduser('~/.config/my-llm/hms_key')      # 11-13 주인님 무료 키 (하루 1억 토큰, UTC 0시 초기화, 동시 5)


def call_hms(prompt, model):
    """OpenAI 호환 API. 429는 하루 한도 소진 → 'rate'."""
    key = os.environ.get('HMS_API_KEY') or open(HMS_KEY_FILE).read().strip()
    body = json.dumps({'model': model.split('/', 1)[1], 'messages': [{'role': 'user', 'content': prompt}]}).encode()
    req = urllib.request.Request(HMS_URL, body, {'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json',
                                                  'User-Agent': 'my-llm-sft/1.0'})   # 기본 Python-urllib UA는 Cloudflare 1010으로 막힘
    try:
        with urllib.request.urlopen(req, timeout=300, context=SSL_CTX) as r:
            return json.loads(r.read())['choices'][0]['message']['content'] or '', None
    except urllib.error.HTTPError as e:
        return '', 'rate' if e.code == 429 else 'http{}'.format(e.code)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError):
        return '', 'timeout'


OMO_SYSTEM = '너는 한국어 학습 데이터 편집자다. 도구를 쓰지 않고 요청한 출력만 낸다.'


def call_omo(prompt, model):
    """omo -p로 부른다 — 세션 기록이 남아 tokentracker가 사용량을 센다 (11-13 주인님).
    공급자 hms는 ~/.omo/agent/models.json, 키는 환경변수 HMS_API_KEY로만 넘긴다."""
    env = {**os.environ, 'HMS_API_KEY': os.environ.get('HMS_API_KEY') or open(HMS_KEY_FILE).read().strip()}
    if model.startswith('hms2/'):    # 11-16 두 번째 키(공급자 hms2, 하루 한도·동시 5 따로)
        env['HMS_API_KEY2'] = os.environ.get('HMS_API_KEY2') or open(HMS_KEY_FILE + '2').read().strip()
    os.makedirs('/tmp/agy_empty', exist_ok=True)
    try:
        # --no-extensions: omo 메모리 확장이 호출마다 백그라운드 reflection(gpt-6-luna-fast)을 띄우고 고아로 남아
        # 밤새 221개·메모리 4.8GB가 쌓였다 (11-15 관리자). --no-session은 쓰지 않는다(허브 규칙 7).
        r = subprocess.run(['omo', '-p', '--model', model, '--no-tools', '--no-extensions', '--system-prompt', OMO_SYSTEM, prompt],
                           capture_output=True, text=True, timeout=600, cwd='/tmp/agy_empty', env=env, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return '', 'timeout'
    if r.returncode != 0 or not r.stdout.strip():
        return r.stdout, 'rate' if RATE.search(r.stdout + r.stderr) else 'rc{}'.format(r.returncode)
    return r.stdout, None


REDO_NOTE = ('이 문단들은 이전 시도에서 답이 문단 표현과 달라 탈락했다. answer는 문단에 있는 단어와 표현을 최대한 '
             '그대로 쓰고, span은 문단에서 글자 그대로 복사한다.\n\n')


def call(prompt, model):
    if model.startswith('hms/'):
        return call_omo(prompt, model)
    if model.startswith('hmsdirect/'):                   # omo 없이 직접 (tokentracker에 안 잡힘)
        return call_hms(prompt, model)
    try:
        r = subprocess.run(['opencode', 'run', '-m', model, prompt], capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return '', 'timeout'
    out = ANSI.sub('', r.stdout or '')
    err = ANSI.sub('', r.stderr or '')
    if r.returncode != 0 or RATE.search(err) or (not out.strip() and RATE.search(out + err)):
        return out, 'rate' if RATE.search(out + err) else 'rc{}'.format(r.returncode)
    return out, None


def parse(out):
    rows = []
    for line in out.replace('```json', '').replace('```', '').splitlines():
        line = line.strip()
        if line.startswith('{'):
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=200, help='목표 문단 수(통과+탈락)')
    ap.add_argument('--out', default=DST)
    ap.add_argument('--batch', type=int, default=5)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--seed', type=int, default=20261110)
    ap.add_argument('--models', default=','.join(MODELS), help='쉼표로 구분한 opencode 모델 (번갈아 씀)')
    ap.add_argument('--redo', default=None, help='탈락 파일(.rej.jsonl) — 그 문단만 같은 종류(A/N)로 다시 만든다 (11-14)')
    a = ap.parse_args()
    models = a.models.split(',')
    rej_path = a.out.replace('.jsonl', '.rej.jsonl')

    seen = set()
    for path in (a.out, rej_path):
        if os.path.exists(path):
            seen |= {json.loads(l)['key'] for l in open(path, encoding='utf-8') if l.strip()}
    titles, heads = eval_exclusions()
    pool = paragraphs(300, 1200, a.seed, titles, heads)       # 500~1000자는 10,866개뿐이라 목표 2만에 모자랐다
    print('문단 후보 {:,} · 이미 처리 {:,} · 평가 제목 제외 {:,}'.format(len(pool), len(seen), len(titles)), flush=True)
    redo = {}
    if a.redo:
        redo = {d['key']: d['kind'] for d in map(json.loads, open(a.redo, encoding='utf-8')) if d.get('key')}
        todo = [x for x in pool if key(x[1]) in redo and key(x[1]) not in seen]
        print('다시 만들 문단 {:,} / 탈락 {:,} (후보에서 찾음)'.format(len(todo), len(redo)), flush=True)
        a.n = len(seen) + len(todo)                              # 진행 표시의 분모
    else:
        todo = [x for x in pool if key(x[1]) not in seen][:max(0, a.n - len(seen))]
    rng = random.Random(a.seed + len(seen))
    batches = [todo[i:i + a.batch] for i in range(0, len(todo), a.batch)]

    fo, fr = open(a.out, 'a', encoding='utf-8'), open(rej_path, 'a', encoding='utf-8')
    stats = {'ok': 0, 'rej': 0, 'calls': 0, 'rate_streak': 0, 'stop': False}
    t0 = time.time()

    def work(job):
        bi, batch = job
        if stats['stop']:
            return
        model = models[bi % len(models)]
        kinds = [redo[key(p)] if redo else ('N' if rng.random() < NO_ANSWER else 'A') for _, p in batch]
        ptxt = (REDO_NOTE if redo else '') + '\n\n'.join('[문단 {} · 종류 {}]\n{}'.format(i + 1, kinds[i], p) for i, (_, p) in enumerate(batch))
        for attempt in range(3):
            out, err = call(PROMPT.format(k=len(batch), passages=ptxt), model)
            stats['calls'] += 1
            if err in ('rate', 'timeout'):           # 무료 등급은 429 대신 응답을 늦추기도 한다 (시범: 끝 15건에 20분)
                stats['rate_streak'] += 1
                print('RATE {} {} (연속 {}) — 5분 쉼'.format(model, err, stats['rate_streak']), flush=True)
                if stats['rate_streak'] >= 3:
                    stats['stop'] = True
                    print('RATE_STOP', flush=True)
                    return
                time.sleep(300)
                continue
            stats['rate_streak'] = 0
            if err is None:
                break
        rows = {r.get('id'): r for r in parse(out) if isinstance(r, dict)}
        for i, (title, passage) in enumerate(batch):
            row = rows.get(i + 1)
            if row is None:                          # 기록하지 않는다 → 다음 실행에서 다시 보낸다
                continue
            why = check(row, passage, kinds[i])
            base = {'key': key(passage), 'model': model.split('/')[1], 'title': title, 'kind': kinds[i]}
            if why:
                fr.write(json.dumps({**base, 'why': why, 'row': row}, ensure_ascii=False) + '\n')
                stats['rej'] += 1
                continue
            fo.write(json.dumps({**base, 'source': 'read_v6', 'passage': passage, 'q': row['question'],
                                 'span': row['span'], 'a': row['answer'],
                                 'question': '{}\n\n질문: {}'.format(passage, row['question']),
                                 'answer': row['answer']}, ensure_ascii=False) + '\n')
            stats['ok'] += 1
        fo.flush(); fr.flush()
        print('PROGRESS {}/{} · 통과 {} · 탈락 {} · 호출 {} · {:.1f}분'.format(
            len(seen) + stats['ok'] + stats['rej'], a.n, stats['ok'], stats['rej'], stats['calls'],
            (time.time() - t0) / 60), flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, enumerate(batches)))
    print('DONE 통과 {} · 탈락 {} · 호출 {}'.format(stats['ok'], stats['rej'], stats['calls']), flush=True)
    sys.exit(2 if stats['stop'] else 0)


if __name__ == '__main__':
    main()
