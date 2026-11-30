"""위키 긴 문서 -> 개요 문체 요약 + 예상 질답 (문서 임베딩용, notes/27) — opencode 무료 모델

    .venv/bin/python -u src/make_wiki_summary.py --pick-pilot                 # 시범 200편 -> data/wikisum/pilot_ids.json
    .venv/bin/python -u src/make_wiki_summary.py --model opencode/glm-5.3-flash-free \\
        --ids data/wikisum/pilot_ids.json --out data/wikisum/pilot/glm
    .venv/bin/python -u src/make_wiki_summary.py --model opencode/deepseek-v4.1-flash-free \\
        --ids data/wikisum/pilot_ids.json --out data/wikisum/pilot/deepseek

입력: data/cleaned/kowiki_20261001/wiki_ko.jsonl 중 1,500자 이상 (10.6만 편)
출력 (--out 폴더): sum.jsonl (통과) · rejects.jsonl (검증 실패와 이유) · calls.jsonl (요청마다 토큰·시간·오류)
이어 하기: sum.jsonl에 있는 id는 건너뛴다. 무료가 갑자기 끝나도 문서 단위로 남는다.
종료 코드: 0 끝 · 3 하루 한도(429 등) — UTC 0시 뒤 다시 · 4 연속 오류 5회(무료 종료 등) — 사람이 확인.
한도에 걸리면 opencode는 오류를 내지 않고 안에서 재시도하며 멈춰 있다 (2026-10-17, 로그에만 "Rate limit exceeded").
그래서 시간 초과 2회 연속을 하루 한도로 본다. 정상 요청은 길어도 130초 안팎.

시범 결과 (같은 200편, 2026-10-16): DeepSeek V4.1 Flash 통과 200/200 · 목표 길이 안 74% · 근거 0.903 ·
통과 문서당 2.0만 토큰 · 80분 / GLM-5.3-Flash 145/200 (1,000자 초과·문서 누락이 많음) · 48% · 0.883 ·
4.3만 토큰 · 113분. 내용 품질은 비슷 → 전량은 DeepSeek (문체 통일을 위해 한 모델만).

결정 (notes/27 §2)
| 원문 길이 | 입력 | 요약 길이 |
|---|---|---|
| 1,500~5,000자 | 통째로, 여러 편을 한 요청에 | 400~600자 |
| 5,000~30,000자 | 통째로 | 600~900자 |
| 30,000자 초과 | 약 1.5만 자씩 부분 정리 -> 모아서 최종 요약 | 800~1,000자 |
요약 문체는 위키 개요 문단("X는 …이다.") — 토막글(원문 그대로 임베딩)과 문체를 맞추려고. 예상 질답 3~5쌍은 저장만.

왜 opencode run인가: 무료 등급은 OpenCode 클라이언트의 기본 에이전트로만 열린다 (HTTP 직접 호출·지시문 교체·도구 끄기는
403 FreeTierError, 2026-10-16 확인). 기본 에이전트 지시문이 요청마다 입력 ~16,300토큰을 더하므로 문서를 묶어 보낸다.
기본 에이전트는 파일 도구를 갖고 있어 저장소 밖 빈 임시 폴더에서 실행한다.

Claude(구독제) 경로: --model claude-haiku-5-5 처럼 claude- 로 시작하면 `claude -p`(Claude Code)로 부른다.
사용자 설정·MCP를 빼고(--setting-sources '' --strict-mcp-config) 도구를 막는다. 프롬프트는 표준 입력으로 준다
(--disallowedTools가 가변 인자라 뒤에 오는 프롬프트 인자를 삼킨다). 질문 한 줄의 오버헤드 ~1.8만 토큰, 대부분 캐시 읽기(2026-10-18).

검증 (실패한 문서만 작은 묶음으로 한 번 더): id 일치 · 길이(하한 ×0.8, 상한 1,000자) · 금지 표현 ·
요약의 원문 근거 — 요약 글자 2-gram 중 원문에 있는 비율 ≥ 0.70 · 질답은 답의 비율 ≥ 0.60인 쌍만 남기고 2쌍 이상.
점검(2편 묶음 8번, 2026-10-16): 통과 요약 0.79~0.91 · 답 0.5~1.0. 낱말 단위 근거(make_rag_sft.grounded)는 구어체 답의
어미("구성돼", "있어")가 원문에 없어 맞는 답도 떨어뜨렸고, 질답 하나 때문에 좋은 요약까지 버려져서 바꿨다.
목표 길이 범위(하한 ×0.8~상한 ×1.2)를 지켰는지는 len_ok로 기록만 한다 — 모델 비교용.

토막글(1,500자 미만) 시범 (notes/30 §11, 2026-10-22):
    .venv/bin/python src/make_wiki_summary.py --pick-stubs 2000 --index-random 5000 --parts 10
    .venv/bin/python -u src/make_wiki_summary.py --model claude-haiku-5-5 --effort low --batch-docs 20 --batch-chars 12000 \\
        --ids data/wikisum/stub/ids_0.json --out data/wikisum/stub/part_0
  학습용 무작위 2,000편 + eval_embed75 축소 색인(gold + 무작위 5,000)에 든 토막글. --ids를 주면 길이와 상관없이 그 문서를 읽는다.
  토막글은 요약이 아니라 같은 개요 문체로 '다시 쓰기'(원문 길이 ×0.6~×1.1, 최소 상한 150자)와 질답 1~4쌍(1쌍 이상이면 통과).
  길이 중앙값 273자, 10%는 67자 미만이라 긴 문서 규칙(3~5쌍)을 못 지킨다.
"""
import argparse
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time

WIKI = 'data/cleaned/kowiki_20261001/wiki_ko.jsonl'
GOLD = 'data/sft/wiki_gold_eval.jsonl'
MIN_CHARS, LONG = 1500, 30000
PART = 15000
HARD_MAX = 1000
SUM_MIN, QA_MIN = 0.70, 0.60
WORD = re.compile(r'[가-힣]+|[A-Za-z]+|\d+')
BANNED = re.compile(r'이 문서는|이 글은|요약하면|요약:|다룬다|다루고 있다|소개한다|^\s*[-*•#]', re.M)


def target(n):
    if n < MIN_CHARS:
        return max(20, round(n * 0.6)), min(HARD_MAX, max(150, round(n * 1.1)))
    if n < 5000:
        return 400, 600
    if n <= LONG:
        return 600, 900
    return 800, 1000


def load(ids=None):
    docs = []
    with open(WIKI, encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if (r['id'] in ids) if ids is not None else r['n_chars'] >= MIN_CHARS:
                docs.append(r)
    return docs


def pick_pilot(n=200, seed=7):
    """평가셋 정답 문서(긴 것) + 길이 구간별 무작위. 두 모델이 같은 문서를 받는다."""
    gold = set()
    for line in open(GOLD, encoding='utf-8'):
        gold.update(json.loads(line)['gold'])
    docs = load()
    rng = random.Random(seed)
    picked = [d for d in docs if d['title'] in gold]
    rest = [d for d in docs if d['title'] not in gold]
    huge = [d for d in rest if d['n_chars'] > LONG]
    mid = [d for d in rest if 5000 <= d['n_chars'] <= LONG]
    small = [d for d in rest if d['n_chars'] < 5000]
    picked += rng.sample(huge, 8)
    left = n - len(picked)
    picked += rng.sample(mid, left // 2) + rng.sample(small, left - left // 2)
    ids = sorted(d['id'] for d in picked[:n])
    os.makedirs('data/wikisum', exist_ok=True)
    json.dump(ids, open('data/wikisum/pilot_ids.json', 'w'))
    print('시범 {}편 · 평가 정답 문서 {} · 3만 자 초과 {}'.format(
        len(ids), sum(d['title'] in gold for d in picked[:n]), sum(d['n_chars'] > LONG for d in picked[:n])))


# ── opencode 호출
def run_opencode(msg, model, variant, workdir, timeout):
    t0 = time.time()
    try:
        p = subprocess.run(['opencode', 'run', '-m', model, '--variant', variant, '--format', 'json', msg],
                           cwd=workdir, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return '', {}, 'timeout', time.time() - t0
    text, tokens, err = [], {}, None
    for line in p.stdout.splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get('type') == 'text':
            text.append(e['part'].get('text', ''))
        elif e.get('type') == 'step_finish':
            for k, v in (e['part'].get('tokens') or {}).items():
                if isinstance(v, dict):
                    for k2, v2 in v.items():
                        tokens[k + '_' + k2] = tokens.get(k + '_' + k2, 0) + v2
                else:
                    tokens[k] = tokens.get(k, 0) + v
        elif e.get('type') == 'error':
            d = e.get('error', {}).get('data', {})
            err = '{} {}'.format(d.get('statusCode', ''), d.get('message', ''))[:300]
    if p.returncode and not err:
        err = 'exit {} {}'.format(p.returncode, p.stderr[-300:])
    return ''.join(text), tokens, err, time.time() - t0


CLAUDE_BLOCK = ['Bash', 'Edit', 'Write', 'Read', 'Glob', 'Grep', 'WebFetch', 'WebSearch', 'Task', 'TodoWrite', 'NotebookEdit']


def run_claude(msg, model, workdir, timeout, effort=None):
    t0 = time.time()
    try:
        p = subprocess.run(['claude', '-p', '--model', model, '--output-format', 'json', '--setting-sources', '',
                            '--strict-mcp-config', *(['--effort', effort] if effort else []),
                            '--disallowedTools', *CLAUDE_BLOCK],
                           input=msg, cwd=workdir, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return '', {}, 'timeout', time.time() - t0
    j = {}
    for line in reversed(p.stdout.splitlines()):
        if line.startswith('{'):
            try:
                j = json.loads(line)
                break
            except json.JSONDecodeError:
                pass
    u = j.get('usage') or {}
    tokens = dict(input=u.get('input_tokens', 0), output=u.get('output_tokens', 0),
                  cache_read=u.get('cache_read_input_tokens', 0), cache_write=u.get('cache_creation_input_tokens', 0),
                  reasoning=(u.get('output_tokens_details') or {}).get('thinking_tokens', 0),
                  cost_usd=j.get('total_cost_usd', 0))
    err = None
    if p.returncode or j.get('is_error') or not j:
        err = 'exit {} {}'.format(p.returncode, (j.get('result') or p.stderr)[-300:])
    return j.get('result') or '', tokens, err, time.time() - t0


RULES = """규칙
summary
- 위키백과 개요 문단 문체로 새로 쓴 한 문단. 첫 문장은 "<제목>은(는) …이다."처럼 무엇인지 정의한다.
- 평서문(~이다, ~했다). 본문에 있는 사실만 쓴다. 문서 전체의 핵심(정의·시기·장소·인물·수치·의의)을 고르게 담는다.
- 금지: 목록, 줄바꿈, 제목, "이 문서는", "이 글은", "요약하면", "다룬다", "소개한다".
- 길이: 문서 머리에 적힌 글자 수 범위(공백 포함)를 반드시 지킨다.
qa
- 3~5쌍. 사람이 채팅창에 칠 법한 짧은 구어체 질문. 반말과 존댓말을 섞는다. 질문에 답을 넣지 않는다.
- a는 본문에 근거한 한두 문장."""


STUB_RULES = """규칙
summary
- 위키백과 개요 문단 문체로 다시 쓴 한 문단. 첫 문장은 "<제목>은(는) …이다."처럼 무엇인지 정의한다.
- 평서문(~이다, ~했다). 본문의 사실을 빠뜨리지 말고 담되, 본문에 없는 사실은 절대 더하지 않는다. 고유명사·수치는 원문 표기 그대로.
- 금지: 목록, 줄바꿈, 제목, "이 문서는", "이 글은", "요약하면", "다룬다", "소개한다".
- 길이: 문서 머리에 적힌 글자 수 범위(공백 포함)를 지킨다.
qa
- 본문 분량에 맞춰 1~4쌍(본문이 200자 미만이면 1~2쌍). 사람이 채팅창에 칠 법한 짧은 구어체 질문. 반말과 존댓말을 섞는다. 질문에 답을 넣지 않는다.
- a는 본문에 근거한 한두 문장."""


def batch_prompt(items):
    stub = items[0][0]['n_chars'] < MIN_CHARS
    head = ('아래 한국어 위키백과 문서 {}편을 각각 처리하라. 파일을 만들거나 도구를 쓰지 말고, 답변 본문에 결과만 출력한다.\n'
            '문서마다 JSON 한 줄(JSON Lines). 다른 말은 쓰지 않는다:\n'
            '{{"id": 문서id, "summary": "...", "qa": [{{"q": "...", "a": "..."}}]}}\n\n').format(len(items))
    body = []
    for d, text in items:
        lo, hi = target(d['n_chars'])
        body.append('=== 문서 id={} · 제목: {} · {} 길이 {}~{}자 ===\n{}'.format(
            d['id'], d['title'], '다시 쓸' if stub else '요약', lo, hi, text))
    return head + (STUB_RULES if stub else RULES) + '\n\n' + '\n\n'.join(body)


def part_prompt(d, k, n, text):
    return ('아래는 한국어 위키백과 문서 「{}」의 일부({}/{})다. 파일을 만들거나 도구를 쓰지 말고, 이 부분에 나온 핵심 사실을 '
            '평서문 한 문단 600~900자로 정리해 그 문단만 출력하라. 목록·제목 없이.\n\n{}').format(d['title'], k, n, text)


def split_parts(text, size=PART):
    paras, parts, cur = text.split('\n\n'), [], ''
    for p in paras:
        if cur and len(cur) + len(p) > size:
            parts.append(cur)
            cur = ''
        cur += ('\n\n' if cur else '') + p
    if cur:
        parts.append(cur)
    return parts


def parse(text):
    out = {}
    for m in re.finditer(r'\{.*\}', text):
        try:
            r = json.loads(m.group())
        except json.JSONDecodeError:
            continue
        if isinstance(r, dict) and 'id' in r:
            try:
                out[int(r['id'])] = r
            except (TypeError, ValueError):
                pass
    return out


def bigrams(s):
    out = set()
    for w in WORD.findall(s):
        out.update(w[i:i + 2] for i in range(len(w) - 1)) if len(w) > 1 else out.add(w)
    return out


def support(s, doc_bigrams):
    b = bigrams(s)
    return len(b & doc_bigrams) / max(1, len(b))


def check(d, r):
    """(실패 이유 또는 None, 저장할 레코드)."""
    s = r.get('summary')
    if not isinstance(s, str) or not s.strip():
        return '요약 없음', None
    s = s.strip()
    lo, hi = target(d['n_chars'])
    if len(s) < lo * 0.8:
        return '짧음 {}자'.format(len(s)), None
    if len(s) > HARD_MAX:
        return '긺 {}자'.format(len(s)), None
    if BANNED.search(s) or '\n' in s:
        return '금지 표현', None
    db = bigrams(d['text'])
    sup = support(s, db)
    if sup < SUM_MIN:
        return '요약 근거 {:.2f}'.format(sup), None
    qa = [x for x in (r.get('qa') or []) if isinstance(x, dict) and x.get('q') and x.get('a')
          and support(x['a'], db) >= QA_MIN]
    if len(qa) < (1 if d['n_chars'] < MIN_CHARS else 2):
        return '근거 있는 질답 {}쌍'.format(len(qa)), None
    return None, dict(summary=s, support=round(sup, 3), len_ok=lo * 0.8 <= len(s) <= hi * 1.2,
                      qa=qa, qa_dropped=len(r.get('qa') or []) - len(qa))


def pick_stubs(n, n_index, parts, seed=11):
    """토막글 시범 문서: 학습용 무작위 n편 + eval_embed75 축소 색인(gold + 무작위 n_index)에 든 토막글."""
    sys.path.insert(0, 'src')
    from eval_embed75 import index_sel
    gold = set()
    for line in open('data/sft/wiki_gold_eval_v2.jsonl', encoding='utf-8'):
        gold.update(json.loads(line)['gold'])
    docs = []
    for line in open('data/wikisum/embed_input.jsonl', encoding='utf-8'):
        r = json.loads(line)
        docs.append(dict(id=r['id'], title=r['title'], kind=r['kind']))
    ev = [docs[i]['id'] for i in index_sel(docs, gold, n_index) if docs[i]['kind'] == 'raw_short']
    ev_set = set(ev)
    rest = [d['id'] for d in docs if d['kind'] == 'raw_short' and d['title'] not in gold and d['id'] not in ev_set]
    tr = random.Random(seed).sample(rest, n)
    out = 'data/wikisum/stub'
    os.makedirs(out, exist_ok=True)
    json.dump(sorted(tr), open(os.path.join(out, 'ids_train.json'), 'w'))
    json.dump(sorted(ev), open(os.path.join(out, 'ids_eval.json'), 'w'))
    allids = sorted(tr + ev)
    random.Random(seed).shuffle(allids)
    for k in range(parts):
        json.dump(allids[k::parts], open(os.path.join(out, 'ids_{}.json'.format(k)), 'w'))
    print('토막글 학습 {}편 · 평가 색인 {}편 (gold 포함) · 조각 {}개'.format(len(tr), len(ev), parts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pick-pilot', action='store_true')
    ap.add_argument('--pick-stubs', type=int, help='토막글 시범: 학습용 무작위 편수')
    ap.add_argument('--index-random', type=int, default=5000, help='--pick-stubs: 평가 축소 색인의 무작위 문서 수')
    ap.add_argument('--parts', type=int, default=10, help='--pick-stubs: 병렬 조각 수')
    ap.add_argument('--model', default='opencode/glm-5.3-flash-free')
    ap.add_argument('--variant', default='low', help='opencode 추론 단계')
    ap.add_argument('--effort', help='claude 추론 단계 (low 등). 없으면 Claude Code 기본값 — Haiku 5.5는 출력의 82%가 추론이었다')
    ap.add_argument('--ids', help='문서 id 목록 json (없으면 1,500자 이상 전부)')
    ap.add_argument('--out', default='data/wikisum/all')
    ap.add_argument('--batch-chars', type=int, default=40000)
    ap.add_argument('--batch-docs', type=int, default=12)
    ap.add_argument('--timeout', type=int, default=600)
    a = ap.parse_args()
    if a.pick_pilot:
        return pick_pilot()
    if a.pick_stubs:
        return pick_stubs(a.pick_stubs, a.index_random, a.parts)

    os.makedirs(a.out, exist_ok=True)
    sum_p, rej_p, call_p = (os.path.join(a.out, x) for x in ('sum.jsonl', 'rejects.jsonl', 'calls.jsonl'))
    done = set()
    if os.path.exists(sum_p):
        done = {json.loads(l)['id'] for l in open(sum_p, encoding='utf-8')}
    docs = [d for d in load(set(json.load(open(a.ids))) if a.ids else None) if d['id'] not in done]
    docs.sort(key=lambda d: d['n_chars'])
    workdir = tempfile.mkdtemp(prefix='wikisum_')
    print('{} · 남은 문서 {} (완료 {}) · 작업 폴더 {}'.format(a.model, len(docs), len(done), workdir), flush=True)
    t_start = time.time()
    streak, timeouts = [0], [0]

    def call(msg, kind, n_docs):
        if a.model.startswith('claude-'):
            text, tok, err, sec = run_claude(msg, a.model, workdir, a.timeout, a.effort)
        else:
            text, tok, err, sec = run_opencode(msg, a.model, a.variant, workdir, a.timeout)
        streak[0] = streak[0] + 1 if err else 0
        timeouts[0] = timeouts[0] + 1 if err == 'timeout' else 0
        if timeouts[0] >= 2:
            print('  시간 초과 2회 연속 — 하루 한도로 보고 멈춤', flush=True)
            sys.exit(3)
        if streak[0] >= 5:                               # 무료 종료(403) 등 — 모든 문서를 실패로 찍으며 달리지 않게
            print('  연속 오류 5회로 멈춤:', err, flush=True)
            sys.exit(4)
        with open(call_p, 'a', encoding='utf-8') as f:
            f.write(json.dumps(dict(t=time.strftime('%F %T'), kind=kind, n_docs=n_docs, chars=len(msg),
                                    sec=round(sec, 1), tokens=tok, err=err), ensure_ascii=False) + '\n')
        if err and ('429' in err or 'rate' in err.lower() or 'limit' in err.lower()):
            print('  한도 도달로 멈춤:', err, flush=True)
            sys.exit(3)
        return text, err

    def run_batch(items):
        """items: [(doc, 모델에 줄 본문)]. 통과/실패 문서를 기록하고 실패한 doc 목록을 돌려준다."""
        text, err = call(batch_prompt(items), 'batch', len(items))
        got = parse(text)
        failed = []
        with open(sum_p, 'a', encoding='utf-8') as fs, open(rej_p, 'a', encoding='utf-8') as fr:
            for d, _ in items:
                r = got.get(d['id'])
                why, rec = (err or '응답 없음', None) if r is None else check(d, r)
                if why:
                    failed.append(d)
                    fr.write(json.dumps(dict(id=d['id'], title=d['title'], why=why, got=r), ensure_ascii=False) + '\n')
                else:
                    fs.write(json.dumps(dict(id=d['id'], title=d['title'], n_chars=d['n_chars'], model=a.model, **rec),
                                        ensure_ascii=False) + '\n')
        print('  묶음 {}편 → 통과 {} · 실패 {} · {:.1f}분'.format(
            len(items), len(items) - len(failed), len(failed), (time.time() - t_start) / 60), flush=True)
        return failed

    def body_of(d):
        if d['n_chars'] <= LONG:
            return d['text']
        parts = split_parts(d['text'])
        notes = []
        for k, p in enumerate(parts, 1):
            text, err = call(part_prompt(d, k, len(parts), p), 'part', 1)
            notes.append(text.strip() if not err else '')
        return '(긴 본문을 부분별로 정리해 이어 붙인 글)\n\n' + '\n\n'.join(n for n in notes if n)

    def batches(ds, max_chars, max_docs):
        cur, size = [], 0
        for d in ds:
            body = body_of(d)
            if cur and (size + len(body) > max_chars or len(cur) >= max_docs):
                yield cur
                cur, size = [], 0
            cur.append((d, body))
            size += len(body)
        if cur:
            yield cur

    failed = []
    for items in batches(docs, a.batch_chars, a.batch_docs):
        failed += run_batch(items)
    if failed:
        print('재시도 {}편 (작은 묶음)'.format(len(failed)), flush=True)
        for items in batches(failed, a.batch_chars // 2, max(1, a.batch_docs // 3)):
            run_batch(items)
    print('끝 · {:.1f}분'.format((time.time() - t_start) / 60))


if __name__ == '__main__':
    main()
