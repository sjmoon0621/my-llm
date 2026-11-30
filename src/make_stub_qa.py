"""토막글 질문 전량 생성 (11-15) — DeepSeek 무료(omo 경유), 다시 쓰기 없이 질문만 (notes/30 §11 재검토)

    .venv/bin/python -u src/make_stub_qa.py                  # 끊기면 같은 명령으로 이어감
    .venv/bin/python -u src/make_stub_qa.py --limit 40       # 시범
    .venv/bin/python -u src/make_stub_qa.py --src namu       # 나무위키 토막글 30,425편 (11-15 주인님: 대상에 포함)
                                                             #  → data/wikisum/stub_ds_namu/ (임베딩 색인 밖이라 따로 둔다)

입력: data/wikisum/embed_input.jsonl 의 kind=raw_short (위키 토막글 567,536편, 하네스·임베딩 색인과 같은 문서)
출력: data/wikisum/stub_ds/sum.jsonl — {id, title, n_chars, model, summary:"", qa:[{q,a}]}  (make_embed_pairs --stub 형식)
      data/wikisum/stub_ds/ids_train.json — 평가 축소 색인 토막글(stub/ids_eval.json)·평가 정답 제목을 뺀 생성 id
      rejects.jsonl — 근거 있는 질답이 없는 문서

순서: 평가 색인 토막글을 뺀 문서를 고정 시드로 섞어 앞에서부터 → 앞 2만 편으로 1,000스텝 비교 학습을 따로 돌린다.
      평가 색인 토막글은 맨 뒤(전량 학습용으로만, ids_train에는 안 넣음).
§11 시범과 같은 검사: 답의 글자 2-gram 중 QA_MIN 이상이 원문에 있어야 한다.
동시 호출: --workers 개 스레드, 실제 동시 수는 .dori/stub_slots 파일의 숫자(없으면 workers)를 매 묶음 전에 읽는다
      — 다른 생성(2·3·4번)이 끝나면 파일만 4로 바꿔 슬롯을 넘겨받는다.
"""
import argparse
import hashlib
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'src/sft'))
from make_read_sft import call_omo  # noqa: E402
from make_wiki_summary import QA_MIN, bigrams, support  # noqa: E402

MODEL = os.environ.get('DS_MODEL', 'hms/deepseek-v4.1-flash-free')      # DS_MODEL=hms2/...면 두 번째 키
SRC = os.path.join(ROOT, 'data/wikisum/embed_input.jsonl')
OUT = os.path.join(ROOT, 'data/wikisum/stub_ds')
SLOTS = os.environ.get('STUB_SLOTS_FILE') or os.path.join(ROOT, '.dori/stub_slots')   # 키마다 슬롯 파일 따로

PROMPT = """아래 한국어 위키 토막글 {k}편마다, 사람들이 이 문서를 찾으려고 검색창에 칠 법한 질문을 1~2개 만들고 짧게 답하라.
- 질문은 문서를 보지 못한 사람이 묻는 말투(반말·존댓말·구어체 섞기). "이 문서", "위 글" 같은 말 금지.
- 질문에 문서 제목(또는 그 핵심 낱말)을 넣는다. 제목만 묻는 질문("X가 뭐야?") 하나 + 본문 속 사실(연도·장소·소속·특징)을 묻는 질문 하나가 좋다.
  본문이 한 문장뿐이면 1개만.
- 답은 1문장, 본문에 있는 말로만.
출력은 JSONL만, 질문 하나당 한 줄. 설명·코드블록 금지.
각 줄: {{"id": 문서번호, "q": "...", "a": "..."}}

{items}"""


def load_docs(seed, src='wiki'):
    if src == 'namu':                     # data/wikisum/namu_stubs.jsonl: namu_v6 본문 1,500자 미만, 평가 정답 제목 뺌
        docs = [json.loads(l) for l in open(os.path.join(ROOT, 'data/wikisum/namu_stubs.jsonl'), encoding='utf-8')]
        random.Random(seed).shuffle(docs)
        return docs, []
    gold = set()
    for line in open(os.path.join(ROOT, 'data/sft/wiki_gold_eval_v2.jsonl'), encoding='utf-8'):
        gold.update(json.loads(line)['gold'])
    ev = set(json.load(open(os.path.join(ROOT, 'data/wikisum/stub/ids_eval.json'))))
    docs = []
    for line in open(SRC, encoding='utf-8'):
        r = json.loads(line)
        if r['kind'] == 'raw_short' and r['text'].strip():
            docs.append({k: r[k] for k in ('id', 'title', 'n_chars', 'text')})
    head = [d for d in docs if d['id'] not in ev and d['title'] not in gold]
    tail = [d for d in docs if d['id'] in ev or d['title'] in gold]
    random.Random(seed).shuffle(head)
    return head, tail


def batches_of(docs, max_docs=20, max_chars=12000):
    out, cur, n = [], [], 0
    for d in docs:
        t = min(len(d['text']), 1500)
        if cur and (len(cur) >= max_docs or n + t > max_chars):
            out.append(cur)
            cur, n = [], 0
        cur.append(d)
        n += t
    if cur:
        out.append(cur)
    return out


def parse(out):
    got = {}
    for line in (out or '').replace('```json', '').replace('```', '').splitlines():
        line = line.strip()
        if line.startswith('{'):
            try:
                g = json.loads(line)
                got.setdefault(int(g['id']), []).append(g)
            except (ValueError, KeyError, TypeError):
                pass
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0, help='앞에서부터 이만큼만 (시범)')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=20261115)
    ap.add_argument('--src', choices=('wiki', 'namu'), default='wiki')
    ap.add_argument('--shard', default='')     # 'i/n': 문서 id 해시로 나눈 i번째 몸만 (두 키가 나눠 생성, 11-18)
    a = ap.parse_args()
    global OUT
    if a.src == 'namu':
        OUT = OUT + '_namu'
    os.makedirs(OUT, exist_ok=True)
    out_p, rej_p = os.path.join(OUT, 'sum.jsonl'), os.path.join(OUT, 'rejects.jsonl')
    done = set()
    for p in (out_p, rej_p):
        if os.path.exists(p):
            done |= {json.loads(l)['id'] for l in open(p, encoding='utf-8') if l.strip()}
    head, tail = load_docs(a.seed, a.src)
    head_ids = {d['id'] for d in head}
    docs = [d for d in head + tail if d['id'] not in done]
    if a.limit:
        docs = docs[:max(0, a.limit - len(done))]
    if a.shard:
        si, sn = map(int, a.shard.split('/'))
        docs = [d for d in docs if int(hashlib.md5(str(d['id']).encode()).hexdigest(), 16) % sn == si]
    bs = batches_of(docs)
    print('토막글 {:,} (평가 색인·정답 뺀 앞쪽 {:,}) · 이미 {:,} · 남은 문서 {:,} · 묶음 {:,}'.format(
        len(head) + len(tail), len(head), len(done), len(docs), len(bs)), flush=True)
    fo, fr = open(out_p, 'a', encoding='utf-8'), open(rej_p, 'a', encoding='utf-8')
    lock, cond = threading.Lock(), threading.Condition()
    st = {'ok': 0, 'rej': 0, 'noreply': 0, 'q': 0, 'done': 0, 'active': 0}
    t0 = time.time()

    def slots():
        try:
            return max(0, min(a.workers, int(open(SLOTS).read().strip())))   # 0이면 대기 (11-21: 최소 1칸 때문에 키별 6개가 됐던 것 수정)
        except (OSError, ValueError):
            return a.workers

    def work(batch):
        with cond:
            while st['active'] >= slots():
                cond.wait(30)
            st['active'] += 1
        try:
            items = '\n\n'.join('[문서번호 {} · 제목 {}]\n{}'.format(i + 1, d['title'], d['text'][:1500])
                                for i, d in enumerate(batch))
            got = {}
            for _ in range(2):
                out, err = call_omo(PROMPT.format(k=len(batch), items=items), MODEL)
                got = parse(out)
                if got:
                    break
        finally:
            with cond:
                st['active'] -= 1
                cond.notify_all()
        with lock:
            for i, d in enumerate(batch):
                gs = got.get(i + 1)
                if gs is None:
                    st['noreply'] += 1          # 기록하지 않는다 → 다음 실행에서 다시 보낸다
                    continue
                db = bigrams(d['text'])
                qa = [{'q': str(g.get('q', '')).strip(), 'a': str(g.get('a', '')).strip()} for g in gs[:2]]
                qa = [x for x in qa if 4 <= len(x['q']) <= 100 and x['a'] and support(x['a'], db) >= QA_MIN]
                if qa:
                    fo.write(json.dumps({'id': d['id'], 'title': d['title'], 'n_chars': d['n_chars'], 'model': MODEL,
                                         'summary': '', 'qa': qa}, ensure_ascii=False) + '\n')
                    st['ok'] += 1
                    st['q'] += len(qa)
                else:
                    fr.write(json.dumps({'id': d['id'], 'title': d['title'], 'why': '근거 있는 질답 없음', 'got': gs[:2]},
                                        ensure_ascii=False) + '\n')
                    st['rej'] += 1
            fo.flush()
            fr.flush()
            st['done'] += 1
            print('STUB {}/{} · 통과 {} (질문 {}) · 탈락 {} · 응답 없음 {} · 동시 {} · {:.0f}분'.format(
                st['done'], len(bs), st['ok'], st['q'], st['rej'], st['noreply'], slots(), (time.time() - t0) / 60),
                flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, bs))
    ids = sorted({json.loads(l)['id'] for l in open(out_p, encoding='utf-8') if l.strip()} & head_ids)
    json.dump(ids, open(os.path.join(OUT, 'ids_train.json'), 'w'))
    print('STUB_DONE 통과 {} (질문 {}) · 탈락 {} · 응답 없음 {} · ids_train {}'.format(
        st['ok'], st['q'], st['rej'], st['noreply'], len(ids)), flush=True)


if __name__ == '__main__':
    main()
