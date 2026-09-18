"""위키 ko → 문단(≤300자) 단위 BM25 색인.   (하네스 `search` 도구의 지식 베이스)

    .venv/bin/python -u harness/src/index.py                 # 전체 (65,937편, 몇 분)
    .venv/bin/python -u harness/src/index.py --limit 2000    # 빠른 확인
    .venv/bin/python -u harness/src/index.py --query "광합성 과정"   # 색인 검색해 보기

출력: harness/data/wiki_ko/
    passages.txt      문단 한 줄씩 (모델에 넣을 지문)
    passages.npz      줄의 바이트 오프셋 · 문서 번호
    titles.json       문서 번호 → 제목
    bm25.npz, bm25_terms.json

문단 규칙: 빈 줄로 나눈 뒤 300자를 넘으면 문장 단위로 잘라 담고, 80자 미만 조각은 앞에 붙인다.
검색 단어에는 제목도 넣는다 — "지미 카터는 언제 태어났어"가 본문에 '카터'만 있는 문단도 찾도록.
왜 300자: 하네스 문맥 예산(결과 150토큰 ≈ 300자). 지문 읽기가 상한이라 짧고 정확한 게 낫다.
"""
import argparse
import json
import os
import re
import time

import numpy as np

import _paths                                    # noqa: F401  (src/ 경로)
from bpe import BPE
from bm25 import BM25, build, terms_of

WIKI = os.path.join(_paths.ROOT, 'data/cleaned/wiki_v5/wiki_ko.jsonl')
TOKENIZER = os.path.join(_paths.ROOT, 'data/tokenizer/bpe_v5.json')
OUT = os.path.join(_paths.HDATA, 'wiki_ko')          # --terms에 따라 접미사가 붙는다
SENT = re.compile(r'(?<=[.?!。])\s+')


def passages(text, max_chars=300, min_chars=80):
    out = []
    for para in text.split('\n\n'):
        para = ' '.join(para.split())
        if not para:
            continue
        chunks = [para] if len(para) <= max_chars else []
        if not chunks:                           # 긴 문단은 문장으로 채운다
            cur = ''
            for s in SENT.split(para):
                if cur and len(cur) + 1 + len(s) > max_chars:
                    chunks.append(cur); cur = s
                else:
                    cur = (cur + ' ' + s).strip()
            if cur:
                chunks.append(cur)
        for c in chunks:
            if out and len(c) < min_chars and len(out[-1]) + 1 + len(c) <= max_chars * 1.2:
                out[-1] += ' ' + c                # 짧은 조각은 앞에 붙인다
            else:
                out.append(c)
    return out


class Passages:
    """passages.txt를 통째로 안 읽고 오프셋으로 한 줄씩 꺼낸다 (100만 줄이면 메모리 300MB)."""
    def __init__(self, d):
        z = np.load(os.path.join(d, 'passages.npz'))
        self.off, self.doc = z['off'], z['doc']
        self.titles = json.load(open(os.path.join(d, 'titles.json'), encoding='utf-8'))
        self.f = open(os.path.join(d, 'passages.txt'), 'rb')

    def __len__(self):
        return len(self.doc)

    def __getitem__(self, i):
        self.f.seek(self.off[i])
        return self.titles[self.doc[i]], self.f.read(self.off[i + 1] - self.off[i]).decode('utf-8').rstrip('\n')


def build_index(a):
    tok = BPE.load(TOKENIZER)
    global OUT; OUT = OUT + ('' if a.terms == 'bigram' else '_' + a.terms)
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    titles, off, doc = [], [0], []
    ptxt = open(os.path.join(OUT, 'passages.txt'), 'wb')

    def gen():
        with open(WIKI, encoding='utf-8') as f:
            for di, line in enumerate(f):
                if a.limit and di >= a.limit:
                    break
                r = json.loads(line)
                titles.append(r['title'])
                tt = terms_of(tok, r['title'], a.terms)
                for p in passages(r['text'], a.max_chars):
                    b = (p + '\n').encode('utf-8')
                    ptxt.write(b); off.append(off[-1] + len(b)); doc.append(di)
                    yield tt + terms_of(tok, p, a.terms)
                if (di + 1) % 5000 == 0:
                    print("  {:,}편 · {:,}문단 · {:.1f}분".format(di + 1, len(doc), (time.time() - t0) / 60), flush=True)

    bm = build(gen(), os.path.join(OUT, '_tmp.bin'))
    ptxt.close()
    np.savez(os.path.join(OUT, 'passages.npz'), off=np.array(off, dtype=np.int64), doc=np.array(doc, dtype=np.int32))
    json.dump(titles, open(os.path.join(OUT, 'titles.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    bm.save(OUT)
    n = len(doc)
    print("\n색인 완료 · 문서 {:,} · 문단 {:,} (문서당 {:.1f}) · 단어 {:,} · postings {:,} · {:.1f}분".format(
        len(titles), n, n / max(1, len(titles)), len(bm.vocab), len(bm.post_doc), (time.time() - t0) / 60))
    print("문단 길이 평균 {:.0f}자 · 단어 수 평균 {:.0f}".format(
        (off[-1] / max(1, n)) / 1.5, bm.avg))       # 한글 1자 ≈ 1.5바이트(UTF-8 3바이트·공백 섞임) 대략


def query(q, k=5, mode='bigram'):
    tok = BPE.load(TOKENIZER)
    d = OUT + ('' if mode == 'bigram' else '_' + mode)
    bm = BM25.load(d); ps = Passages(d)
    terms = terms_of(tok, q, mode)
    print("단어:", terms)
    t0 = time.time()
    hits = bm.search(terms, k)
    print("검색 {:.1f}ms".format((time.time() - t0) * 1000))
    for i, (d, s) in enumerate(hits):
        title, text = ps[d]
        print("\n[{}] {:.2f}  《{}》\n    {}".format(i + 1, s, title, text[:300]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0, help='문서 수 제한 (빠른 확인용)')
    ap.add_argument('--max-chars', type=int, default=300)
    ap.add_argument('--query', help='색인을 만들지 않고 검색만')
    ap.add_argument('-k', type=int, default=5)
    ap.add_argument('--terms', default='bigram', choices=['bigram', 'bpe'], help='단어 단위. bigram=글자 2-gram, bpe=BPE 토큰')
    a = ap.parse_args()
    if a.query:
        query(a.query, a.k, a.terms)
    else:
        build_index(a)


if __name__ == '__main__':
    main()
