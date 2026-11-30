"""KURE 밀집 검색 · BM25 · 둘을 섞은 검색을 같은 평가셋으로 잰다 (Recall@k · MRR, 문서 단위).

    ~/.venvs/my-llm-kure/bin/python src/eval_kure.py --index harness/data/wiki_ko_20261001
    ~/.venvs/my-llm-kure/bin/python src/eval_kure.py --index ... --out data/wikisum/kure/eval_v2.jsonl

KURE 벡터는 embed_kure.py --merge 결과(data/wikisum/kure/vecs.npy, ids.npy)를 쓴다. 벡터는 L2 정규화돼 있어
내적 = 코사인. 질문도 같은 모델(nlpai-lab/KURE-v1)로 정규화해 넣는다. 전용 가상환경에서만 돈다
(sentence-transformers가 필요하고, 학습용 .venv에는 HF를 넣지 않는다).

BM25 순위는 harness/src/eval_retrieval.py와 같은 방식(문단 결과 → 문서 첫 등장만)으로 만든다.
혼합은 RRF(reciprocal rank fusion): 점수 = Σ 1/(60 + 순위). 두 검색의 점수 척도가 달라 순위만 섞는다.
평가셋 기본값은 data/sft/wiki_gold_eval_v2.jsonl (290문항). gold_kind(토막글/긴 문서/색인에 없음)별로 따로 보고한다.
"""
import argparse
import collections
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'harness/src'))
KS = (1, 5, 20)
DEPTH = 100
RRF_K = 60


def titles_by_row():
    t = []
    with open(os.path.join(ROOT, 'data/wikisum/embed_input.jsonl'), encoding='utf-8') as f:
        for line in f:
            t.append(json.loads(line)['title'])
    return t


def dense_rank(vecs, titles, qv, k):
    s = vecs @ qv
    top = np.argpartition(-s, k)[:k]
    top = top[np.argsort(-s[top])]
    out = []
    for i in top:
        if titles[i] not in out:
            out.append(titles[i])
    return out


def bm25_rank(search, q, k):
    out = []
    for t, _, _ in search(q, k * 4):
        if t not in out:
            out.append(t)
            if len(out) == k:
                break
    return out


def rrf(*ranks):
    sc = collections.defaultdict(float)
    for r in ranks:
        for i, t in enumerate(r):
            sc[t] += 1 / (RRF_K + i + 1)
    return sorted(sc, key=lambda t: -sc[t])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', required=True, help='BM25 색인 폴더 (harness/data/...)')
    ap.add_argument('--eval', default=os.path.join(ROOT, 'data/sft/wiki_gold_eval_v2.jsonl'))
    ap.add_argument('--out', help='문항별 결과 jsonl')
    a = ap.parse_args()

    import torch
    from sentence_transformers import SentenceTransformer
    from tools import Search

    rows = [json.loads(l) for l in open(a.eval, encoding='utf-8')]
    vecs = np.load(os.path.join(ROOT, 'data/wikisum/kure/vecs.npy')).astype(np.float32)
    ids = np.load(os.path.join(ROOT, 'data/wikisum/kure/ids.npy'))
    titles = titles_by_row()
    assert len(titles) == len(vecs) == len(ids), (len(titles), len(vecs), len(ids))
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = SentenceTransformer('nlpai-lab/KURE-v1', device=dev)
    qv = model.encode([r['q'] for r in rows], normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    search = Search(os.path.join(ROOT, a.index) if not os.path.isabs(a.index) else a.index)

    methods = ('BM25', 'KURE', '혼합')
    hit = {m: collections.defaultdict(collections.Counter) for m in methods}
    rr = {m: collections.defaultdict(float) for m in methods}
    n = collections.Counter()
    recs = []
    for r, v in zip(rows, qv):
        rk = {'BM25': bm25_rank(search, r['q'], DEPTH), 'KURE': dense_rank(vecs, titles, v, DEPTH)}
        rk['혼합'] = rrf(rk['BM25'], rk['KURE'])
        rec = dict(q=r['q'], gold=r['gold'], kind=r['gold_kind'])
        for g in ('전체', r['gold_kind']):
            n[g] += 1
        for m in methods:
            pos = next((i + 1 for i, t in enumerate(rk[m]) if t in r['gold']), None)
            rec[m] = pos
            for g in ('전체', r['gold_kind']):
                for k in KS:
                    hit[m][g][k] += pos is not None and pos <= k
                rr[m][g] += 1 / pos if pos else 0
        recs.append(rec)

    print('평가 {} · 문항 {} · BM25 색인 {}'.format(os.path.basename(a.eval), len(rows), a.index))
    print('{:<6} {:<10} {:>4} '.format('방식', '묶음', 'n') + ''.join('{:>8}'.format('R@{}'.format(k)) for k in KS) + '{:>8}'.format('MRR'))
    for m in methods:
        for g in ['전체'] + sorted(k for k in n if k != '전체'):
            print('{:<6} {:<10} {:>4} '.format(m, g, n[g]) + ''.join('{:>7.1f}%'.format(hit[m][g][k] / n[g] * 100) for k in KS)
                  + '{:>8.3f}'.format(rr[m][g] / n[g]))
    if a.out:
        with open(a.out, 'w', encoding='utf-8') as f:
            for x in recs:
                f.write(json.dumps(x, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
