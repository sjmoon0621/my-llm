"""검색기 교체판 — BM25(지금 앱) · 혼합(BM25 + 75M 임베딩, RRF) · 혼합 + 문단 재정렬.

    import retrieve
    hy = retrieve.Hybrid(Search())               # [(title, text, score)] — Search와 같은 모양
    rr = retrieve.Rerank(hy)

세 검색기 모두 Search와 같은 호출 모양 `(q, k) -> [(title, text, score)]`이라 loop.py·bench2.py에서 바꿔 끼운다.

────────────────────────────────────────────────────────────────
혼합 (Hybrid)
────────────────────────────────────────────────────────────────
문서 순위 둘을 RRF(Σ 1/(60+순위))로 섞는다. eval_hybrid75.py(notes/32 §5, 67만 편 R@1 52.1%)와 같은 규칙:
  BM25 순위  = 300자 조각 검색 결과를 문서로 올려 처음 등장 순 (깊이 100)
  임베딩 순위 = 75M 임베딩(stubC) 질문 벡터 · 문서 벡터(data/wikisum/c75, 요약/원문 앞부분 256토큰) 내적 (깊이 100)
문서를 고른 뒤 넘길 문단: BM25가 그 문서에서 찾은 문단이 있으면 그 최고 점수 문단, 없으면(임베딩으로만 찾은 문서)
그 문서 문단 중 질문과 글자 2-gram이 가장 많이 겹치는 문단. 벡터 행 i = 색인 문서 번호 i (둘 다 위키 jsonl 순서).

────────────────────────────────────────────────────────────────
재정렬 (Rerank) — 1차안
────────────────────────────────────────────────────────────────
혼합 상위 n_docs개 문서에서 문서당 후보 문단 최대 per_doc개를 모아, 같은 75M 임베딩으로 질문·문단을 인코딩해
코사인 순으로 다시 줄 세운다. 학습이 필요 없는 bi-encoder 재정렬이다. 임베딩은 문서(요약) 단위로 학습돼서
문단 단위 비교에는 맞지 않을 수 있다 — 교차 인코더 리랭커를 따로 학습할지는 이 결과를 보고 정한다.
"""
import collections
import os
import re

import numpy as np
import torch

import _paths                                    # noqa: F401
from index import top_passages
from tools import terms_of

RRF_K = 60
DEPTH = 100
EMB_CKPT = 'runs/embed_75M_stubC/last.pt'
EMB_VECS = 'data/wikisum/c75'


def bigrams(s):
    s = re.sub(r'\s+', '', s)
    return {s[i:i + 2] for i in range(len(s) - 1)}


class Encoder:
    """75M 임베딩 질문·문단 인코더 (train_embed.load_base + eval_embed75.encode_ours와 같은 규칙)."""
    def __init__(self, ckpt=EMB_CKPT, device='cpu'):
        import sys
        sys.path.insert(0, os.path.join(_paths.ROOT, 'src'))
        from train_embed import load_base, batch_ids, embed
        self._batch_ids, self._embed = batch_ids, embed
        ck, self.tok, self.model = load_base(os.path.join(_paths.ROOT, ckpt), device)
        self.model.eval()
        self.dev = device
        e = ck.get('embed') or {}
        self.qp, self.ql = e.get('q_prefix', '질문: '), e.get('q_len', 64)
        self.dp, self.dl = e.get('d_prefix', '문서: '), e.get('d_len', 256)

    @torch.no_grad()
    def encode(self, texts, query):
        prefix, n = (self.qp, self.ql) if query else (self.dp, self.dl)
        idx, mask = self._batch_ids(self.tok, texts, prefix, n, self.dev)
        return self._embed(self.model, idx, mask).float().cpu().numpy()


class Hybrid:
    def __init__(self, search, encoder=None, vecs=EMB_VECS, depth=DEPTH):
        self.search, self.depth = search, depth
        self.bm, self.ps = search.bm, search.ps
        self.enc = encoder or Encoder()
        v = np.load(os.path.join(_paths.ROOT, vecs, 'vecs.npy'), mmap_mode='r')
        if len(v) != len(self.ps.titles):
            raise ValueError('문서 벡터 {}개 ≠ 색인 문서 {}개'.format(len(v), len(self.ps.titles)))
        self.vecs = np.asarray(v, dtype=np.float32)

    def doc_passages(self, d):
        lo, hi = np.searchsorted(self.ps.doc, [d, d + 1])
        return range(int(lo), int(hi))

    def bm25_docs(self, q):
        docs, best = [], {}
        for p, s in top_passages(self.bm, self.ps, terms_of(None, q), self.depth * 4):
            d = int(self.ps.doc[p])
            if d not in best:
                best[d] = p
                docs.append(d)
                if len(docs) == self.depth:
                    break
        return docs, best

    def dense_docs(self, q, qv=None):
        qv = self.enc.encode([q], True)[0] if qv is None else qv
        s = self.vecs @ qv
        top = np.argpartition(-s, self.depth)[:self.depth]
        return [int(i) for i in top[np.argsort(-s[top])]], qv

    def ranked(self, q):
        """(RRF 문서 순서, BM25 최고 문단 dict, 질문 벡터)."""
        bdocs, best = self.bm25_docs(q)
        ddocs, qv = self.dense_docs(q)
        sc = collections.defaultdict(float)
        for r in (bdocs, ddocs):
            for i, d in enumerate(r):
                sc[d] += 1 / (RRF_K + i + 1)
        return sorted(sc, key=lambda d: -sc[d]), best, qv, sc

    def best_passage(self, d, q, best):
        if d in best:
            return best[d]
        qb = bigrams(q)
        return max(self.doc_passages(d), key=lambda p: len(qb & bigrams(self.ps[p][1])))

    def __call__(self, q, k=3):
        order, best, _, sc = self.ranked(q)
        out = []
        for d in order[:k]:
            t, x = self.ps[self.best_passage(d, q, best)]
            out.append((t, x, sc[d]))
        return out


class Rerank:
    def __init__(self, hybrid, n_docs=8, per_doc=3):
        self.hy, self.n_docs, self.per_doc = hybrid, n_docs, per_doc

    def candidates(self, q, order, best):
        qb, cand = bigrams(q), []
        for d in order[:self.n_docs]:
            ps = list(self.hy.doc_passages(d))
            ps.sort(key=lambda p: -len(qb & bigrams(self.hy.ps[p][1])))
            picked = ([best[d]] if d in best else []) + [p for p in ps if p != best.get(d)]
            cand += picked[:self.per_doc]
        return cand

    def __call__(self, q, k=3):
        order, best, qv, _ = self.hy.ranked(q)
        cand = self.candidates(q, order, best)
        if not cand:
            return []
        texts = [self.hy.ps[p] for p in cand]
        pv = self.hy.enc.encode(['{} {}'.format(t, x) for t, x in texts], False)
        cos = pv @ qv
        top = np.argsort(-cos)[:k]
        return [(texts[i][0], texts[i][1], float(cos[i])) for i in top]
