"""검색기 교체판 — BM25 · 혼합(BM25 + 400M/75M 임베딩, RRF) · 400M/75M 교차 인코더 리랭커(CrossRerank).

    import retrieve
    hy = retrieve.Hybrid(Search())               # [(title, text, score)] — Search와 같은 모양
    rr = retrieve.CrossRerank(hy)                # 400M Hybrid + 400M ListKL 교차 인코더 재정렬 (기본값)

세 검색기 모두 Search와 같은 호출 모양 `(q, k) -> [(title, text, score)]`이라 loop.py·bench2.py에서 바꿔 끼운다.

────────────────────────────────────────────────────────────────
혼합 (Hybrid)
────────────────────────────────────────────────────────────────
문서 순위 둘을 RRF(Σ 1/(60+순위))로 섞는다. eval_hybrid75.py(67만 편 전량 400M+BM25 R@1 65.2% · R@20 92.4%)와 같은 규칙:
  BM25 순위  = 300자 조각 검색 결과를 문서로 올려 처음 등장 순 (깊이 100)
  임베딩 순위 = 400M 임베딩(35_embed_400M_pilot/best.pt, data/wikisum/e400 · 없으면 75M stubC/c75 자동 폴백)
               질문 벡터 · 문서 벡터(요약/원문 앞부분 256토큰) 내적 (깊이 100)
문서를 고른 뒤 넘길 문단: 개요 질문은 첫 문단, 일반 질문은 제목에 없는 질문 핵심어(단어·2-gram) + BM25 최상위 보너스로 선택.
벡터 행 i = 색인 문서 번호 i (둘 다 위키 jsonl 순서).

────────────────────────────────────────────────────────────────
교차 인코더 재정렬 (CrossRerank) — 400M ListKL 기본 · 75M CE 폴백 (notes/45, notes/49)
────────────────────────────────────────────────────────────────
Bi-encoder 재정렬(구 Rerank)은 문서 요약 학습 한계로 Set B 지문 적중이 70%→54%로 하락해 폐기하고,
질문+문단을 함께 어텐션하는 교차 인코더를 학습했다:
  1순위: 400M Listwise Soft-KL (37_rerank_400M_listkl/best.pt, DeepSeek 0~10점 13,764그룹 증류)
         Hybrid 상위 n_docs=5개 문서 × 문서당 per_doc=3개 문단(평균 ~12.7후보), rrf_weight=3.0 결합.
         실측(505문항): Set B 문서 R@1 84.2%→92.1% · 지문 적중 72.6%→88.4%(75M 대비 +9.8%p, p<0.0001),
         wiki_gold_eval_v2 문서 R@1 61.7%→72.1%(외부 KURE-v1 단독 70.7% 추월) · 통합 505문항 80.6%(407/505, p=0.0001).
  폴백 : 75M CE (36_rerank_75M/best.pt) — 400M 체크포인트가 없을 때 자동 사용 (n_docs=3, rrf_weight=4.0).
"""
import collections
import os
import re
import threading

import numpy as np
import torch

import _paths                                    # noqa: F401
from bm25 import query_terms, terms_of
from index import top_passages
from tools import compress_passage, homonym_penalty, is_overview_query, wants_fresh_web

RRF_K = 60
DEPTH = 100
DENSE_MIN = 0.67
DENSE_BM25_FLOOR = 0.62
RERANK_MIN_LOGIT = 0.0
DOT_CHUNK = 65536
EMB_CKPT = 'runs/35_embed_400M_pilot/best.pt'
EMB_VECS = 'data/wikisum/e400'
EMB_CANDIDATES = (
    ('400M', EMB_CKPT, EMB_VECS),
    ('75M', 'runs/embed_75M_stubC/last.pt', 'data/wikisum/c75'),
)
RERANK_CKPT = 'runs/37_rerank_400M_listkl/best.pt'
RERANK_CANDIDATES = (
    ('400M', RERANK_CKPT, 5, 3, 3.0),
    ('75M', 'runs/36_rerank_75M/best.pt', 3, 3, 4.0),
)
RERANK_N_DOCS = 5
RERANK_PER_DOC = 3
RERANK_RRF_WEIGHT = 3.0
_UNSET = object()


def resolve_rerank_assets(ckpt=None):
    """사용 가능한 최상위 교차 인코더 리랭커 (tag, ckpt, n_docs, per_doc, rrf_weight)를 고른다."""
    if ckpt:
        p = _resolve_asset(ckpt)
        if os.path.isfile(p):
            return 'custom', ckpt, RERANK_N_DOCS, RERANK_PER_DOC, RERANK_RRF_WEIGHT
        return None
    # release/run.py가 런타임에 retrieve.RERANK_CKPT를 덮어쓴 경우를 최우선 존중한다.
    if RERANK_CKPT != RERANK_CANDIDATES[0][1]:
        if os.path.isfile(_resolve_asset(RERANK_CKPT)):
            return 'custom', RERANK_CKPT, RERANK_N_DOCS, RERANK_PER_DOC, RERANK_RRF_WEIGHT
        return None
    for tag, c, nd, pd, rw in RERANK_CANDIDATES:
        if os.path.isfile(_resolve_asset(c)):
            return tag, c, nd, pd, rw
    return None


def rerank_available(ckpt=None):
    """교차 인코더 리랭커 체크포인트(400M 기본 · 75M 폴백)가 로컬에 있는지 확인한다."""
    return resolve_rerank_assets(ckpt) is not None


def _resolve_asset(path):
    return path if os.path.isabs(path) else os.path.join(_paths.ROOT, path)


def _valid_pair(search, ckpt, vecs):
    ckpt_path = _resolve_asset(ckpt)
    vecs_path = os.path.join(_resolve_asset(vecs), 'vecs.npy')
    if not (os.path.isfile(ckpt_path) and os.path.isfile(vecs_path)):
        return False
    try:
        v = np.load(vecs_path, mmap_mode='r')
        return v.ndim == 2 and len(v) == len(search.ps.titles)
    except Exception:
        return False


def resolve_hybrid_assets(search, ckpt=None, vecs=None):
    """현재 색인과 짝이 맞는 임베딩 (label, ckpt, vecs)를 고른다. 기본은 400M 우선, 없으면 75M 폴백."""
    if search is None:
        return None
    if ckpt is not None or vecs is not None:
        c, v = ckpt or EMB_CKPT, vecs or EMB_VECS
        return ('custom', c, v) if _valid_pair(search, c, v) else None
    for label, c, v in EMB_CANDIDATES:
        if _valid_pair(search, c, v):
            return (label, c, v)
    return None


def hybrid_available(search, ckpt=None, vecs=None):
    """현재 색인과 짝이 맞는 임베딩 체크포인트·문서 벡터가 로컬에 있는지 확인한다."""
    return resolve_hybrid_assets(search, ckpt=ckpt, vecs=vecs) is not None


def bigrams(s):
    s = re.sub(r'\s+', '', s)
    return {s[i:i + 2] for i in range(len(s) - 1)}


class Encoder:
    """GPTv2 임베딩 질문·문단 인코더 (첫 encode() 호출 시 지연 로드)."""
    def __init__(self, ckpt=EMB_CKPT, device='cpu'):
        self._ckpt_path = _resolve_asset(ckpt)
        if not os.path.isfile(self._ckpt_path):
            raise FileNotFoundError(self._ckpt_path)
        self.dev = device
        self._lock = threading.Lock()
        self.tok = self.model = None
        self._batch_ids = self._embed = None
        self.qp, self.ql = '질문: ', 64
        self.dp, self.dl = '문서: ', 256

    def _ensure_model(self):
        if self.model is not None:
            return
        with self._lock:
            if self.model is not None:
                return
            import sys
            src_dir = os.path.join(_paths.ROOT, 'src')
            if src_dir not in sys.path:
                sys.path.insert(0, src_dir)
            from train_embed import load_base, batch_ids, embed
            ck, tok, model = load_base(self._ckpt_path, self.dev)
            model.eval()
            e = ck.get('embed') or {}
            self.qp, self.ql = e.get('q_prefix', '질문: '), e.get('q_len', 64)
            self.dp, self.dl = e.get('d_prefix', '문서: '), e.get('d_len', 256)
            self._batch_ids, self._embed, self.tok, self.model = batch_ids, embed, tok, model

    @torch.no_grad()
    def encode(self, texts, query):
        self._ensure_model()
        prefix, n = (self.qp, self.ql) if query else (self.dp, self.dl)
        # CPU/CUDA에서는 동적 패딩으로 짧은 질문 지연 단축 (인과 마스크 + 패딩 제외 평균이라 동일 벡터).
        dyn = self.dev != 'mps'
        idx, mask = self._batch_ids(self.tok, texts, prefix, n, self.dev, dyn_pad=dyn)
        return self._embed(self.model, idx, mask).float().cpu().numpy()


class Hybrid:
    def __init__(self, search, encoder=None, vecs=None, depth=DEPTH, dense_min=DENSE_MIN):
        self.search, self.depth, self.dense_min = search, depth, dense_min
        self.bm, self.ps = search.bm, search.ps
        self.emb_label = 'custom'
        ckpt_sel = EMB_CKPT
        if encoder is None and vecs is None:
            picked = resolve_hybrid_assets(search)
            if picked is not None:
                self.emb_label, ckpt_sel, vecs = picked
        vecs = vecs or EMB_VECS
        self.enc = encoder or Encoder(ckpt=ckpt_sel)
        vecs_path = os.path.join(_resolve_asset(vecs), 'vecs.npy')
        v = np.load(vecs_path, mmap_mode='r')
        if len(v) != len(self.ps.titles):
            raise ValueError('문서 벡터 {}개 ≠ 색인 문서 {}개'.format(len(v), len(self.ps.titles)))
        # float16 mmap을 그대로 유지하고 질의 시 청크 내적한다 (RAM 복사 방지).
        self.vecs = v
        self._last_bm25 = 0.0
        self._last_cos = 0.0

    def close(self):
        self.vecs = None

    def doc_passages(self, d):
        lo, hi = np.searchsorted(self.ps.doc, [d, d + 1])
        return range(int(lo), int(hi))

    def bm25_docs(self, q):
        docs, best = [], {}
        self._last_bm25 = 0.0
        for p, s in top_passages(self.bm, self.ps, query_terms(q), self.depth * 4):
            if not docs:
                self._last_bm25 = float(s)
            d = int(self.ps.doc[p])
            if d not in best:
                best[d] = p
                docs.append(d)
                if len(docs) == self.depth:
                    break
        return docs, best

    def _dot_all(self, qv):
        n = len(self.vecs)
        if self.vecs.dtype == np.float32:
            return self.vecs @ qv
        scores = np.empty(n, dtype=np.float32)
        for i in range(0, n, DOT_CHUNK):
            scores[i:i + DOT_CHUNK] = self.vecs[i:i + DOT_CHUNK].astype(np.float32) @ qv
        return scores

    def dense_docs(self, q, qv=None):
        qv = self.enc.encode([q], True)[0] if qv is None else qv
        n = len(self.vecs)
        if n == 0:
            self._last_cos = 0.0
            return [], qv
        s = self._dot_all(qv)
        k = min(self.depth, n)
        if k >= n:
            top = np.argsort(-s)
        else:
            top = np.argpartition(-s, k)[:k]
            top = top[np.argsort(-s[top])]
        self._last_cos = float(s[top[0]]) if len(top) else 0.0
        return [int(i) for i in top], qv

    def ranked(self, q):
        """(RRF 문서 순서, BM25 최고 문단 dict, 질문 벡터, RRF 점수 dict)."""
        bdocs, best = self.bm25_docs(q)
        ddocs, qv = self.dense_docs(q)
        sc = collections.defaultdict(float)
        for r in (bdocs, ddocs):
            for i, d in enumerate(r):
                sc[d] += 1 / (RRF_K + i + 1)
        for d in list(sc):
            pen = homonym_penalty(q, self.ps.titles[d])
            if pen < 1.0:
                sc[d] *= pen
        matcher = getattr(self.search, 'title_matches', None)
        if callable(matcher):
            for rank, d in enumerate(matcher(q)[:2]):
                title = self.ps.titles[d]
                if '(' in title:
                    continue
                overview = is_overview_query(q, title)
                if d in sc or overview:
                    w = (1.6 if overview else 0.5) * (1.0 if rank == 0 else 0.5)
                    sc[d] += w / (RRF_K + 1)
        return sorted(sc, key=lambda d: -sc[d]), best, qv, sc

    def best_passage(self, d, q, best):
        ps = list(self.doc_passages(d))
        if not ps:
            return None
        title = self.ps.titles[d]
        if is_overview_query(q, title) or len(ps) == 1:
            return ps[0]
        qt = set(query_terms(q))
        tt = set(terms_of(None, title))
        # 문서 제목은 모든 조각에 반복되므로 제목에 없는 질문 핵심어(단어 + 2-gram)로 문단을 고른다.
        extra_w = [w for w in qt if w not in tt]
        extra_bg = set()
        for w in extra_w:
            extra_bg.update(terms_of(None, w))
        if not extra_bg:
            return best.get(d, ps[0])
        bm_top = best.get(d)
        best_p, best_sc = ps[0], -1.0
        for idx, p in enumerate(ps):
            txt = self.ps[p][1]
            pt = set(terms_of(None, txt))
            overlap = len(extra_bg & pt)
            w_bonus = sum(1.5 for w in extra_w if len(w) >= 2 and w in txt)
            bm_bonus = 0.4 if p == bm_top else 0.0
            sc = overlap + w_bonus + bm_bonus - 0.01 * idx
            if sc > best_sc:
                best_sc, best_p = sc, p
        return best_p

    def is_relevant(self, hits, rag_min):
        if not hits:
            return False
        return self._last_cos >= self.dense_min or (
            self._last_bm25 >= float(rag_min) and self._last_cos >= DENSE_BM25_FLOOR
        )

    def __call__(self, q, k=3):
        order, best, _, sc = self.ranked(q)
        out = []
        for d in order:
            p = self.best_passage(d, q, best)
            if p is None:
                continue
            t, x = self.ps[p]
            out.append((t, x, sc[d]))
            if len(out) == k:
                break
        return out


class Rerank:
    def __init__(self, hybrid, n_docs=8, per_doc=3):
        self.hy, self.n_docs, self.per_doc = hybrid, n_docs, per_doc

    def is_relevant(self, hits, rag_min):
        return self.hy.is_relevant(hits, rag_min)

    def close(self):
        self.hy.close()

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


def _select_doc_candidates(hy, d, q, best, per_doc=RERANK_PER_DOC):
    """문서 d에서 리랭킹할 후보 문단 최대 per_doc개를 고른다 (첫 문단 + 비제목 핵심어 상위 문단)."""
    ps = list(hy.doc_passages(d))
    if not ps:
        return []
    title = hy.ps.titles[d]
    if is_overview_query(q, title) or len(ps) == 1:
        return [ps[0]]
    qt = set(query_terms(q))
    tt = set(terms_of(None, title))
    extra_w = [w for w in qt if w not in tt]
    extra_bg = set()
    for w in extra_w:
        extra_bg.update(terms_of(None, w))
    bm_top = best.get(d)
    scored = []
    for idx, p in enumerate(ps):
        txt = hy.ps[p][1]
        ov = len(extra_bg & set(terms_of(None, txt))) if extra_bg else 0
        wb = sum(1.5 for w in extra_w if len(w) >= 2 and w in txt)
        bb = 0.4 if p == bm_top else 0.0
        scored.append((ov + wb + bb - 0.01 * idx, -idx, p))
    scored.sort(reverse=True)
    picked = [p for _, _, p in scored[:per_doc]]
    if per_doc >= 2 and ps[0] not in picked:
        picked[-1] = ps[0]
    return picked


class CrossRerank:
    """400M Hybrid + 400M ListKL(폴백 75M CE) 교차 인코더 리랭커 (RRF prior 결합, notes/45, notes/49).

    Search/Hybrid와 동일한 `(q, k) -> [(title, text, score)]` 및 `is_relevant` 인터페이스.
    """
    def __init__(self, hybrid, ckpt=None, n_docs=None, per_doc=None,
                 rrf_weight=None, device='cpu', scorer=None, batch_size=16, min_logit=_UNSET):
        self.hy = hybrid
        resolved = resolve_rerank_assets(ckpt) if scorer is None else None
        if resolved is not None:
            self.tag, ckpt_sel, d_nd, d_pd, d_rw = resolved
        else:
            self.tag, ckpt_sel, d_nd, d_pd, d_rw = 'custom', (ckpt or RERANK_CKPT), RERANK_N_DOCS, RERANK_PER_DOC, RERANK_RRF_WEIGHT
        self.n_docs = d_nd if n_docs is None else n_docs
        self.per_doc = d_pd if per_doc is None else per_doc
        self.rrf_weight = float(d_rw if rrf_weight is None else rrf_weight)
        self.dev = device
        self.batch_size = batch_size
        self._scorer = scorer
        self.min_logit = (None if scorer is not None else RERANK_MIN_LOGIT) if min_logit is _UNSET else min_logit
        self._last_rr_max = None
        self._lock = threading.Lock()
        self.tok = self.model = self._score_pairs = None
        self.q_len, self.max_len = 80, 384
        self._ckpt_path = None
        if scorer is None:
            self._ckpt_path = _resolve_asset(ckpt_sel)
            if not os.path.isfile(self._ckpt_path):
                raise FileNotFoundError(self._ckpt_path)

    def _ensure_model(self):
        if self.model is not None:
            return
        with self._lock:
            if self.model is not None:
                return
            import sys
            src_dir = os.path.join(_paths.ROOT, 'src')
            if src_dir not in sys.path:
                sys.path.insert(0, src_dir)
            from train_rerank import load_reranker, score_pairs
            ck, tok, model = load_reranker(self._ckpt_path, self.dev)
            rm = ck.get('rerank') or {}
            self.q_len = int(rm.get('q_len', 80))
            self.max_len = int(rm.get('max_len', 384))
            self._score_pairs, self.tok, self.model = score_pairs, tok, model

    def is_relevant(self, hits, rag_min):
        if not self.hy.is_relevant(hits, rag_min):
            return False
        if self.min_logit is not None and self._last_rr_max is not None and self._last_rr_max < float(self.min_logit):
            return False
        return True

    def close(self):
        self.hy.close()

    def _score(self, q, pairs):
        if self._scorer is not None:
            return list(self._scorer(q, pairs))
        self._ensure_model()
        return self._score_pairs(
            self.model, self.tok, q, pairs, self.dev,
            q_len=self.q_len, max_len=self.max_len, bs=self.batch_size,
            use_amp=isinstance(self.dev, str) and self.dev.startswith('cuda'),
            dyn_pad=(self.dev != 'mps'),
        )

    def __call__(self, q, k=3):
        self._last_rr_max = None
        order, best, _, sc_map = self.hy.ranked(q)
        if not order:
            return []
        rrf_top = max(sc_map[order[0]], 1e-9)
        cands, meta = [], []
        for d in order[:self.n_docs]:
            rrf_n = sc_map[d] / rrf_top
            for p in _select_doc_candidates(self.hy, d, q, best, per_doc=self.per_doc):
                t, x = self.hy.ps[p]
                cands.append((t, x))
                meta.append((d, rrf_n, t, x))
        if not cands:
            return []
        rr_scores = self._score(q, cands)
        self._last_rr_max = float(max(rr_scores)) if rr_scores else None
        ranked = []
        for (d, rrf_n, t, x), rs in zip(meta, rr_scores):
            ranked.append((float(rs) + self.rrf_weight * rrf_n, d, t, x))
        ranked.sort(key=lambda r: -r[0])
        # 상위 k는 서로 다른 문서의 최고 문단 우선 반환 (rag_k=2 중복 문서 방지)
        out, seen_docs = [], set()
        for sc, d, t, x in ranked:
            if d in seen_docs:
                continue
            seen_docs.add(d)
            out.append((t, x, sc))
            if len(out) == k:
                break
        return out


class HybridWebSearch:
    """로컬 검색기(CrossRerank/Hybrid/Search)와 WebSearch를 결합한다.

    - 최신성 질의(wants_fresh_web) 또는 로컬 검색기 부재 → WebSearch 직행
    - 일반 지식 질의 → 로컬 우선 조회, 관련성 미달 + web_enabled면 WebSearch 폴백
    - 웹 결과는 가능하면 로컬 CrossRerank._score로 재정렬하고 총 max_total_chars 이내로 압축한다.
    """
    has_web = True

    def __init__(self, local=None, web=None, web_enabled=True, max_total_chars=1000, rag_min_default=20.0):
        self.local = local
        self.web = web
        self.web_enabled = bool(web_enabled)
        self.max_total_chars = int(max_total_chars)
        self.rag_min_default = float(rag_min_default)
        self._last_source = 'local'

    def _local_relevant(self, hits, rag_min):
        if not hits:
            return False
        if self.local is not None and callable(getattr(self.local, 'is_relevant', None)):
            return bool(self.local.is_relevant(hits, rag_min))
        return float(hits[0][2]) >= float(rag_min)

    def _rerank_and_compress_web(self, q, hits, k):
        if not hits:
            return []
        ranked = list(hits)
        scorer = getattr(self.local, '_score', None) if self.local is not None else None
        if callable(scorer):
            try:
                scores = scorer(q, [(t, x) for t, x, _ in ranked])
                if len(scores) == len(ranked):
                    ranked = [(t, x, float(s)) for (t, x, _), s in zip(ranked, scores)]
                    ranked.sort(key=lambda r: -r[2])
            except Exception:
                pass
        picked = [(str(t), str(x), float(s)) for t, x, s in ranked[:max(1, int(k))]]
        total_chars = sum(len(t) + len(x) for t, x, _ in picked)
        if total_chars > self.max_total_chars:
            picked = [(t, compress_passage(q, x, keep=2), s) for t, x, s in picked]
            total_chars = sum(len(t) + len(x) for t, x, _ in picked)
        if total_chars > self.max_total_chars:
            title_sum = sum(len(t) for t, _, _ in picked)
            rem_budget = max(0, self.max_total_chars - title_sum)
            per_hit = rem_budget // len(picked)
            extra = rem_budget % len(picked)
            out = []
            for idx, (t, x, s) in enumerate(picked):
                allow = per_hit + (1 if idx < extra else 0)
                out.append((t, x[:allow].rstrip(), s))
            picked = out
        return picked

    def __call__(self, q, k=3, rag_min=None, web_enabled=None):
        use_web = self.web_enabled if web_enabled is None else bool(web_enabled)
        threshold = self.rag_min_default if rag_min is None else float(rag_min)
        k = max(1, int(k))
        if use_web and self.web is not None and (self.local is None or wants_fresh_web(q)):
            raw_web = self.web(q, max(k * 2, 5))
            web_hits = self._rerank_and_compress_web(q, raw_web, k)
            if web_hits:
                self._last_source = 'web'
                return web_hits
            if self.local is None:
                self._last_source = 'web'
                return []
        if self.local is not None:
            local_hits = self.local(q, k)
            self._last_source = 'local'
            if self._local_relevant(local_hits, threshold) or not use_web or self.web is None:
                return local_hits
            raw_web = self.web(q, max(k * 2, 5))
            web_hits = self._rerank_and_compress_web(q, raw_web, k)
            if web_hits:
                self._last_source = 'web'
                return web_hits
            return local_hits
        return []

    def is_relevant(self, hits, rag_min):
        if self._last_source == 'web':
            if self.web is not None and callable(getattr(self.web, 'is_relevant', None)):
                return bool(self.web.is_relevant(hits, rag_min))
            return bool(hits)
        return self._local_relevant(hits, rag_min)

    def close(self):
        if self.local is not None and hasattr(self.local, 'close'):
            self.local.close()
        if self.web is not None and hasattr(self.web, 'close'):
            self.web.close()


def build_retriever(search, use_rerank=True, emb_ckpt=None, emb_vecs=None, emb_device='cpu',
                    rerank_ckpt=None, rerank_device='cpu', web_search=None, enable_web=False):
    """가능한 최상위 검색기(CrossRerank → Hybrid → BM25, 선택적 HybridWebSearch 래핑)와 이름표를 돌려준다."""
    local, label = None, 'off'
    if search is not None:
        if not hybrid_available(search, ckpt=emb_ckpt, vecs=emb_vecs):
            local, label = search, 'bm25'
        else:
            hy = Hybrid(search, encoder=(Encoder(emb_ckpt or resolve_hybrid_assets(search)[1], device=emb_device)
                                         if emb_device != 'cpu' or emb_ckpt else None),
                        vecs=emb_vecs)
            if use_rerank and rerank_available(rerank_ckpt):
                local, label = CrossRerank(hy, ckpt=rerank_ckpt, device=rerank_device), 'hybrid+rerank'
            else:
                local, label = hy, 'hybrid'
    if enable_web or web_search is not None:
        wrapped = HybridWebSearch(local, web=web_search, web_enabled=bool(enable_web))
        return wrapped, (label if local is not None else 'web')
    return local, label
