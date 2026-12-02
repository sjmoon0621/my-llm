"""75M 교차 인코더 리랭커 실전 평가 — 400M Hybrid 단독 vs Hybrid + 75M Reranker (notes/45).

    .venv/bin/python -u src/eval_rerank.py --ckpt runs/36_rerank_75M/best.pt --set B --n-docs 5 --per-doc 2

Set B(215문항) 또는 wiki_gold_eval_v2(290문항)에서:
  1) 400M Hybrid 1차 검색(문서 R@1 · 상위1 문단 적중)
  2) Hybrid 상위 n_docs개 문서 × 문서당 핵심어 상위 per_doc개 문단(총 ≤ n_docs*per_doc 후보)을
     75M 교차 인코더로 채점해 재정렬한 결과(문서 R@1 · 상위1 문단 적중 · 짝 McNemar · 질의당 추가 시간)
를 나란히 비교한다.
"""
import argparse
import json
import math
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'harness/src'))

from bm25 import query_terms, terms_of              # noqa: E402
from tools import Search, is_overview_query         # noqa: E402
import bench2                                       # noqa: E402
import retrieve                                     # noqa: E402
from train_rerank import load_reranker, score_pairs # noqa: E402


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def select_doc_candidates(hy, d, q, best, per_doc=2):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--set', default='B', choices=('B', 'v2'))
    ap.add_argument('--n-docs', type=int, default=5)
    ap.add_argument('--per-doc', type=int, default=2)
    ap.add_argument('--n', type=int, default=0)
    ap.add_argument('--device', default='auto', choices=('auto', 'cuda', 'mps', 'cpu'))
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--index', default='harness/data/wiki_ko_20261001')
    ap.add_argument('--sweep', action='store_true', help='n_docs/per_doc 및 Hybrid RRF 블렌딩 가중치 동시 스윕')
    a = ap.parse_args()

    dev = (a.device if a.device != 'auto' else
           'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    ck, tok, model = load_reranker(a.ckpt if os.path.isabs(a.ckpt) else os.path.join(ROOT, a.ckpt), dev)
    rm = ck.get('rerank') or {}
    q_len, max_len = int(rm.get('q_len', 80)), int(rm.get('max_len', 384))

    s = Search(os.path.join(ROOT, a.index))
    hy = retrieve.Hybrid(s)
    if a.set == 'B':
        rows = bench2.load_sets(['B'])['B']
    else:
        rows = [dict(q=r['q'], gold=r['gold'], keys=None)
                for r in (json.loads(l) for l in open(os.path.join(ROOT, 'data/sft/wiki_gold_eval_v2.jsonl'), encoding='utf-8'))]
    if a.n:
        rows = rows[::max(1, len(rows) // a.n)][:a.n]

    hy_doc, rr_doc, hy_pass, rr_pass = [], [], [], []
    sweep_rows = []
    t_rr = 0.0
    n_cands_tot = 0
    for qi, r in enumerate(rows):
        q = r['q']
        order, best, _, sc_map = hy.ranked(q)
        d0 = order[0]
        p0 = hy.best_passage(d0, q, best)
        hy_doc.append(hy.ps.titles[d0] in r['gold'])
        if r.get('keys'):
            hy_pass.append(p0 is not None and bench2.keys_ok(hy.ps[p0][1], r['keys']))

        cands, meta = [], []
        rrf_top = max(sc_map[order[0]], 1e-9) if order else 1.0
        for dr, d in enumerate(order[:a.n_docs]):
            for pr, p in enumerate(select_doc_candidates(hy, d, q, best, per_doc=a.per_doc)):
                t, x = hy.ps[p]
                cands.append((t, x))
                meta.append((dr, pr, sc_map[d] / rrf_top, t in r['gold'],
                             (bench2.keys_ok(x, r['keys']) if r.get('keys') else None)))
        n_cands_tot += len(cands)
        t0 = time.time()
        scores = score_pairs(model, tok, q, cands, dev, q_len=q_len, max_len=max_len,
                             bs=a.batch_size, use_amp=dev.startswith('cuda'), dyn_pad=(dev != 'mps'))
        t_rr += time.time() - t0
        if dev == 'mps' and (qi + 1) % 50 == 0:
            torch.mps.empty_cache()
        best_i = max(range(len(scores)), key=lambda i: scores[i])
        bt, bx = cands[best_i]
        rr_doc.append(bt in r['gold'])
        if r.get('keys'):
            rr_pass.append(bench2.keys_ok(bx, r['keys']))
        if a.sweep:
            sweep_rows.append([(dr, pr, rrf_n, dh, ph, sc) for (dr, pr, rrf_n, dh, ph), sc in zip(meta, scores)])

    n = len(rows)
    b_d = sum((not h) and r for h, r in zip(hy_doc, rr_doc))
    c_d = sum(h and (not r) for h, r in zip(hy_doc, rr_doc))
    print('=== {} ({}문항 · n_docs={} per_doc={} 평균 {:.1f}후보 · {} {:.0f}ms/q) ==='.format(
        a.set, n, a.n_docs, a.per_doc, n_cands_tot / n, dev, t_rr / n * 1000))
    print('  문서 R@1   : Hybrid {:5.1f}% ({}) → +Rerank {:5.1f}% ({}) | +{} -{} p={:.4f}'.format(
        100 * sum(hy_doc) / n, sum(hy_doc), 100 * sum(rr_doc) / n, sum(rr_doc), b_d, c_d, mcnemar(b_d, c_d)))
    if hy_pass:
        b_p = sum((not h) and r for h, r in zip(hy_pass, rr_pass))
        c_p = sum(h and (not r) for h, r in zip(hy_pass, rr_pass))
        print('  지문 적중  : Hybrid {:5.1f}% ({}) → +Rerank {:5.1f}% ({}) | +{} -{} p={:.4f}'.format(
            100 * sum(hy_pass) / n, sum(hy_pass), 100 * sum(rr_pass) / n, sum(rr_pass), b_p, c_p, mcnemar(b_p, c_p)))
    if a.sweep:
        print('--- 스윕 (score = rerank_logit + w * rrf_norm) ---')
        nd_list = sorted({min(3, a.n_docs), a.n_docs})
        pd_list = sorted({min(2, a.per_doc), a.per_doc})
        for nd in nd_list:
            for pd in pd_list:
                for w in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
                    rd, rp = [], []
                    for q_cands in sweep_rows:
                        sub = [c for c in q_cands if c[0] < nd and c[1] < pd]
                        best_c = max(sub, key=lambda c: c[5] + w * c[2])
                        rd.append(bool(best_c[3]))
                        if hy_pass:
                            rp.append(bool(best_c[4]))
                    bd = sum((not h) and r for h, r in zip(hy_doc, rd))
                    cd = sum(h and (not r) for h, r in zip(hy_doc, rd))
                    line = f'  nd={nd} pd={pd} w={w:3.1f} | doc {100*sum(rd)/n:5.1f}% (+{bd:2d} -{cd:2d} p={mcnemar(bd,cd):.4f})'
                    if hy_pass:
                        bp = sum((not h) and r for h, r in zip(hy_pass, rp))
                        cp = sum(h and (not r) for h, r in zip(hy_pass, rp))
                        line += f' | pass {100*sum(rp)/n:5.1f}% (+{bp:2d} -{cp:2d} p={mcnemar(bp,cp):.4f})'
                    print(line)
    hy.close()


if __name__ == '__main__':
    main()
