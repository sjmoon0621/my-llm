"""우리 75M 임베딩 · BM25 · 둘을 섞은 검색(RRF)을 67만 편 전량에서 잰다 (notes/32 §3).

    .venv/bin/python src/eval_hybrid75.py --ckpt runs/embed_75M_stubC/last.pt --vecs data/wikisum/c75 --tag hybrid_full

eval_kure.py와 같은 BM25 순위(문단 결과 → 문서 첫 등장)·RRF(Σ 1/(60+순위))·깊이 100을 그대로 가져다 쓰고,
밀집 검색만 KURE 대신 embed_ours.py가 만든 75M 문서 벡터 + 같은 체크포인트로 인코딩한 질문을 쓴다.
결과: 체크포인트 폴더에 eval_<tag>.txt(설정+표)와 eval_<tag>_rows.jsonl(문항별 방식별 정답 순위, 100위 밖이면 null).
"""
import argparse
import collections
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from eval_embed75 import encode_ours   # noqa: E402
from eval_kure import DEPTH, KS, bm25_rank, dense_rank, rrf, titles_by_row   # noqa: E402
from train_embed import load_base   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--vecs', required=True, help='embed_ours.py 출력 폴더 (vecs.npy · ids.npy)')
    ap.add_argument('--index', default='harness/data/wiki_ko_20261001', help='BM25 색인 폴더')
    ap.add_argument('--eval', default=os.path.join(ROOT, 'data/sft/wiki_gold_eval_v2.jsonl'))
    ap.add_argument('--tag', required=True)
    a = ap.parse_args()
    from tools import Search

    rows = [json.loads(l) for l in open(a.eval, encoding='utf-8')]
    vd = os.path.join(ROOT, a.vecs)
    vecs = np.load(os.path.join(vd, 'vecs.npy')).astype(np.float32)
    titles = titles_by_row()
    assert len(titles) == len(vecs) == len(np.load(os.path.join(vd, 'ids.npy')))
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    ck, tok, model = load_base(os.path.join(ROOT, a.ckpt), dev)
    e = ck.get('embed') or dict(q_prefix='질문: ', q_len=64)
    qv = encode_ours(model, tok, [r['q'] for r in rows], e['q_prefix'], e['q_len'], dev)
    del model
    search = Search(os.path.join(ROOT, a.index))

    methods = ('BM25', '75M', '혼합')
    hit = {m: collections.defaultdict(collections.Counter) for m in methods}
    rr = {m: collections.defaultdict(float) for m in methods}
    n = collections.Counter()
    recs = []
    for r, v in zip(rows, qv):
        rk = {'BM25': bm25_rank(search, r['q'], DEPTH), '75M': dense_rank(vecs, titles, v, DEPTH)}
        rk['혼합'] = rrf(rk['BM25'], rk['75M'])
        groups = ('전체', r['gold_kind'], r['src'])
        for g in groups:
            n[g] += 1
        rank = {}
        for m in methods:
            pos = next((i + 1 for i, t in enumerate(rk[m]) if t in r['gold']), None)
            rank[m] = pos
            for g in groups:
                for k in KS:
                    hit[m][g][k] += pos is not None and pos <= k
                rr[m][g] += 1 / pos if pos else 0
        recs.append(dict(q=r['q'], gold=r['gold'], src=r['src'], gold_kind=r['gold_kind'], rank=rank))

    out = ['평가 {} · 문항 {} · 색인 67만 편 전량 · BM25 {} · 깊이 {} · RRF k=60'.format(
        os.path.basename(a.eval), len(rows), a.index, DEPTH), '설정 ' + json.dumps(vars(a), ensure_ascii=False),
        '{:<6} {:<10} {:>4} '.format('방식', '묶음', 'n') + ''.join('{:>8}'.format('R@{}'.format(k)) for k in KS) + '{:>8}'.format('MRR')]
    for m in methods:
        for g in ['전체'] + sorted(k for k in n if k != '전체'):
            out.append('{:<6} {:<10} {:>4} '.format(m, g, n[g]) + ''.join('{:>7.1f}%'.format(hit[m][g][k] / n[g] * 100) for k in KS)
                       + '{:>8.3f}'.format(rr[m][g] / n[g]))
    print('\n'.join(out))
    d = os.path.dirname(os.path.join(ROOT, a.ckpt))
    with open(os.path.join(d, 'eval_{}.txt'.format(a.tag)), 'w', encoding='utf-8') as f:
        f.write('\n'.join(out) + '\n')
    with open(os.path.join(d, 'eval_{}_rows.jsonl'.format(a.tag)), 'w', encoding='utf-8') as f:
        for x in recs:
            f.write(json.dumps(x, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
