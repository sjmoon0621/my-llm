"""KURE를 교사로 쓰는 75M 임베딩 증류용 데이터 (notes/31 §3~4).

    ~/.venvs/my-llm-kure/bin/python src/make_distill_data.py
    ~/.venvs/my-llm-kure/bin/python src/make_distill_data.py --wiki 30000

입력 data/embed75/pairs_train.jsonl (make_embed_pairs.py) 중 rag 전부 + wiki 앞에서 N쌍 (이미 섞여 있다).
출력 data/embed75/distill.jsonl — 한 줄에 {"q", "d", "title", "src", "neg_d", "neg_title", "neg_rank"}
     data/embed75/distill_tq.npy · distill_tp.npy · distill_tn.npy — 질문·정답·오답의 KURE 벡터 (float16, L2 정규화)

어려운 오답: 질문의 KURE 벡터로 67만 편(data/wikisum/kure/vecs.npy)을 검색해 순위 10~50위 중 하나를 고른다.
1~9위는 사실 정답일 수 있어 뺀다 (RocketQA의 거짓 오답 제거). 정답과 같은 제목, 평가 gold 문서는 후보에서 뺀다.
위키 문서의 교사 벡터는 vecs.npy를 그대로 쓴다. 제목을 지우기 전 원문으로 만든 벡터라 학생이 보는 텍스트와 조금 다르다 (근사).
rag 문단은 embed_input에 없어서 KURE로 새로 인코딩한다.
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from make_embed_pairs import DOC_CHARS, strip_title   # noqa: E402

OUT = os.path.join(ROOT, 'data/embed75')
NEG_LO, NEG_HI = 10, 50


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wiki', type=int, default=30000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'

    gold = set()
    for line in open(os.path.join(ROOT, 'data/sft/wiki_gold_eval_v2.jsonl'), encoding='utf-8'):
        gold.update(json.loads(line)['gold'])
    pairs = [json.loads(l) for l in open(os.path.join(OUT, 'pairs_train.jsonl'), encoding='utf-8')]
    rows = [r for r in pairs if r['src'] == 'rag'] + [r for r in pairs if r['src'] == 'wiki'][:a.wiki]

    titles, texts = [], []
    for line in open(os.path.join(ROOT, 'data/wikisum/embed_input.jsonl'), encoding='utf-8'):
        r = json.loads(line)
        titles.append(r['title'])
        texts.append(r['text'])
    row_of = {t: i for i, t in enumerate(titles)}
    vecs = np.load(os.path.join(ROOT, 'data/wikisum/kure/vecs.npy'))

    from sentence_transformers import SentenceTransformer
    kure = SentenceTransformer('nlpai-lab/KURE-v1', device=dev)
    kure.max_seq_length = 512
    if dev == 'mps':
        kure.half()
    enc = lambda xs: kure.encode(xs, batch_size=64, normalize_embeddings=True, convert_to_numpy=True,
                                  show_progress_bar=False).astype(np.float16)
    t0 = time.time()
    tq = enc([r['q'] for r in rows])
    print('질문 {}개 인코딩 {:.0f}초'.format(len(rows), time.time() - t0), flush=True)

    tp = np.empty_like(tq)
    rag_idx = [i for i, r in enumerate(rows) if r['src'] == 'rag']
    t0 = time.time()
    tp[rag_idx] = enc([rows[i]['d'] for i in rag_idx])
    print('rag 문단 {}개 인코딩 {:.0f}초'.format(len(rag_idx), time.time() - t0), flush=True)
    for i, r in enumerate(rows):
        if r['src'] == 'wiki':
            tp[i] = vecs[row_of[r['title']]]

    D = torch.from_numpy(vecs).to(dev)
    neg_rows, neg_ranks = [], []
    t0 = time.time()
    for s in range(0, len(rows), 512):
        q = torch.from_numpy(tq[s:s + 512]).to(dev)
        top = torch.topk(q @ D.T, NEG_HI, dim=1).indices.cpu().numpy()
        for j, cand in enumerate(top):
            r = rows[s + j]
            ok = [(k + 1, c) for k, c in enumerate(cand[NEG_LO - 1:], start=NEG_LO - 1)
                  if titles[c] != r['title'] and titles[c] not in gold]
            rank, c = rng.choice(ok) if ok else (None, None)
            neg_rows.append(c)
            neg_ranks.append(rank)
    print('오답 검색 {:.0f}초'.format(time.time() - t0), flush=True)

    keep = [i for i, c in enumerate(neg_rows) if c is not None]
    tn = np.stack([vecs[neg_rows[i]] for i in keep])
    with open(os.path.join(OUT, 'distill.jsonl'), 'w', encoding='utf-8') as f:
        for i in keep:
            c = neg_rows[i]
            f.write(json.dumps(dict(rows[i], neg_d=strip_title(titles[c], texts[c])[:DOC_CHARS],
                                    neg_title=titles[c], neg_rank=neg_ranks[i]), ensure_ascii=False) + '\n')
    np.save(os.path.join(OUT, 'distill_tq.npy'), tq[keep])
    np.save(os.path.join(OUT, 'distill_tp.npy'), tp[keep])
    np.save(os.path.join(OUT, 'distill_tn.npy'), tn)
    pos = (tq[keep].astype(np.float32) * tp[keep].astype(np.float32)).sum(1)
    neg = (tq[keep].astype(np.float32) * tn.astype(np.float32)).sum(1)
    print('저장 {}쌍 (rag {} · wiki {}) · 오답 못 찾음 {} · 교사 유사도 정답 평균 {:.3f} / 오답 평균 {:.3f} / 오답이 더 높은 쌍 {:.1%}'.format(
        len(keep), sum(rows[i]['src'] == 'rag' for i in keep), sum(rows[i]['src'] == 'wiki' for i in keep),
        len(rows) - len(keep), pos.mean(), neg.mean(), (neg > pos).mean()))


if __name__ == '__main__':
    main()
