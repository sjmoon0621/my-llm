"""위키 문서 임베딩 — KURE-v1 (검색 상한선 측정용, 실행 경로에는 안 쓴다 · notes/27 결정 4).

    ~/.venvs/my-llm-kure/bin/python src/embed_kure.py --limit 1000     # 시간 측정
    ~/.venvs/my-llm-kure/bin/python src/embed_kure.py                  # 전량 (끊겨도 이어감)
    ~/.venvs/my-llm-kure/bin/python src/embed_kure.py --merge          # 조각 합치기

전용 가상환경(~/.venvs/my-llm-kure: torch, sentence-transformers)에서 돌린다. 프로젝트 .venv에는
transformers를 넣지 않는다 (학습 경로에서 HF를 쓰지 않는 규칙).

입력 data/wikisum/embed_input.jsonl(make_embed_input.py)을 원래 순서대로 2천 편씩 조각내고,
조각 안에서는 길이순으로 묶어 패딩 낭비를 줄인다. 조각마다 data/wikisum/kure/part_시작_끝.npy로 저장하고
이미 덮인 구간은 건너뛴다. 벡터는 L2 정규화 후 float16 (67만 × 1024 × 2B ≈ 1.4GB).
--merge → vecs.npy(원래 순서) + ids.npy. 구간이 비거나 겹치면 멈춘다.

조각 크기를 2만 → 2천으로 줄인 이유 (2026-10-20): 2만 편 조각은 로그가 70분 넘게 한 줄도 안 찍혀
진행·속도를 알 수 없었다. 처음 2만 편 조각(shard_000.npy)은 part_000000_020000.npy로 이름을 바꿔 그대로 쓴다.
진행 로그 "완료 n/673097편"은 .dori/progress.json 진행 창이 읽는다.
"""
import argparse
import glob
import json
import os
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INP = os.path.join(ROOT, 'data/wikisum/embed_input.jsonl')
OUT = os.path.join(ROOT, 'data/wikisum/kure')
SHARD = 2000


def load(limit=None):
    ids, texts = [], []
    with open(INP, encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            ids.append(r['id'])
            texts.append(r['text'])
            if limit and len(ids) >= limit:
                break
    return ids, texts


def encode(model, texts, bs):
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    v = model.encode([texts[i] for i in order], batch_size=bs, normalize_embeddings=True,
                     convert_to_numpy=True, show_progress_bar=False)
    out = np.empty_like(v)
    out[order] = v
    return out.astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, help='앞에서 N편만 (시간 측정, 저장 안 함)')
    ap.add_argument('--merge', action='store_true')
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--max-len', type=int, default=1024)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.merge:
        ids, _ = load()
        spans = covered()
        pos = 0
        for s, e, _ in spans:
            assert s == pos, '구간 빔 또는 겹침: {} 기대, {} 시작'.format(pos, s)
            pos = e
        vecs = np.concatenate([np.load(p) for _, _, p in spans])
        assert len(vecs) == len(ids), (len(vecs), len(ids))
        np.save(os.path.join(OUT, 'vecs.npy'), vecs)
        np.save(os.path.join(OUT, 'ids.npy'), np.array(ids, dtype=np.int64))
        print('합침', vecs.shape)
        return

    import torch
    from sentence_transformers import SentenceTransformer
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = SentenceTransformer('nlpai-lab/KURE-v1', device=dev)
    model.max_seq_length = a.max_len
    if dev == 'mps':
        model.half()
    ids, texts = load(a.limit)
    if a.limit:
        t0 = time.time()
        v = encode(model, texts, a.batch_size)
        sec = time.time() - t0
        print('{}편 {:.1f}초 · {:.1f}편/초 · 67.3만 편 환산 {:.1f}시간 · 벡터 {} · NaN {}'.format(
            len(texts), sec, len(texts) / sec, 673097 / (len(texts) / sec) / 3600, v.shape, int(np.isnan(v).sum())))
        return
    total = len(texts)
    t0 = time.time()
    run = 0
    pos = 0
    for s, e, _ in covered():
        if s == pos:
            pos = e
    while pos < total:
        end = min(pos + SHARD, total)
        p = os.path.join(OUT, 'part_{:06d}_{:06d}.npy'.format(pos, end))
        v = encode(model, texts[pos:end], a.batch_size)
        np.save(p + '.tmp.npy', v)
        os.replace(p + '.tmp.npy', p)
        run += len(v)
        rate = run / (time.time() - t0)
        print('[{}] 완료 {}/{}편 · {:.1f}편/초 · 남은 시간 {:.1f}시간'.format(
            time.strftime('%m-%d %H:%M'), end, total, rate, (total - end) / rate / 3600), flush=True)
        pos = end
    print('끝')


def covered():
    spans = []
    for p in glob.glob(os.path.join(OUT, 'part_*_*.npy')):
        if p.endswith('.tmp.npy'):
            continue
        s, e = os.path.basename(p)[5:-4].split('_')
        spans.append((int(s), int(e), p))
    return sorted(spans)


if __name__ == '__main__':
    main()
