"""위키 문서 임베딩 — 우리 GPTv2 임베딩 모델 (notes/30 §13). embed_kure.py와 같은 입력·조각 규칙.

    .venv/bin/python -u src/embed_ours.py --ckpt runs/embed_75M_stubC/last.pt --out data/wikisum/c75 --limit 2000   # 시간 측정
    .venv/bin/python -u src/embed_ours.py --ckpt runs/embed_75M_stubC/last.pt --out data/wikisum/c75                # 전량 (끊겨도 이어감)
    .venv/bin/python -u src/embed_ours.py --out data/wikisum/c75 --merge                                            # 조각 합치기
    # Kaggle T4×2 2병렬 인코딩 (각 GPU가 짝수/홀수 조각 담당 후 --merge):
    CUDA_VISIBLE_DEVICES=0 python -u src/embed_ours.py --ckpt best.pt --out out --amp on --dyn-pad --batch-size 64 --shard 0/2 &
    CUDA_VISIBLE_DEVICES=1 python -u src/embed_ours.py --ckpt best.pt --out out --amp on --dyn-pad --batch-size 64 --shard 1/2 &
    wait && python -u src/embed_ours.py --out out --merge

입력 data/wikisum/embed_input.jsonl(--inp로 변경 가능)을 원래 순서대로 2천 편씩 조각내 --out/part_시작_끝.npy(float16, L2 정규화)로
저장하고, 이미 덮인 구간은 건너뛴다. --merge → vecs.npy(원래 순서) + ids.npy. 구간이 비거나 겹치면 멈춘다.
embed_kure.py는 67만 편 본문을 한꺼번에 올려 16GB 맥에서 메모리가 바닥났다(2026-10-20). 여기서는 입력을 한 줄씩 읽어
지금 조각 2천 편만 메모리에 둔다. 조각마다 캐시를 비운다.
인코딩은 eval_embed75.encode_ours와 같다(\"문서: \" 접두어, 256토큰, 평균 풀링, L2) — 축소 색인 평가와 같은 벡터가 나온다.
진행 로그 \"완료 n/673097편\"은 .dori/progress.json 작업 현황 창이 읽는다.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from eval_embed75 import encode_ours   # noqa: E402
from train_embed import load_base   # noqa: E402

INP = os.path.join(ROOT, 'data/wikisum/embed_input.jsonl')
SHARD = 2000
TOTAL = 673097


def covered(out):
    spans = []
    for p in glob.glob(os.path.join(out, 'part_*_*.npy')):
        if p.endswith('.tmp.npy'):
            continue
        s, e = os.path.basename(p)[5:-4].split('_')
        spans.append((int(s), int(e), p))
    return sorted(spans)


def shards(inp_path, start=0):
    ids, texts, pos, b_idx = [], [], 0, 0
    with open(inp_path, encoding='utf-8') as f:
        for line in f:
            if pos >= start:
                r = json.loads(line)
                ids.append(r['id'])
                texts.append(r['text'])
                if len(texts) == SHARD:
                    yield b_idx, pos + 1 - SHARD, ids, texts
                    ids, texts = [], []
                    b_idx += 1
            else:
                if (pos + 1) % SHARD == 0:
                    b_idx += 1
            pos += 1
    if texts:
        yield b_idx, pos - len(texts), ids, texts


def merge(out, inp_path):
    spans = covered(out)
    pos = 0
    for s, e, _ in spans:
        assert s == pos, '구간 빔 또는 겹침: {} 기대, {} 시작'.format(pos, s)
        pos = e
    vecs = np.concatenate([np.load(p) for _, _, p in spans])
    ids = []
    with open(inp_path, encoding='utf-8') as f:
        for line in f:
            ids.append(json.loads(line)['id'])
    assert len(vecs) == len(ids), (len(vecs), len(ids))
    np.save(os.path.join(out, 'vecs.npy'), vecs)
    np.save(os.path.join(out, 'ids.npy'), np.array(ids, dtype=np.int64))
    print('합침', vecs.shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt')
    ap.add_argument('--out', required=True)
    ap.add_argument('--inp', default=INP, help='embed_input.jsonl 경로')
    ap.add_argument('--limit', type=int, help='앞에서 N편만 (시간 측정, 저장 안 함)')
    ap.add_argument('--merge', action='store_true')
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--device', default='auto', choices=('auto', 'cuda', 'mps', 'cpu'))
    ap.add_argument('--amp', default='auto', choices=('auto', 'on', 'off'),
                    help='CUDA fp16 autocast (auto = CUDA에서만 켬)')
    ap.add_argument('--dyn-pad', action='store_true', help='배치 내 최대 길이(8배수)까지만 패딩')
    ap.add_argument('--shard', default='', help='멀티 GPU 분할 k/n (예: 0/2, 1/2)')
    a = ap.parse_args()
    out = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
    inp_path = a.inp if os.path.isabs(a.inp) else os.path.join(ROOT, a.inp)
    os.makedirs(out, exist_ok=True)
    if a.merge:
        return merge(out, inp_path)

    dev = (a.device if a.device != 'auto' else
           'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    use_amp = (a.amp == 'on') or (a.amp == 'auto' and dev.startswith('cuda'))
    if use_amp and not dev.startswith('cuda'):
        use_amp = False
    if dev.startswith('cuda'):
        torch.backends.cuda.matmul.allow_tf32 = True

    shard_idx, n_shards = 0, 1
    if a.shard:
        k_s, n_s = a.shard.split('/')
        shard_idx, n_shards = int(k_s), int(n_s)
        assert 0 <= shard_idx < n_shards, a.shard

    ckpt_path = a.ckpt if os.path.isabs(a.ckpt) else os.path.join(ROOT, a.ckpt)
    ck, tok, model = load_base(ckpt_path, dev)
    e = ck.get('embed') or dict(d_prefix='문서: ', d_len=256)
    if shard_idx == 0:
        json.dump(dict(ckpt=a.ckpt, d_prefix=e['d_prefix'], d_len=e['d_len'], dim=model.tok_emb.weight.shape[1]),
                  open(os.path.join(out, 'meta.json'), 'w'), ensure_ascii=False)
    if a.limit:
        _, _, _, texts = next(shards(inp_path, 0))
        texts = texts[:a.limit]
        t0 = time.time()
        v = encode_ours(model, tok, texts, e['d_prefix'], e['d_len'], dev, a.batch_size,
                        use_amp=use_amp, dyn_pad=a.dyn_pad)
        sec = time.time() - t0
        print('{}편 {:.1f}초 · {:.1f}편/초 · 67.3만 편 환산 {:.1f}시간 · 벡터 {} · NaN {} · {} amp={} dyn={}'.format(
            len(texts), sec, len(texts) / sec, TOTAL / (len(texts) / sec) / 3600,
            v.shape, int(np.isnan(v).sum()), dev, use_amp, a.dyn_pad))
        return

    done_spans = {(s, e2) for s, e2, _ in covered(out)}
    t0, run = time.time(), 0
    tag = '[shard {}] '.format(a.shard) if a.shard else ''
    for b_idx, start, _, texts in shards(inp_path, 0):
        if b_idx % n_shards != shard_idx:
            continue
        end = start + len(texts)
        if (start, end) in done_spans:
            continue
        p = os.path.join(out, 'part_{:06d}_{:06d}.npy'.format(start, end))
        v = encode_ours(model, tok, texts, e['d_prefix'], e['d_len'], dev, a.batch_size,
                        use_amp=use_amp, dyn_pad=a.dyn_pad).astype(np.float16)
        np.save(p + '.tmp.npy', v)
        os.replace(p + '.tmp.npy', p)
        if dev == 'mps':
            torch.mps.empty_cache()
        run += len(v)
        rate = run / max(time.time() - t0, 1e-9)
        rem_docs = max(0, (TOTAL - end) / n_shards)
        print('{}[{}] 완료 {}/{}편 · {:.1f}편/초 · 남은 시간 {:.1f}시간'.format(
            tag, time.strftime('%m-%d %H:%M'), end, TOTAL, rate, rem_docs / rate / 3600), flush=True)
    print('{}끝'.format(tag))


if __name__ == '__main__':
    main()
