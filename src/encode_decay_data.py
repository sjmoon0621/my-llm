"""감쇠 구간에 섞을 고품질 토큰 파일 만들기 (train_gpt.py --decay-data용)

    .venv/bin/python -u src/encode_decay_data.py --src data/cleaned/nikl_2025/nikl.jsonl \\
        --tok data/tokenizer/bpe_v5.json --out data/cleaned/decay_nikl_v5 --max-tokens 300000000

출력: <out>/tokens_train.bin, tokens_val.bin (uint16, 헤더 없음), split.json

문서를 시드로 섞은 뒤 --max-tokens까지 담는다. 앞에서부터 자르면 파일 이름순(문학 → 정보)으로 장르가 치우친다.
val은 40편에 1편. 원래 코퍼스 val은 영어·코드까지 섞여 있어 "한국어가 좋아졌나"를 따로 보려면 이 몫이 필요하다.
토크나이저가 다르면(75M은 v5, 400M은 v6) 파일을 따로 만든다.
"""
import argparse
import json
import os
import random
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE                                            # noqa: E402

VAL_EVERY = 40
CACHE_MAX = 500_000
_tok = None


def _init(path):
    global _tok
    _tok = BPE.load(path)


def _encode(job):
    src, offset = job
    with open(src, 'rb') as f:
        f.seek(offset)
        text = json.loads(f.readline())['text']
    ids = np.fromiter(_tok.encode(text), dtype=np.uint16)
    if len(_tok._cache) > CACHE_MAX:
        _tok._cache.clear()
    return np.append(ids, np.uint16(_tok.eot_id)).tobytes(), len(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--tok', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-tokens', type=int, default=0, help='train 토큰 상한. 0이면 전부')
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--seed', type=int, default=20261104)
    a = ap.parse_args()

    offsets, pos = [], 0
    with open(a.src, 'rb') as f:
        for line in f:
            offsets.append(pos)
            pos += len(line)
    random.Random(a.seed).shuffle(offsets)

    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    n_tr = n_va = d_tr = d_va = chars = 0
    with open(os.path.join(a.out, 'tokens_train.bin'), 'wb') as ftr, \
            open(os.path.join(a.out, 'tokens_val.bin'), 'wb') as fva, \
            Pool(a.workers, _init, (a.tok,)) as pool:
        for k, (raw, nc) in enumerate(pool.imap(_encode, [(a.src, o) for o in offsets], chunksize=4)):
            n = len(raw) // 2
            if k % VAL_EVERY == 0:
                fva.write(raw); n_va += n; d_va += 1
            else:
                ftr.write(raw); n_tr += n; d_tr += 1; chars += nc
            if (k + 1) % 200 == 0:
                print('{}/{} 권 · train {:,} 토큰 · {:.0f}초'.format(k + 1, len(offsets), n_tr, time.time() - t0), flush=True)
            if a.max_tokens and n_tr >= a.max_tokens:
                pool.terminate()
                break
    meta = dict(src=a.src, tokenizer=a.tok, format='bin-uint16', seed=a.seed, n_train_tokens=n_tr, n_val_tokens=n_va,
                train_docs=d_tr, val_docs=d_va, chars_per_token=chars / max(1, n_tr), val_every=VAL_EVERY)
    json.dump(meta, open(os.path.join(a.out, 'split.json'), 'w'), ensure_ascii=False, indent=1)
    print('완료', meta, '{:.0f}초'.format(time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
