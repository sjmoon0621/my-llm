"""위치별 손실 — 긴 문맥을 실제로 쓰는가.   (notes/25 §6, 400M 문맥 결정용)

    python src/eval_positions.py --data data/cleaned/corpus_v5 --T 4096 --ckpts runs/A/best.pt runs/B/best.pt

val에서 <|endoftext|>가 없는 길이 T 창을 모아(한 문서 안에서만 — 문서 경계를 넘으면 뒤쪽 위치가
앞 문서를 못 쓰는 게 당연해 측정이 무의미하다), 위치 구간별 평균 손실을 잰다.
모델의 학습 문맥보다 긴 T도 잰다 — RoPE는 위치 표가 없어 그대로 돌지만, 안 배운 거리에서 손실이 튀는지가 요점이다.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_v2 import GPTv2                                     # noqa: E402

EDGES = [0, 256, 512, 1024, 2048, 4096, 8192]


def windows(val, T, n, seed=0, eot=1):
    rng = np.random.default_rng(seed)
    out, tries = [], 0
    while len(out) < n and tries < 200_000:
        tries += 1
        s = int(rng.integers(0, len(val) - T - 1))
        w = np.asarray(val[s:s + T + 1])
        if (w == eot).any():
            continue
        out.append(w.astype(np.int64))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--ckpts', nargs='+', required=True)
    ap.add_argument('--T', type=int, default=4096)
    ap.add_argument('--n', type=int, default=32)
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    val = np.load(os.path.join(a.data, 'tokens_val.npy'), mmap_mode='r')
    W = windows(val, a.T, a.n)
    print('창 {}개 × {}토큰 (문서 경계 없음)'.format(len(W), a.T))
    edges = [e for e in EDGES if e < a.T] + [a.T]
    res = {}
    for p in a.ckpts:
        ck = torch.load(p, map_location='cpu', weights_only=False)
        cfg = dict(ck['cfg']); trained_T = cfg['block_size']; cfg['block_size'] = a.T
        m = GPTv2(cfg, drop=0.0)
        m.load_state_dict({k: v for k, v in ck['model'].items() if 'freqs_cis' not in k}, strict=False)
        m.to(dev).eval()
        tot = torch.zeros(a.T)
        with torch.no_grad():
            for w in W:
                x = torch.from_numpy(w).to(dev)[None]
                with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=dev == 'cuda'):
                    lg, _ = m(x[:, :-1])
                tot += F.cross_entropy(lg.float()[0], x[0, 1:], reduction='none').cpu()
        tot /= len(W)
        row = [float(tot[s:e].mean()) for s, e in zip(edges, edges[1:])]
        name = os.path.basename(os.path.dirname(p)) + ' (학습 {})'.format(trained_T)
        res[name] = row
        del m; torch.cuda.empty_cache() if dev == 'cuda' else None
    print('\n{:<34}'.format('위치') + ''.join('{:>11}'.format('{}~{}'.format(s, e)) for s, e in zip(edges, edges[1:])))
    for k, row in res.items():
        print('{:<34}'.format(k[:34]) + ''.join('{:>11.4f}'.format(v) for v in row))
    json.dump(dict(T=a.T, edges=edges, res=res), open('positions_T{}.json'.format(a.T), 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
