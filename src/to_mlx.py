"""PyTorch 체크포인트(.pt) -> 순수 MLX 번들(`.mlx/` 디렉토리: `weights.safetensors` + `meta.json`) 변환기.

    .venv/bin/python -u src/to_mlx.py \
        --ckpt /tmp/bench_2b_moe_bf16.pt \
        --out /tmp/bench_2b_moe_q4.mlx \
        --bits 4 --group-size 64 --dtype fp16 --keep-mtp --verify
"""
import argparse
import os
import sys
import time

import mlx.core as mx
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'harness', 'src'))

from gen_mlx import build_mlx_from_pt, load_mlx_bundle, save_mlx_bundle  # noqa: E402
from model_moe import GPTv2MoE  # noqa: E402
from model_v2 import GPTv2  # noqa: E402


def verify_against_pt(ckpt_path, bundle_dir, seq_len=16):
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg = dict(ck['cfg'])
    arch = cfg.get('arch', 'v2')
    torch.manual_seed(123)
    idx_np = np.random.RandomState(123).randint(0, cfg['vocab_size'], size=(1, seq_len)).astype(np.int32)
    idx_pt = torch.from_numpy(idx_np).long()

    with torch.no_grad():
        if arch == 'v2_moe':
            sd = {k: (v.float() if v.is_floating_point() else v) for k, v in ck['model'].items() if not k.startswith('mtp.')}
            m_cfg = dict(cfg, use_mtp=False, mtp_weight=0.0, use_static_capacity=False)
            with torch.device('meta'):
                pt_m = GPTv2MoE(m_cfg, drop=0.0, init_weights=False)
            pt_m.load_state_dict(sd, assign=True, strict=True)
            from model_v2 import rope_tables
            pt_m.freqs_cis = rope_tables(cfg['n_embd'] // cfg['n_head'], cfg['block_size'], float(cfg.get('rope_theta', 10000.0)))
            pt_m.eval()
            pt_lg, _ = pt_m(idx_pt)
            del pt_m, sd
        else:
            pt_m = GPTv2(cfg, drop=0.0)
            pt_m.load_state_dict(ck['model'])
            pt_m.eval()
            pt_lg, _ = pt_m(idx_pt)
            del pt_m
    pt_np = pt_lg[0].float().numpy()
    del ck

    mlx_m, _ = load_mlx_bundle(bundle_dir, compile_decode=False)
    mlx_lg, _ = mlx_m.forward(mx.array(idx_np))
    mx.eval(mlx_lg)
    mlx_np = np.array(mlx_lg[0].astype(mx.float32))

    diff = np.abs(pt_np - mlx_np)
    max_diff = float(diff.max())
    dot = (pt_np * mlx_np).sum(axis=-1)
    n1 = np.linalg.norm(pt_np, axis=-1).clip(1e-9)
    n2 = np.linalg.norm(mlx_np, axis=-1).clip(1e-9)
    cos = float((dot / (n1 * n2)).mean())
    top1 = float((pt_np.argmax(axis=-1) == mlx_np.argmax(axis=-1)).mean())
    return {'max_diff': max_diff, 'cos': cos, 'top1': top1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--dtype', choices=('fp16', 'bf16', 'fp32'), default='fp16')
    ap.add_argument('--bits', type=int, default=None, help='기본 양자화 비트 (None=비양자화, 3/4/6/8)')
    ap.add_argument('--attn-bits', type=int, default=None)
    ap.add_argument('--moe-bits', type=int, default=None)
    ap.add_argument('--head-bits', type=int, default=None)
    ap.add_argument('--group-size', type=int, default=64)
    ap.add_argument('--quant-mode', choices=('affine', 'mxfp4', 'nvfp4', 'mxfp8'), default='affine')
    ap.add_argument('--keep-mtp', action='store_true')
    ap.add_argument('--verify', action='store_true')
    ap.add_argument('--verify-len', type=int, default=16)
    a = ap.parse_args()

    t0 = time.time()
    model, meta = build_mlx_from_pt(
        a.ckpt,
        dtype=a.dtype,
        bits=a.bits,
        group_size=a.group_size,
        attn_bits=a.attn_bits,
        moe_bits=a.moe_bits,
        head_bits=a.head_bits,
        quant_mode=a.quant_mode,
        keep_mtp=a.keep_mtp,
        compile_decode=False,
    )
    meta_out = save_mlx_bundle(a.out, model, meta)
    mb = meta_out['quant_bytes'] / (1024 * 1024)
    print(f'SAVED {a.out} | dtype={a.dtype} bits={a.bits} (attn={a.attn_bits} moe={a.moe_bits} head={a.head_bits}) '
          f'gs={a.group_size} mode={a.quant_mode} mtp={meta_out["has_mtp"]} | {mb:.1f} MiB | {time.time()-t0:.2f}s')

    if a.verify:
        res = verify_against_pt(a.ckpt, a.out, seq_len=a.verify_len)
        print(f"VERIFY vs PyTorch: max_diff={res['max_diff']:.4e} cos={res['cos']:.6f} top1={res['top1']*100:.1f}%")


if __name__ == '__main__':
    main()
