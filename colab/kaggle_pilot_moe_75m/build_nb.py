"""Build private Kaggle T4 75M Fine-Grained MoE 5-arm A/B pilot notebook.

Generates `colab/kaggle_pilot_moe_75m/pilot-moe-75m.ipynb` with SHA256-packed
source modules (`model_v2`, `model_moe`, `upcycle_moe`, `to_gguf_qwen3`,
`to_gguf_qwen3moe`) and runs 5 matched arms on Kaggle T4 (fp16 AMP):
  1. dense      : Continue base_75M.pt (control)
  2. moe_a2     : 16E top-4 (h_exp=384, w_down_scale=2.0), GlobalTopK
  3. moe_a4     : 16E top-4 (h_exp=384, w_down_scale=4.0), GlobalTopK
  4. moe_a4_vg  : 16E top-4 (h_exp=384, w_down_scale=4.0), VG(0..200) -> GlobalTopK(200..600)
  5. moe_a4_mtp : 16E top-4 (h_exp=384, w_down_scale=4.0), GlobalTopK + MTP (+1 head, λ=0.1)

Also supports `--dry-run` to execute a 2-step CPU smoke test of the exact
runner script locally before pushing to Kaggle.
"""
import argparse
import ast
import base64
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zlib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_NB = os.path.join(OUT_DIR, 'pilot-moe-75m.ipynb')

PACK_FILES = [
    'src/model_v2.py',
    'src/model_moe.py',
    'src/upcycle_moe.py',
    'src/bpe.py',
    'src/gguf_tokenizer_check.py',
    'src/to_gguf_qwen3.py',
    'src/to_gguf_qwen3moe.py',
]


def pack_files():
    packed = {}
    for rel in PACK_FILES:
        raw = open(os.path.join(ROOT, rel), 'rb').read()
        packed[rel] = {
            'sha256': hashlib.sha256(raw).hexdigest(),
            'b64': base64.b64encode(zlib.compress(raw, level=9)).decode('ascii'),
        }
    return packed


def make_md_cell(text):
    return {
        'cell_type': 'markdown',
        'metadata': {},
        'source': [line + '\n' for line in text.rstrip('\n').split('\n')],
    }


def make_code_cell(code):
    lines = code.rstrip('\n').split('\n')
    return {
        'cell_type': 'code',
        'execution_count': None,
        'metadata': {},
        'outputs': [],
        'source': [l + '\n' for l in lines[:-1]] + ([lines[-1]] if lines else []),
    }


CELL0_MD = r"""# 75M Fine-Grained MoE Upcycling + MTP 5-Arm A/B Pilot (Kaggle T4)

Same seed, same token order (`block_size=512, batch_size=8, grad_accum=2`), same 24 fixed validation batches across all 5 arms (`base_75M.pt` → `16E top-4, h_exp=384` = `221M / A79M`):
1. **`dense`** — Dense `base_75M.pt` continued pretraining (control)
2. **`moe_a2`** — `w_down_scale=2.0`, unconstrained global `top-4`
3. **`moe_a4`** — `w_down_scale=4.0`, unconstrained global `top-4`
4. **`moe_a4_vg`** — `w_down_scale=4.0`, VirtualGroup (`0..200`) → Global `top-4` (`200..600`)
5. **`moe_a4_mtp`** — `w_down_scale=4.0`, Global `top-4` + **MTP (`+1 head`, `λ=0.1`)**
"""


RUNNER_CODE = r'''"""Self-contained 5-arm 75M MoE + MTP A/B runner (Kaggle T4 & local dry-run)."""
import argparse
import contextlib
import gc
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch


def open_tokens(data_dir, stem):
    npy_p = os.path.join(data_dir, f'{stem}.npy')
    if os.path.exists(npy_p):
        return np.load(npy_p, mmap_mode='r')
    return np.memmap(os.path.join(data_dir, f'{stem}.bin'), dtype=np.uint16, mode='r')


def fixed_val_batches(val_mm, block_size, batch_size, n_batches, seed=12345):
    rng = np.random.default_rng(seed)
    hi = len(val_mm) - block_size - 1
    assert hi > 0, f'val split too short ({len(val_mm)}) for block_size={block_size}'
    batches = []
    for _ in range(n_batches):
        starts = rng.integers(0, hi, size=batch_size)
        x = np.stack([val_mm[s:s + block_size] for s in starts]).astype(np.int64)
        y = np.stack([val_mm[s + 1:s + 1 + block_size] for s in starts]).astype(np.int64)
        batches.append((torch.from_numpy(x), torch.from_numpy(y)))
    return batches


def train_batch(train_mm, block_size, batch_size, rng):
    hi = len(train_mm) - block_size - 1
    starts = rng.integers(0, hi, size=batch_size)
    x = np.stack([train_mm[s:s + block_size] for s in starts]).astype(np.int64)
    y = np.stack([train_mm[s + 1:s + 1 + block_size] for s in starts]).astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


def make_autocast(device_type, dtype):
    if device_type == 'cuda':
        if hasattr(torch.amp, 'autocast'):
            return torch.amp.autocast('cuda', dtype=dtype)
        return torch.cuda.amp.autocast(dtype=dtype)
    return contextlib.nullcontext()


def make_scaler(device_type, enabled):
    if device_type == 'cuda' and enabled:
        if hasattr(torch.amp, 'GradScaler'):
            return torch.amp.GradScaler('cuda', enabled=True)
        return torch.cuda.amp.GradScaler(enabled=True)
    return None


@torch.no_grad()
def evaluate(model, val_batches, device, device_type, amp_dtype, use_vg=False, is_moe=False):
    model.eval()
    losses = []
    for x, y in val_batches:
        x_d, y_d = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with make_autocast(device_type, amp_dtype):
            if is_moe:
                _, loss = model(x_d, y_d, virtual_group_mode=use_vg)
            else:
                _, loss = model(x_d, y_d)
        losses.append(float(loss))
    model.train()
    return sum(losses) / len(losses)


def cos_lr(step, max_steps, warmup, max_lr, min_lr):
    if step < warmup:
        return max_lr * (step + 1) / max(warmup, 1)
    if step >= max_steps:
        return min_lr
    t = (step - warmup) / max(1, max_steps - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * t))


def run_arm(name, arm_cfg, base_sd, base_cfg, train_mm, val_batches, args, out_dir):
    from model_v2 import GPTv2
    from model_moe import GPTv2MoE
    from upcycle_moe import upcycle_state_dict
    from to_gguf_qwen3moe import remap_qwen3moe

    torch.manual_seed(args.seed)
    if args.device == 'cuda':
        torch.cuda.manual_seed_all(args.seed)

    is_moe = arm_cfg['kind'] == 'moe'
    if not is_moe:
        m_cfg = dict(base_cfg)
        m_cfg['block_size'] = max(int(base_cfg['block_size']), args.block_size)
        model = GPTv2(m_cfg, drop=0.0)
        model.load_state_dict(base_sd)
        breakdown = {'total_params': sum(p.numel() for p in model.parameters()),
                     'active_params': sum(p.numel() for p in model.parameters())}
    else:
        sd_moe, moe_cfg = upcycle_state_dict(
            base_sd, base_cfg,
            n_experts=args.n_experts, top_k=args.top_k, h_exp=args.h_exp,
            w_down_scale=arm_cfg['alpha'],
            pad_noise=1e-3, core_noise=1e-4, router_std=0.01, seed=args.seed,
        )
        moe_cfg['block_size'] = max(int(base_cfg['block_size']), args.block_size)
        moe_cfg['aux_loss_coef'] = args.aux_coef
        moe_cfg['router_z_loss_coef'] = args.router_z_coef
        if arm_cfg.get('use_mtp'):
            moe_cfg['use_mtp'] = True
            moe_cfg['mtp_weight'] = args.mtp_weight
        model = GPTv2MoE(moe_cfg, drop=0.0)
        res = model.load_state_dict(sd_moe, strict=False)
        assert res.unexpected_keys == [] and all(k.startswith('mtp.') for k in res.missing_keys), res
        breakdown = model.param_breakdown()

    model.to(args.device)
    amp_dtype = torch.float16 if args.amp_dtype == 'fp16' else torch.bfloat16
    scaler = make_scaler(args.device, args.device == 'cuda' and amp_dtype == torch.float16)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    rng = np.random.default_rng(args.seed + 777)

    vg_until = int(arm_cfg.get('vg_until', 0))
    init_vg = is_moe and vg_until > 0
    v0 = evaluate(model, val_batches, args.device, args.device, amp_dtype,
                  use_vg=init_vg, is_moe=is_moe)
    cos0 = model.mean_intra_group_cosine() if is_moe else None
    history = [{'step': 0, 'val_loss': round(v0, 5), 'elapsed_s': 0.0,
                'vg': init_vg, 'intra_cos': round(cos0, 5) if cos0 is not None else None}]
    print(f'\n=== [{name}] params={breakdown["total_params"]/1e6:.2f}M '
          f'active={breakdown["active_params"]/1e6:.2f}M | step 0 val={v0:.4f}'
          + (f' cos={cos0:.4f}' if cos0 is not None else '') + ' ===', flush=True)

    t0 = time.time()
    cooldown = min(args.bias_cooldown, args.max_steps // 3)
    cd_start = args.max_steps - cooldown
    tok_per_step = args.batch_size * args.grad_accum * args.block_size
    last_stats = {}

    for step in range(args.max_steps):
        use_vg = is_moe and step < vg_until
        lr_now = cos_lr(step, args.max_steps, args.warmup, args.lr, args.min_lr)
        for pg in opt.param_groups:
            pg['lr'] = lr_now

        opt.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            xb, yb = train_batch(train_mm, args.block_size, args.batch_size, rng)
            xb, yb = xb.to(args.device, non_blocking=True), yb.to(args.device, non_blocking=True)
            with make_autocast(args.device, amp_dtype):
                if is_moe:
                    _, loss = model(xb, yb, virtual_group_mode=use_vg)
                else:
                    _, loss = model(xb, yb)
                loss = loss / args.grad_accum
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

        if scaler is not None:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if scaler is not None:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()

        if is_moe and not use_vg:
            if step < cd_start:
                model.update_expert_biases(args.bias_gamma)
            else:
                rem = args.max_steps - step
                model.decay_expert_biases((rem - 1) / rem)
        if is_moe:
            last_stats = dict(model.last_moe_stats)

        cur_step = step + 1
        do_eval = (cur_step % args.eval_every == 0) or (cur_step == args.max_steps) or (is_moe and cur_step == vg_until)
        if do_eval:
            next_vg = is_moe and cur_step < vg_until
            vl = evaluate(model, val_batches, args.device, args.device, amp_dtype,
                          use_vg=next_vg, is_moe=is_moe)
            dt = time.time() - t0
            cos_now = model.mean_intra_group_cosine() if is_moe else None
            maxb = max((float(b.ffn.expert_bias.abs().max()) for b in model.blocks), default=0.0) if is_moe else 0.0
            rec = {
                'step': cur_step,
                'val_loss': round(vl, 5),
                'elapsed_s': round(dt, 1),
                'tok_per_s': round((cur_step * tok_per_step) / max(dt, 1e-6), 1),
                'vg': next_vg,
                'intra_cos': round(cos_now, 5) if cos_now is not None else None,
                'max_bias': round(maxb, 5),
                'load_m_over_m': round(last_stats.get('load_max_over_mean', 0.0), 4),
                'entropy_ratio': round(last_stats.get('load_entropy_ratio', 0.0), 4),
                'mtp_loss': round(last_stats['mtp_loss'], 5) if 'mtp_loss' in last_stats else None,
            }
            history.append(rec)
            extra = ''
            if is_moe:
                extra = (f' | m/m={rec["load_m_over_m"]:.2f} ent={rec["entropy_ratio"]:.3f}'
                         f' maxb={maxb:.4f} cos={cos_now:.4f}')
                if rec['mtp_loss'] is not None:
                    extra += f' mtp={rec["mtp_loss"]:.4f}'
            print(f'  step {cur_step:4d}/{args.max_steps} | val={vl:.4f} | {rec["tok_per_s"]:.0f} tok/s ({dt:.1f}s){extra}',
                  flush=True)

    gguf_remap_ok = None
    if is_moe and out_dir:
        ckpt_path = os.path.join(out_dir, f'{name}_final.pt')
        torch.save({'cfg': model.cfg, 'model': {k: v.cpu() for k, v in model.state_dict().items()}}, ckpt_path)
        g_sd = remap_qwen3moe({k: v.cpu() for k, v in model.state_dict().items()}, model.cfg)
        gguf_remap_ok = (not any('mtp' in k for k in g_sd)) and (max((float(b.ffn.expert_bias.abs().max()) for b in model.blocks), default=0.0) < 1e-4)
        print(f'  saved {ckpt_path} | gguf_remap_clean={gguf_remap_ok}', flush=True)

    best_val = min(r['val_loss'] for r in history)
    result = {
        'arm': name,
        'cfg': arm_cfg,
        'params': breakdown,
        'best_val_loss': best_val,
        'final_val_loss': history[-1]['val_loss'],
        'delta_from_dense_step0': round(history[-1]['val_loss'] - history[0]['val_loss'], 5),
        'gguf_remap_clean': gguf_remap_ok,
        'history': history,
    }
    del model, opt, scaler
    gc.collect()
    if args.device == 'cuda':
        torch.cuda.empty_cache()
    return result


def build_arms(arms_csv):
    all_arms = {
        'dense': {'kind': 'dense'},
        'moe_a2': {'kind': 'moe', 'alpha': 2.0, 'vg_until': 0, 'use_mtp': False},
        'moe_a4': {'kind': 'moe', 'alpha': 4.0, 'vg_until': 0, 'use_mtp': False},
        'moe_a4_vg': {'kind': 'moe', 'alpha': 4.0, 'vg_until': 200, 'use_mtp': False},
        'moe_a4_mtp': {'kind': 'moe', 'alpha': 4.0, 'vg_until': 0, 'use_mtp': True},
    }
    selected = [a.strip() for a in arms_csv.split(',') if a.strip()]
    return [(k, all_arms[k]) for k in selected]


def plot_summary(results, out_png):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as e:
        print('matplotlib skip:', e)
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=140)
    for r in results['arms']:
        steps = [h['step'] for h in r['history']]
        vals = [h['val_loss'] for h in r['history']]
        axes[0].plot(steps, vals, marker='o', linewidth=2, label=f"{r['arm']} ({r['final_val_loss']:.4f})")
        if r['arm'] != 'dense':
            ents = [h.get('entropy_ratio') for h in r['history'][1:]]
            s2 = [h['step'] for h in r['history'][1:]]
            if ents and all(e is not None for e in ents):
                axes[1].plot(s2, ents, marker='s', linewidth=2, label=r['arm'])
    axes[0].set_title('75M Fine-Grained MoE Pilot Validation Loss')
    axes[0].set_xlabel('Optimizer Step')
    axes[0].set_ylabel('Validation CE Loss')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[1].set_title('Router Load Entropy Ratio (1.0 = Uniform)')
    axes[1].set_xlabel('Optimizer Step')
    axes[1].set_ylabel('Entropy / log(E)')
    axes[1].set_ylim(0.5, 1.02)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base-ckpt', default='')
    p.add_argument('--data-dir', default='')
    p.add_argument('--src-dir', default='src')
    p.add_argument('--out-dir', default='runs/52_pilot_moe_75m_kaggle')
    p.add_argument('--arms', default='dense,moe_a2,moe_a4,moe_a4_vg,moe_a4_mtp')
    p.add_argument('--max-steps', type=int, default=600)
    p.add_argument('--eval-every', type=int, default=100)
    p.add_argument('--val-batches', type=int, default=24)
    p.add_argument('--block-size', type=int, default=512)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--grad-accum', type=int, default=2)
    p.add_argument('--warmup', type=int, default=50)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--min-lr', type=float, default=3e-5)
    p.add_argument('--n-experts', type=int, default=16)
    p.add_argument('--top-k', type=int, default=4)
    p.add_argument('--h-exp', type=int, default=384)
    p.add_argument('--aux-coef', type=float, default=0.02)
    p.add_argument('--router-z-coef', type=float, default=1e-3)
    p.add_argument('--bias-gamma', type=float, default=1e-3)
    p.add_argument('--bias-cooldown', type=int, default=100)
    p.add_argument('--mtp-weight', type=float, default=0.1)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--amp-dtype', default='fp16')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--dry-run-synthetic', action='store_true')
    args = p.parse_args()

    sys.path.insert(0, os.path.abspath(args.src_dir))
    os.makedirs(args.out_dir, exist_ok=True)

    if args.dry_run_synthetic:
        from model_v2 import GPTv2
        base_cfg = {'n_layer': 2, 'n_embd': 64, 'n_head': 4, 'n_kv_head': 2,
                    'block_size': 32, 'vocab_size': 128, 'arch': 'v2', 'qk_norm': True,
                    'z_loss': 1e-4, 'tie_emb': True}
        m = GPTv2(base_cfg, drop=0.0)
        base_sd = {k: v.cpu() for k, v in m.state_dict().items()}
        rng = np.random.default_rng(0)
        train_mm = rng.integers(0, 128, size=1024, dtype=np.uint16)
        val_mm = rng.integers(0, 128, size=512, dtype=np.uint16)
        args.n_experts, args.top_k, args.h_exp = 8, 4, 64
        args.block_size, args.batch_size, args.grad_accum = 16, 2, 1
        args.max_steps, args.eval_every, args.val_batches = 4, 2, 2
        args.warmup, args.bias_cooldown, args.device = 1, 2, 'cpu'
        val_batches = fixed_val_batches(val_mm, args.block_size, args.batch_size, args.val_batches)
        results = {'env': {'dry_run': True}, 'arms': []}
        for name, acfg in build_arms(args.arms):
            if 'vg_until' in acfg and acfg['vg_until'] > 0:
                acfg = dict(acfg, vg_until=2)
            results['arms'].append(run_arm(name, acfg, base_sd, base_cfg, train_mm, val_batches, args, args.out_dir))
        out_json = os.path.join(args.out_dir, 'pilot_moe_75m_ab.json')
        json.dump(results, open(out_json, 'w'), indent=2)
        print('DRY RUN OK:', out_json)
        return

    base_ckpt = args.base_ckpt or sorted(glob.glob('/kaggle/input/**/base_75M.pt', recursive=True))[0]
    data_dir = args.data_dir or os.path.dirname(sorted(glob.glob('/kaggle/input/**/tokens_train.npy', recursive=True))[0])
    ckpt = torch.load(base_ckpt, map_location='cpu', weights_only=False)
    base_cfg, base_sd = dict(ckpt['cfg']), ckpt['model']
    train_mm = open_tokens(data_dir, 'tokens_train')
    val_mm = open_tokens(data_dir, 'tokens_val')
    assert int(val_mm[:10000].max()) < int(base_cfg['vocab_size']), 'vocab mismatch'
    print('base_ckpt:', base_ckpt, '| cfg:', base_cfg)
    print('data_dir :', data_dir, '| train tokens:', len(train_mm), '| val tokens:', len(val_mm))

    val_batches = fixed_val_batches(val_mm, args.block_size, args.batch_size, args.val_batches)
    results = {
        'env': {
            'device': torch.cuda.get_device_name(0) if args.device == 'cuda' else args.device,
            'torch': torch.__version__,
            'base_ckpt': base_ckpt,
            'tokens_per_arm': args.max_steps * args.batch_size * args.grad_accum * args.block_size,
        },
        'arms': [],
    }
    out_json = os.path.join(args.out_dir, 'pilot_moe_75m_ab.json')
    out_png = os.path.join(args.out_dir, 'pilot_moe_75m_ab.png')
    for name, acfg in build_arms(args.arms):
        res = run_arm(name, acfg, base_sd, base_cfg, train_mm, val_batches, args, args.out_dir)
        results['arms'].append(res)
        with open(out_json + '.tmp', 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        os.replace(out_json + '.tmp', out_json)
    plot_summary(results, out_png)
    print('\n=== SUMMARY ===')
    for r in results['arms']:
        print(f"  {r['arm']:12s} | final={r['final_val_loss']:.4f} | best={r['best_val_loss']:.4f} | gguf_ok={r['gguf_remap_clean']}")


if __name__ == '__main__':
    main()
'''


def build_notebook():
    packed = pack_files()
    unpack_code = (
        "import base64, glob, hashlib, os, subprocess, zlib\n"
        "import torch\n\n"
        "print('CUDA:', torch.cuda.is_available(), 'count:', torch.cuda.device_count())\n"
        "for i in range(torch.cuda.device_count()):\n"
        "    print(f'  GPU {i}:', torch.cuda.get_device_name(i))\n"
        "subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'], check=False)\n\n"
        "W = '/kaggle/working/my-llm'\n"
        "os.makedirs(W, exist_ok=True)\n"
        "os.chdir(W)\n"
        f"PACKED = {json.dumps(packed)}\n"
        "for rel, meta in PACKED.items():\n"
        "    raw = zlib.decompress(base64.b64decode(meta['b64']))\n"
        "    assert hashlib.sha256(raw).hexdigest() == meta['sha256'], rel\n"
        "    os.makedirs(os.path.dirname(rel), exist_ok=True)\n"
        "    with open(rel, 'wb') as f:\n"
        "        f.write(raw)\n"
        "print('Unpacked modules:', sorted(PACKED.keys()))\n"
    )
    write_runner = (
        f"RUNNER = {json.dumps(RUNNER_CODE)}\n"
        "with open('run_pilot_kaggle.py', 'w', encoding='utf-8') as f:\n"
        "    f.write(RUNNER)\n"
        "!bash -o pipefail -c \"python -u run_pilot_kaggle.py "
        "--out-dir /kaggle/working/runs_52_pilot_moe_75m "
        "--max-steps 600 --eval-every 100 --val-batches 24 "
        "--block-size 512 --batch-size 8 --grad-accum 2 "
        "--arms dense,moe_a2,moe_a4,moe_a4_vg,moe_a4_mtp "
        "2>&1 | tee /kaggle/working/pilot_moe_75m.log\"\n"
    )
    inspect_code = (
        "import json\n"
        "with open('/kaggle/working/runs_52_pilot_moe_75m/pilot_moe_75m_ab.json') as f:\n"
        "    res = json.load(f)\n"
        "print(json.dumps({a['arm']: {'final': a['final_val_loss'], 'best': a['best_val_loss'], 'gguf_ok': a['gguf_remap_clean']} for a in res['arms']}, indent=2))\n"
    )
    nb = {
        'cells': [
            make_md_cell(CELL0_MD),
            make_code_cell(unpack_code),
            make_code_cell(write_runner),
            make_code_cell(inspect_code),
        ],
        'metadata': {
            'kernelspec': {
                'display_name': 'Python 3',
                'language': 'python',
                'name': 'python3',
            },
            'language_info': {'name': 'python', 'version': '3.10.12'},
        },
        'nbformat': 4,
        'nbformat_minor': 4,
    }
    return nb


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()

    ast.parse(RUNNER_CODE)
    nb = build_notebook()
    with open(OUT_NB, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f'Wrote {OUT_NB} ({os.path.getsize(OUT_NB)} bytes)')

    if args.dry_run:
        packed = pack_files()
        with tempfile.TemporaryDirectory() as tmp:
            for rel, meta in packed.items():
                raw = zlib.decompress(base64.b64decode(meta['b64']))
                assert hashlib.sha256(raw).hexdigest() == meta['sha256'], rel
                dst = os.path.join(tmp, rel)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with open(dst, 'wb') as f:
                    f.write(raw)
            runner_p = os.path.join(tmp, 'run_pilot_kaggle.py')
            out_d = os.path.join(tmp, 'out')
            with open(runner_p, 'w', encoding='utf-8') as f:
                f.write(RUNNER_CODE)
            subprocess.run([
                sys.executable, '-u', runner_p,
                '--src-dir', os.path.join(tmp, 'src'),
                '--out-dir', out_d,
                '--dry-run-synthetic',
            ], cwd=tmp, check=True)


if __name__ == '__main__':
    main()
