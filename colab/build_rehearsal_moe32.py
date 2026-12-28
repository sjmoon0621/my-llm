"""Build two Kaggle T4×2 rehearsal notebooks for 75M -> 32E Top-4 + MTP (`corpus_v5`).

Generates:
  - `colab/kaggle_rehearsal_moe32_s1/` (`dense` on GPU 0 || `moe32_dropless_lr3e4` on GPU 1)
  - `colab/kaggle_rehearsal_moe32_s2/` (`moe32_cf125_lr3e4` on GPU 0 || `moe32_dropless_lr15e4` on GPU 1)

Each arm runs 160M unique deterministic tokens (4,883 steps × 32,768 tok/step, WSD 1-sqrt
with bias→0 cooldown), safe 11.0h cutoff (`max_minutes=660`), fp16 weights (`router`/`bias` fp32),
and `remap_qwen3moe` self-verification.

Supports `--dry-run` to AST-check all generated notebook cells and run both parallel
2-GPU (simulated via 2 CPU workers) sessions end-to-end inside an isolated temp dir.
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

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
COLAB_DIR = os.path.dirname(os.path.abspath(__file__))

PACK_FILES = [
    'src/model_v2.py',
    'src/model_moe.py',
    'src/upcycle_moe.py',
    'src/bpe.py',
    'src/gguf_tokenizer_check.py',
    'src/to_gguf_qwen3.py',
    'src/to_gguf_qwen3moe.py',
]

SESSIONS = [
    {
        'tag': 's1',
        'dir': os.path.join(COLAB_DIR, 'kaggle_rehearsal_moe32_s1'),
        'id': 'sjmoon0621/rehearsal-moe32-75m-s1',
        'title': 'rehearsal-moe32-75m-s1',
        'nb_file': 'rehearsal-moe32-75m-s1.ipynb',
        'desc': 'GPU 0: `dense` (`lr=3e-4`) || GPU 1: `moe32_dropless_lr3e4` (`32E Top-4 + MTP, dropless, lr=3e-4`)',
        'arms': [
            {
                'gpu': '0',
                'name': 'dense',
                'kind': 'dense',
                'lr': 3e-4,
                'min_lr': 3e-5,
                'grad_ckpt': False,
            },
            {
                'gpu': '1',
                'name': 'moe32_dropless_lr3e4',
                'kind': 'moe',
                'n_experts': 32,
                'top_k': 4,
                'h_exp': 384,
                'w_down_scale': 4.0,
                'use_mtp': True,
                'mtp_weight': 0.1,
                'aux_coef': 0.02,
                'router_z_coef': 1e-3,
                'bias_gamma': 1e-3,
                'use_static_capacity': False,
                'capacity_factor': 1.25,
                'lr': 3e-4,
                'min_lr': 3e-5,
                'grad_ckpt': True,
            },
        ],
    },
    {
        'tag': 's2',
        'dir': os.path.join(COLAB_DIR, 'kaggle_rehearsal_moe32_s2'),
        'id': 'sjmoon0621/rehearsal-moe32-75m-s2',
        'title': 'rehearsal-moe32-75m-s2',
        'nb_file': 'rehearsal-moe32-75m-s2.ipynb',
        'desc': 'GPU 0: `moe32_cf125_lr3e4` (`32E Top-4 + MTP, static CF=1.25, lr=3e-4`) || GPU 1: `moe32_dropless_lr15e4` (`32E Top-4 + MTP, dropless, lr=1.5e-4`)',
        'arms': [
            {
                'gpu': '0',
                'name': 'moe32_cf125_lr3e4',
                'kind': 'moe',
                'n_experts': 32,
                'top_k': 4,
                'h_exp': 384,
                'w_down_scale': 4.0,
                'use_mtp': True,
                'mtp_weight': 0.1,
                'aux_coef': 0.02,
                'router_z_coef': 1e-3,
                'bias_gamma': 1e-3,
                'use_static_capacity': True,
                'capacity_factor': 1.25,
                'lr': 3e-4,
                'min_lr': 3e-5,
                'grad_ckpt': True,
            },
            {
                'gpu': '1',
                'name': 'moe32_dropless_lr15e4',
                'kind': 'moe',
                'n_experts': 32,
                'top_k': 4,
                'h_exp': 384,
                'w_down_scale': 4.0,
                'use_mtp': True,
                'mtp_weight': 0.1,
                'aux_coef': 0.02,
                'router_z_coef': 1e-3,
                'bias_gamma': 1e-3,
                'use_static_capacity': False,
                'capacity_factor': 1.25,
                'lr': 1.5e-4,
                'min_lr': 1.5e-5,
                'grad_ckpt': True,
            },
        ],
    },
]


RUNNER_CODE = r'''"""Single-GPU arm runner for 75M -> 32E Top-4 + MTP rehearsal on corpus_v5."""
import argparse
import contextlib
import gc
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


class ChunkedDeterministicStream:
    """Zero-repeat deterministic 1M-token chunk stream identical across all arms."""

    def __init__(self, arr, block_size, chunk_size=1_048_576, seed=20261218):
        self.arr = arr
        self.block_size = int(block_size)
        max_chunk = max(self.block_size, (len(arr) - 1) // 4)
        eff = min(int(chunk_size), max_chunk)
        eff = max(self.block_size, (eff // self.block_size) * self.block_size)
        self.chunk_size = eff
        self.n_chunks = max(1, (len(arr) - 1) // self.chunk_size)
        self.seed = int(seed)
        self.epoch = 0
        self.pos = 0
        self.ptr = 0
        self.perm = np.random.default_rng(self.seed).permutation(self.n_chunks)

    def next_batch(self, bs):
        xs = np.empty((bs, self.block_size), dtype=np.int64)
        ys = np.empty((bs, self.block_size), dtype=np.int64)
        for i in range(bs):
            if self.ptr + self.block_size > self.chunk_size:
                self.pos += 1
                self.ptr = 0
                if self.pos >= self.n_chunks:
                    self.epoch += 1
                    self.pos = 0
                    self.perm = np.random.default_rng(self.seed + self.epoch * 1009).permutation(self.n_chunks)
            c_idx = int(self.perm[self.pos])
            off = c_idx * self.chunk_size + self.ptr
            seg = np.asarray(self.arr[off:off + self.block_size + 1], dtype=np.int64)
            xs[i] = seg[:-1]
            ys[i] = seg[1:]
            self.ptr += self.block_size
        return torch.from_numpy(xs), torch.from_numpy(ys)


def fixed_val_batches(val_mm, block_size, batch_size, n_batches, seed=777001):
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


def wsd_lr_mult(step, total_steps, warmup, decay_start):
    if step < warmup:
        return (step + 1) / max(1, warmup)
    if step < decay_start:
        return 1.0
    d_len = max(1, total_steps - decay_start)
    t = min(1.0, max(0.0, (step - decay_start) / float(d_len)))
    return max(0.0, 1.0 - math.sqrt(t))


def export_fp16(model):
    out = {}
    for k, v in model.state_dict().items():
        t = v.detach().cpu()
        if t.is_floating_point() and not (k.endswith('router.weight') or k.endswith('expert_bias')):
            out[k] = t.half()
        else:
            out[k] = t
    return out


@torch.no_grad()
def evaluate(model, val_batches, device, is_cuda):
    model.eval()
    tot, n = 0.0, 0
    for xb_c, yb_c in val_batches:
        xb = xb_c.to(device, non_blocking=is_cuda)
        yb = yb_c.to(device, non_blocking=is_cuda)
        ctx = torch.amp.autocast('cuda', dtype=torch.float16) if is_cuda else contextlib.nullcontext()
        with ctx:
            _, loss = model(xb, yb)
        tot += float(loss) * xb.shape[0]
        n += xb.shape[0]
    model.train()
    return tot / max(1, n)


def atomic_json_write(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arm-json', required=True)
    p.add_argument('--base-ckpt', required=True)
    p.add_argument('--data-dir', required=True)
    p.add_argument('--src-dir', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--block-size', type=int, default=1024)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--grad-accum', type=int, default=8)
    p.add_argument('--target-tokens', type=int, default=160_000_000)
    p.add_argument('--warmup', type=int, default=200)
    p.add_argument('--decay-frac', type=float, default=0.15)
    p.add_argument('--eval-every', type=int, default=250)
    p.add_argument('--log-every', type=int, default=50)
    p.add_argument('--val-batches', type=int, default=32)
    p.add_argument('--chunk-size', type=int, default=1_048_576)
    p.add_argument('--max-minutes', type=float, default=660.0)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    sys.path.insert(0, os.path.abspath(args.src_dir))
    from model_v2 import GPTv2
    from model_moe import GPTv2MoE
    from upcycle_moe import upcycle_state_dict
    from to_gguf_qwen3moe import remap_qwen3moe

    arm = json.loads(args.arm_json)
    name = arm['name']
    is_moe = (arm['kind'] == 'moe')
    is_cuda = (args.device == 'cuda')
    device = torch.device('cuda:0' if is_cuda else 'cpu')

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.out_dir, 'ckpts', name)
    os.makedirs(ckpt_dir, exist_ok=True)
    json_path = os.path.join(args.out_dir, f'arm_{name}.json')

    torch.manual_seed(args.seed)
    if is_cuda:
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats()

    base_ck = torch.load(args.base_ckpt, map_location='cpu', weights_only=False)
    base_cfg, base_sd = dict(base_ck['cfg']), base_ck['model']
    base_meta = {k: base_ck.get(k) for k in ('tokenizer', 'special', 'chars_per_token')}
    del base_ck
    gc.collect()

    if not is_moe:
        cfg = dict(base_cfg)
        cfg['block_size'] = max(int(cfg['block_size']), args.block_size)
        model = GPTv2(cfg, drop=0.0)
        model.load_state_dict(base_sd)
        pb = {'total_params': sum(p.numel() for p in model.parameters()),
              'infer_total_params': sum(p.numel() for p in model.parameters()),
              'active_params': sum(p.numel() for p in model.parameters())}
    else:
        sd_moe, cfg = upcycle_state_dict(
            base_sd, base_cfg,
            n_experts=arm['n_experts'], top_k=arm['top_k'], h_exp=arm['h_exp'],
            w_down_scale=arm['w_down_scale'], pad_noise=1e-3, core_noise=0.0,
            router_std=0.01, seed=args.seed,
            use_mtp=arm.get('use_mtp', True),
            mtp_weight=arm.get('mtp_weight', 0.1),
            aux_loss_coef=arm.get('aux_coef', 0.02),
            router_z_loss_coef=arm.get('router_z_coef', 1e-3),
        )
        cfg['block_size'] = max(int(cfg['block_size']), args.block_size)
        cfg['use_static_capacity'] = bool(arm.get('use_static_capacity', False))
        cfg['capacity_factor'] = float(arm.get('capacity_factor', 1.25))
        model = GPTv2MoE(cfg, drop=0.0, init_weights=True)
        res = model.load_state_dict(sd_moe, strict=False)
        assert not res.unexpected_keys and all(k.startswith('mtp.') for k in res.missing_keys), res
        pb = model.param_breakdown()
        del sd_moe

    del base_sd
    gc.collect()
    if arm.get('grad_ckpt', False):
        if is_moe:
            model.grad_ckpt = True
    model.to(device)

    decay_p, nodecay_p = [], []
    for n, par in model.named_parameters():
        if not par.requires_grad:
            continue
        if par.dim() >= 2 and 'tok_emb' not in n and 'head' not in n:
            decay_p.append(par)
        else:
            nodecay_p.append(par)
    opt = torch.optim.AdamW(
        [{'params': decay_p, 'weight_decay': 0.1}, {'params': nodecay_p, 'weight_decay': 0.0}],
        lr=arm['lr'], betas=(0.9, 0.95),
    )
    scaler = torch.amp.GradScaler('cuda', enabled=is_cuda) if is_cuda else None

    train_mm = open_tokens(args.data_dir, 'tokens_train')
    val_mm = open_tokens(args.data_dir, 'tokens_val')
    stream = ChunkedDeterministicStream(train_mm, args.block_size, chunk_size=args.chunk_size, seed=20261218)
    val_batches = fixed_val_batches(val_mm, args.block_size, args.batch_size, args.val_batches, seed=777001)

    tok_per_step = args.batch_size * args.grad_accum * args.block_size
    total_steps = max(1, math.ceil(args.target_tokens / tok_per_step))
    decay_steps = max(1, int(round(total_steps * args.decay_frac))) if args.decay_frac > 0 else 0
    decay_start = max(min(args.warmup, total_steps), total_steps - decay_steps) if decay_steps > 0 else total_steps

    gpu_label = torch.cuda.get_device_name(0) if is_cuda else 'CPU'
    print(f'=== [{name}] {gpu_label} | total={pb["total_params"]/1e6:.2f}M active={pb["active_params"]/1e6:.2f}M '
          f'| {args.batch_size}×{args.grad_accum}×T{args.block_size}={tok_per_step:,} tok/st '
          f'| steps={total_steps} ({total_steps*tok_per_step/1e6:.1f}M tok) '
          f'| lr={arm["lr"]}->{arm["min_lr"]} | decay@{decay_start} ===', flush=True)

    v0 = evaluate(model, val_batches, device, is_cuda)
    cos0 = model.mean_intra_group_cosine() if is_moe else None
    history = [{
        'step': 0, 'tokens': 0, 'val_loss': round(v0, 5), 'elapsed_min': 0.0,
        'tok_per_s': 0.0, 'intra_cos': round(cos0, 5) if cos0 is not None else None,
        'drop_frac': 0.0 if is_moe else None,
        'm_over_m': None, 'entropy_ratio': None, 'dead': 0 if is_moe else None, 'max_bias': 0.0 if is_moe else None,
    }]
    best_val = v0
    print(f'EVAL [{name}] step     0 (  0.0M) | val={v0:.4f}' + (f' | cos={cos0:.4f}' if cos0 is not None else ''), flush=True)

    def save_arm_ckpt(fname, step_now, tok_now, val_now):
        path = os.path.join(ckpt_dir, fname)
        tmp = path + '.tmp'
        sd_cpu = export_fp16(model)
        torch.save({
            **base_meta,
            'cfg': dict(getattr(model, 'cfg', cfg)),
            'model': sd_cpu,
            'iter': step_now,
            'cum_tokens': tok_now,
            'val': val_now,
        }, tmp)
        os.replace(tmp, path)
        return sd_cpu

    def write_status(gguf_clean=None, timed_out=False):
        atomic_json_write(json_path, {
            'arm': name,
            'cfg': arm,
            'params': pb,
            'tok_per_step': tok_per_step,
            'total_steps': total_steps,
            'decay_start': decay_start,
            'best_val_loss': best_val,
            'final_val_loss': history[-1]['val_loss'],
            'delta_vs_step0': round(history[-1]['val_loss'] - history[0]['val_loss'], 5),
            'gguf_remap_clean': gguf_clean,
            'timed_out': timed_out,
            'history': history,
        })

    write_status()
    t0 = t_win = time.time()
    win_ce, win_n = 0.0, 0
    last_val = v0
    timed_out = False
    cur_step = 0

    for step in range(total_steps):
        mult = wsd_lr_mult(step, total_steps, args.warmup, decay_start)
        lr_now = arm['min_lr'] + (arm['lr'] - arm['min_lr']) * mult
        for pg in opt.param_groups:
            pg['lr'] = lr_now

        opt.zero_grad(set_to_none=True)
        step_ce = 0.0
        for _ in range(args.grad_accum):
            xb, yb = stream.next_batch(args.batch_size)
            xb = xb.to(device, non_blocking=is_cuda)
            yb = yb.to(device, non_blocking=is_cuda)
            ctx = torch.amp.autocast('cuda', dtype=torch.float16) if is_cuda else contextlib.nullcontext()
            with ctx:
                _, loss = model(xb, yb)
                loss_s = loss / args.grad_accum
            if scaler is not None:
                scaler.scale(loss_s).backward()
            else:
                loss_s.backward()
            if is_moe:
                step_ce += float(model.last_moe_stats.get('ce_loss', float(loss.detach()))) / args.grad_accum
            else:
                step_ce += float(loss.detach()) / args.grad_accum

        if scaler is not None:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if scaler is not None:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()

        if is_moe:
            if step < decay_start:
                model.update_expert_biases(arm['bias_gamma'])
            else:
                rem = total_steps - step
                model.decay_expert_biases((rem - 1) / rem)

        cur_step = step + 1
        cum_tokens = cur_step * tok_per_step
        win_ce += step_ce
        win_n += 1

        if (cur_step % args.log_every == 0) or (cur_step == total_steps):
            if is_cuda:
                torch.cuda.synchronize()
            dt = max(1e-3, time.time() - t_win)
            tps = (win_n * tok_per_step) / dt
            mins = (time.time() - t0) / 60.0
            eta_h = ((total_steps - cur_step) * tok_per_step / max(tps, 1.0)) / 3600.0
            extra = ''
            if is_moe:
                stm = model.last_moe_stats
                maxb = max((float(b.ffn.expert_bias.abs().max()) for b in model.blocks), default=0.0)
                dead = sum(int((b.ffn.last_load == 0).sum()) for b in model.blocks if b.ffn.last_load is not None)
                drops = [float(b.ffn.last_drop_frac) for b in model.blocks if b.ffn.last_drop_frac is not None]
                df = sum(drops) / len(drops) if drops else 0.0
                mtp_s = f" mtp={stm['mtp_loss']:.4f}" if 'mtp_loss' in stm else ''
                extra = (f" | ce={win_ce/win_n:.4f}{mtp_s} m/m={stm.get('load_max_over_mean', 0):.2f} "
                         f"ent={stm.get('load_entropy_ratio', 0):.3f} dead={dead} maxb={maxb:.4f} drop={df:.4f}")
            else:
                extra = f" | ce={win_ce/win_n:.4f}"
            vram_s = f" VRAM={torch.cuda.max_memory_allocated()/1e9:.1f}G" if is_cuda else ''
            print(f'step {cur_step:5d}/{total_steps} ({cum_tokens/1e6:5.1f}M) | lr={lr_now:.2e}{extra} '
                  f'| {tps:,.0f} tok/s{vram_s} | {mins:.1f}m eta={eta_h:.1f}h', flush=True)
            win_ce, win_n, t_win = 0.0, 0, time.time()

        want_eval = (cur_step % args.eval_every == 0) or (cur_step == total_steps) or (cur_step == decay_start)
        hit_timeout = (args.max_minutes > 0 and (time.time() - t0) / 60.0 >= args.max_minutes and cur_step < total_steps)

        if want_eval or hit_timeout:
            last_val = evaluate(model, val_batches, device, is_cuda)
            el_m = (time.time() - t0) / 60.0
            tps_avg = cum_tokens / max(1e-3, time.time() - t0)
            rec = {
                'step': cur_step,
                'tokens': cum_tokens,
                'val_loss': round(last_val, 5),
                'elapsed_min': round(el_m, 2),
                'tok_per_s': round(tps_avg, 1),
            }
            if is_moe:
                stm = model.last_moe_stats
                cos_now = model.mean_intra_group_cosine()
                maxb = max((float(b.ffn.expert_bias.abs().max()) for b in model.blocks), default=0.0)
                dead = sum(int((b.ffn.last_load == 0).sum()) for b in model.blocks if b.ffn.last_load is not None)
                drops = [float(b.ffn.last_drop_frac) for b in model.blocks if b.ffn.last_drop_frac is not None]
                df = sum(drops) / len(drops) if drops else 0.0
                rec.update({
                    'intra_cos': round(cos_now, 5),
                    'drop_frac': round(df, 5),
                    'm_over_m': round(stm.get('load_max_over_mean', 0.0), 3),
                    'entropy_ratio': round(stm.get('load_entropy_ratio', 0.0), 4),
                    'dead': dead,
                    'max_bias': round(maxb, 5),
                })
                extra_e = f' | cos={cos_now:.4f} m/m={rec["m_over_m"]:.2f} ent={rec["entropy_ratio"]:.3f} drop={df:.4f} maxb={maxb:.4f}'
            else:
                extra_e = ''
            history.append(rec)
            print(f'EVAL [{name}] step {cur_step:5d} ({cum_tokens/1e6:5.1f}M) | val={last_val:.4f} | {tps_avg:,.0f} tok/s ({el_m:.1f}m){extra_e}', flush=True)
            if last_val <= best_val or not os.path.exists(os.path.join(ckpt_dir, 'best.pt')):
                best_val = min(best_val, last_val)
                save_arm_ckpt('best.pt', cur_step, cum_tokens, last_val)
            write_status()

        if hit_timeout:
            timed_out = True
            print(f'[TIMEOUT] [{name}] safe stop at step {cur_step}/{total_steps} ({(time.time()-t0)/60:.1f}m)', flush=True)
            break

    final_sd = save_arm_ckpt('final.pt', cur_step, cur_step * tok_per_step, last_val)
    gguf_clean = None
    if is_moe:
        maxb_end = max((float(b.ffn.expert_bias.abs().max()) for b in model.blocks), default=0.0)
        g_sd = remap_qwen3moe(final_sd, model.cfg)
        gguf_clean = (not any('mtp' in k for k in g_sd)) and (maxb_end < 1e-4)
        print(f'DONE [{name}] | best={best_val:.4f} | final={last_val:.4f} | max_bias={maxb_end:.5f} | gguf_remap_clean={gguf_clean}', flush=True)
    else:
        print(f'DONE [{name}] | best={best_val:.4f} | final={last_val:.4f}', flush=True)
    write_status(gguf_clean=gguf_clean, timed_out=timed_out)


if __name__ == '__main__':
    main()
'''


LAUNCH_CODE = r'''"""Parallel 2-GPU orchestrator for Kaggle T4x2 rehearsal session."""
import argparse
import glob
import json
import os
import subprocess
import sys
import time


def plot_summary(merged, out_png):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as e:
        print('matplotlib skip:', e, flush=True)
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=140)
    for r in merged['arms']:
        toks = [h['tokens'] / 1e6 for h in r['history']]
        vals = [h['val_loss'] for h in r['history']]
        axes[0].plot(toks, vals, marker='o', linewidth=2, label=f"{r['arm']} ({r['final_val_loss']:.4f})")
        if r['cfg']['kind'] == 'moe':
            pts = [h for h in r['history'] if h.get('entropy_ratio') is not None]
            if pts:
                axes[1].plot([h['tokens'] / 1e6 for h in pts], [h['entropy_ratio'] for h in pts],
                             marker='s', linewidth=2, label=f"{r['arm']} ent")
    axes[0].set_title(f"75M->32E Rehearsal ({merged['session']}) Validation CE Loss")
    axes[0].set_xlabel('Unique Tokens Processed (M)')
    axes[0].set_ylabel('Validation CE Loss')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[1].set_title('MoE Router Load Entropy Ratio (1.0 = Uniform)')
    axes[1].set_xlabel('Unique Tokens Processed (M)')
    axes[1].set_ylabel('Entropy / log(E)')
    axes[1].set_ylim(0.5, 1.02)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--session', required=True)
    p.add_argument('--arms-json', required=True)
    p.add_argument('--runner', required=True)
    p.add_argument('--src-dir', required=True)
    p.add_argument('--out-dir', default='/kaggle/working/rehearsal')
    p.add_argument('--base-ckpt', default='')
    p.add_argument('--data-dir', default='')
    p.add_argument('--block-size', type=int, default=1024)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--grad-accum', type=int, default=8)
    p.add_argument('--target-tokens', type=int, default=160_000_000)
    p.add_argument('--warmup', type=int, default=200)
    p.add_argument('--decay-frac', type=float, default=0.15)
    p.add_argument('--eval-every', type=int, default=250)
    p.add_argument('--log-every', type=int, default=50)
    p.add_argument('--val-batches', type=int, default=32)
    p.add_argument('--chunk-size', type=int, default=1_048_576)
    p.add_argument('--max-minutes', type=float, default=660.0)
    p.add_argument('--poll-secs', type=int, default=60)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    base_ckpt = args.base_ckpt or sorted(glob.glob('/kaggle/input/**/base_75M.pt', recursive=True))[0]
    data_dir = args.data_dir or os.path.dirname(sorted(glob.glob('/kaggle/input/**/tokens_train.npy', recursive=True))[0])
    arms = json.loads(args.arms_json)

    procs = []
    for arm in arms:
        log_p = os.path.join(args.out_dir, f"arm_{arm['name']}.log")
        env = dict(os.environ, PYTHONUNBUFFERED='1')
        if args.device == 'cuda':
            env['CUDA_VISIBLE_DEVICES'] = str(arm['gpu'])
        cmd = [
            sys.executable, '-u', args.runner,
            '--arm-json', json.dumps(arm),
            '--base-ckpt', base_ckpt,
            '--data-dir', data_dir,
            '--src-dir', args.src_dir,
            '--out-dir', args.out_dir,
            '--block-size', str(args.block_size),
            '--batch-size', str(args.batch_size),
            '--grad-accum', str(args.grad_accum),
            '--target-tokens', str(args.target_tokens),
            '--warmup', str(args.warmup),
            '--decay-frac', str(args.decay_frac),
            '--eval-every', str(args.eval_every),
            '--log-every', str(args.log_every),
            '--val-batches', str(args.val_batches),
            '--chunk-size', str(args.chunk_size),
            '--max-minutes', str(args.max_minutes),
            '--device', args.device,
        ]
        lf = open(log_p, 'w', encoding='utf-8')
        pr = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        procs.append((arm, pr, lf, log_p))
        print(f"Launched [{arm['name']}] on GPU {arm['gpu']} (PID {pr.pid}) -> {log_p}", flush=True)

    while True:
        alive = [pr for _, pr, _, _ in procs if pr.poll() is None]
        summaries = []
        for arm, pr, _, log_p in procs:
            last = ''
            if os.path.exists(log_p):
                with open(log_p, encoding='utf-8', errors='replace') as f:
                    lines = f.read().splitlines()
                    if lines:
                        last = lines[-1]
            rc = pr.poll()
            st = 'RUN' if rc is None else f'RC={rc}'
            summaries.append(f"[{arm['name']} {st}] {last}")
        print(' | '.join(summaries), flush=True)
        if not alive:
            break
        time.sleep(max(1, args.poll_secs))

    rcs = []
    for arm, pr, lf, log_p in procs:
        lf.close()
        rc = pr.wait()
        rcs.append((arm['name'], rc, log_p))

    for nm, rc, log_p in rcs:
        if rc != 0:
            print(f'=== ERROR LOG ({nm}) ===', flush=True)
            print(open(log_p, encoding='utf-8', errors='replace').read()[-4000:], flush=True)
            raise RuntimeError(f'Arm {nm} failed with rc={rc}')

    merged = {
        'session': args.session,
        'arms': [json.load(open(os.path.join(args.out_dir, f"arm_{arm['name']}.json"), encoding='utf-8')) for arm in arms],
    }
    out_json = os.path.join(args.out_dir, f'rehearsal_{args.session}.json')
    with open(out_json + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)
    os.replace(out_json + '.tmp', out_json)

    out_png = os.path.join(args.out_dir, f'rehearsal_{args.session}.png')
    plot_summary(merged, out_png)

    print('\n=== SESSION SUMMARY ===', flush=True)
    for r in merged['arms']:
        print(f"  {r['arm']:24s} | best={r['best_val_loss']:.4f} | final={r['final_val_loss']:.4f} | gguf_ok={r['gguf_remap_clean']}", flush=True)


if __name__ == '__main__':
    main()
'''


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


def build_session(sess, packed):
    os.makedirs(sess['dir'], exist_ok=True)
    meta = {
        'id': sess['id'],
        'title': sess['title'],
        'code_file': sess['nb_file'],
        'language': 'python',
        'kernel_type': 'notebook',
        'is_private': True,
        'enable_gpu': True,
        'enable_tpu': False,
        'enable_internet': True,
        'keywords': ['gpu'],
        'dataset_sources': ['sjmoon0621/my-llm-v5', 'sjmoon0621/sft-v2-75m'],
        'kernel_sources': [],
        'competition_sources': [],
        'model_sources': [],
        'machine_shape': 'NvidiaTeslaT4',
    }
    meta_path = os.path.join(sess['dir'], 'kernel-metadata.json')
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)

    cell0_md = (
        f"# 75M → 32E Top-4 + MTP 장기 리허설 ({sess['tag'].upper()})\n\n"
        f"- **구성:** {sess['desc']}\n"
        "- **공통 조건:** `corpus_v5` (`1.65B`), 무중복 1M 청크 순차 스트림 `160M` 토큰 (`4,883` steps × `32,768` tok/st, `block=1024`), WSD `1-sqrt` (`15%` 감쇠 + `bias→0` 쿨다운), 고정 `32` val 배치, 안전 한도 `660분`.\n"
    )

    cell1_unpack = (
        "import base64, hashlib, os, subprocess, zlib\n"
        "import torch\n\n"
        "print('CUDA:', torch.cuda.is_available(), 'count:', torch.cuda.device_count())\n"
        "subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.total', '--format=csv'], check=False)\n\n"
        "WORK = '/kaggle/working/my-llm'\n"
        "os.makedirs(WORK, exist_ok=True)\n"
        "os.chdir(WORK)\n"
        f"PACKED = {json.dumps(packed)}\n"
        "for rel, meta in PACKED.items():\n"
        "    raw = zlib.decompress(base64.b64decode(meta['b64']))\n"
        "    assert hashlib.sha256(raw).hexdigest() == meta['sha256'], rel\n"
        "    os.makedirs(os.path.dirname(rel), exist_ok=True)\n"
        "    with open(rel, 'wb') as f:\n"
        "        f.write(raw)\n"
        "print('Unpacked modules:', sorted(PACKED.keys()))\n"
    )

    cell2_launch = (
        "import json, os, subprocess, sys\n\n"
        "WORK = '/kaggle/working/my-llm'\n"
        "os.chdir(WORK)\n"
        f"RUNNER = {json.dumps(RUNNER_CODE)}\n"
        f"LAUNCHER = {json.dumps(LAUNCH_CODE)}\n"
        "with open('run_rehearsal_arm.py', 'w', encoding='utf-8') as f:\n"
        "    f.write(RUNNER)\n"
        "with open('launch_parallel.py', 'w', encoding='utf-8') as f:\n"
        "    f.write(LAUNCHER)\n\n"
        f"ARMS = {repr(sess['arms'])}\n"
        "subprocess.run([\n"
        "    sys.executable, '-u', 'launch_parallel.py',\n"
        f"    '--session', {json.dumps(sess['tag'])},\n"
        "    '--arms-json', json.dumps(ARMS),\n"
        "    '--runner', os.path.join(WORK, 'run_rehearsal_arm.py'),\n"
        "    '--src-dir', os.path.join(WORK, 'src'),\n"
        "    '--out-dir', '/kaggle/working',\n"
        "    '--block-size', '1024', '--batch-size', '4', '--grad-accum', '8',\n"
        "    '--target-tokens', '160000000', '--warmup', '200', '--decay-frac', '0.15',\n"
        "    '--eval-every', '250', '--log-every', '50', '--val-batches', '32',\n"
        "    '--chunk-size', '1048576', '--max-minutes', '660', '--poll-secs', '60',\n"
        "    '--device', 'cuda',\n"
        "], check=True)\n"
    )

    cell3_inspect = (
        "import json\n"
        f"p = '/kaggle/working/rehearsal_{sess['tag']}.json'\n"
        "res = json.load(open(p))\n"
        "print(json.dumps({a['arm']: {'best': a['best_val_loss'], 'final': a['final_val_loss'], 'delta': a['delta_vs_step0'], 'gguf_ok': a['gguf_remap_clean']} for a in res['arms']}, indent=2))\n"
    )

    nb = {
        'cells': [
            make_md_cell(cell0_md),
            make_code_cell(cell1_unpack),
            make_code_cell(cell2_launch),
            make_code_cell(cell3_inspect),
        ],
        'metadata': {
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python', 'version': '3.10.12'},
        },
        'nbformat': 4,
        'nbformat_minor': 4,
    }
    for i, c in enumerate(nb['cells']):
        if c['cell_type'] == 'code':
            src = ''.join(c['source'])
            ast.parse(src)
            for line in src.splitlines():
                if line.startswith('ARMS = '):
                    ns = {}
                    exec(line, ns)
                    assert ns['ARMS'] == sess['arms']

    nb_path = os.path.join(sess['dir'], sess['nb_file'])
    with open(nb_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f'Wrote {nb_path} ({os.path.getsize(nb_path)} bytes) & {meta_path}')


def run_dry_run(packed):
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    import numpy as np
    import torch
    from model_v2 import GPTv2

    with tempfile.TemporaryDirectory() as tmp:
        for rel, meta in packed.items():
            raw = zlib.decompress(base64.b64decode(meta['b64']))
            assert hashlib.sha256(raw).hexdigest() == meta['sha256'], rel
            dst = os.path.join(tmp, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, 'wb') as f:
                f.write(raw)

        runner_p = os.path.join(tmp, 'run_rehearsal_arm.py')
        launcher_p = os.path.join(tmp, 'launch_parallel.py')
        open(runner_p, 'w', encoding='utf-8').write(RUNNER_CODE)
        open(launcher_p, 'w', encoding='utf-8').write(LAUNCH_CODE)

        # Synthetic 4L tiny base_75M + synthetic .npy train/val
        torch.manual_seed(0)
        b_cfg = dict(
            arch='v2', n_layer=4, n_embd=64, n_head=4, n_kv_head=4,
            block_size=64, vocab_size=256, qk_norm=True, tie_emb=True, z_loss=1e-4,
        )
        m0 = GPTv2(b_cfg, drop=0.0)
        base_ckpt = os.path.join(tmp, 'base_75M.pt')
        torch.save({'cfg': b_cfg, 'model': m0.state_dict()}, base_ckpt)

        data_dir = os.path.join(tmp, 'data')
        os.makedirs(data_dir, exist_ok=True)
        rng = np.random.default_rng(0)
        np.save(os.path.join(data_dir, 'tokens_train.npy'), rng.integers(0, 256, size=16384, dtype=np.uint16))
        np.save(os.path.join(data_dir, 'tokens_val.npy'), rng.integers(0, 256, size=2048, dtype=np.uint16))

        for sess in SESSIONS:
            tiny_arms = []
            for a in sess['arms']:
                ac = dict(a)
                if ac['kind'] == 'moe':
                    ac['n_experts'] = 8
                    ac['top_k'] = 2
                    ac['h_exp'] = 128
                tiny_arms.append(ac)

            out_d = os.path.join(tmp, f"out_{sess['tag']}")
            # block=16, bs=2, accum=2 -> 64 tok/step; 256 tokens -> 4 steps; decay_frac=0.5 -> decay@2
            subprocess.run([
                sys.executable, '-u', launcher_p,
                '--session', sess['tag'],
                '--arms-json', json.dumps(tiny_arms),
                '--runner', runner_p,
                '--src-dir', os.path.join(tmp, 'src'),
                '--out-dir', out_d,
                '--base-ckpt', base_ckpt,
                '--data-dir', data_dir,
                '--block-size', '16', '--batch-size', '2', '--grad-accum', '2',
                '--target-tokens', '256', '--warmup', '1', '--decay-frac', '0.5',
                '--eval-every', '2', '--log-every', '2', '--val-batches', '4',
                '--chunk-size', '256', '--max-minutes', '10', '--poll-secs', '1',
                '--device', 'cpu',
            ], cwd=tmp, check=True)

            merged_p = os.path.join(out_d, f"rehearsal_{sess['tag']}.json")
            assert os.path.exists(merged_p), merged_p
            merged = json.load(open(merged_p, encoding='utf-8'))
            for r in merged['arms']:
                if r['cfg']['kind'] == 'moe':
                    assert r['gguf_remap_clean'] is True, r
                    last_h = r['history'][-1]
                    assert last_h['max_bias'] < 1e-4, last_h
                    if r['cfg'].get('use_static_capacity'):
                        assert 'drop_frac' in last_h and last_h['drop_frac'] is not None
            print(f"REHEARSAL_DRY_RUN_OK {sess['tag']}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()

    ast.parse(RUNNER_CODE)
    ast.parse(LAUNCH_CODE)
    packed = pack_files()
    for sess in SESSIONS:
        build_session(sess, packed)

    if args.dry_run:
        run_dry_run(packed)


if __name__ == '__main__':
    main()
