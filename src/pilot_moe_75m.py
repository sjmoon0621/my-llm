"""75M Dense vs Fine-Grained MoE Upcycling (α=2.0 vs α=4.0) M1 MPS 파일럿 A/B

    # 10스텝 속도/정밀도 사전 확인
    .venv/bin/python -u src/pilot_moe_75m.py --bench

    # 전체 3-way A/B 파일럿 실행
    .venv/bin/python -u src/pilot_moe_75m.py --max-steps 160 --eval-every 40

동일한 학습/검증 배치 시드로 다음 3개 구성을 비교한다:
  1. dense  : runs/25_colab_71m/best.pt 계속 학습 (대조군)
  2. moe_a2 : 16E top-4 (h_exp=384, w_down_scale=2.0)
  3. moe_a4 : 16E top-4 (h_exp=384, w_down_scale=4.0)
"""
import argparse
import gc
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_moe import GPTv2MoE         # noqa: E402
from model_v2 import GPTv2             # noqa: E402
from upcycle_moe import upcycle_state_dict  # noqa: E402


def _open_tokens(data_dir, stem):
    npy_p = os.path.join(data_dir, f'{stem}.npy')
    if os.path.exists(npy_p):
        return np.load(npy_p, mmap_mode='r')
    bin_p = os.path.join(data_dir, f'{stem}.bin')
    return np.memmap(bin_p, dtype=np.uint16, mode='r')


def load_data(data_dir):
    return _open_tokens(data_dir, 'tokens_train'), _open_tokens(data_dir, 'tokens_val')


def fixed_val_batches(val_mm, block_size, batch_size, n_batches, seed=12345):
    rng = np.random.default_rng(seed)
    hi = len(val_mm) - block_size - 1
    batches = []
    for _ in range(n_batches):
        starts = rng.integers(0, hi, size=batch_size)
        x = np.stack([val_mm[s:s + block_size] for s in starts]).astype(np.int64)
        y = np.stack([val_mm[s + 1:s + 1 + block_size] for s in starts]).astype(np.int64)
        batches.append((torch.from_numpy(x), torch.from_numpy(y)))
    return batches


def train_batch(train_mm, rng, block_size, batch_size, device):
    hi = len(train_mm) - block_size - 1
    starts = rng.integers(0, hi, size=batch_size)
    x = np.stack([train_mm[s:s + block_size] for s in starts]).astype(np.int64)
    y = np.stack([train_mm[s + 1:s + 1 + block_size] for s in starts]).astype(np.int64)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def sync_dev(device):
    if device.type == 'mps':
        torch.mps.synchronize()
    elif device.type == 'cuda':
        torch.cuda.synchronize()


@torch.no_grad()
def evaluate_arm(model, val_batches, device, is_moe=False, amp_dtype=None):
    model.eval()
    losses = []
    loads_max_mean, ent_ratios = [], []
    use_amp = amp_dtype is not None and amp_dtype != torch.float32 and device.type in ('cuda', 'cpu')
    for xb, yb in val_batches:
        xb, yb = xb.to(device), yb.to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            _, loss = model(xb, yb)
        losses.append(float(loss))
        if is_moe and model.last_moe_stats:
            loads_max_mean.append(model.last_moe_stats['load_max_over_mean'])
            ent_ratios.append(model.last_moe_stats['load_entropy_ratio'])
    model.train()
    if device.type == 'mps':
        torch.mps.empty_cache()
    res = {'val_loss': sum(losses) / len(losses)}
    if is_moe:
        res['load_max_over_mean'] = sum(loads_max_mean) / max(len(loads_max_mean), 1)
        res['load_entropy_ratio'] = sum(ent_ratios) / max(len(ent_ratios), 1)
        res['intra_group_cos'] = model.mean_intra_group_cosine()
        res['max_bias'] = max(float(b.ffn.expert_bias.abs().max()) for b in model.blocks)
    return res


def lr_schedule(step, max_steps, peak_lr, min_lr, warmup):
    if step <= warmup:
        return peak_lr * step / max(warmup, 1)
    r = (step - warmup) / max(max_steps - warmup, 1)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * min(r, 1.0)))


MOE_SCALES = {'moe_a1': 1.0, 'moe_a2': 2.0, 'moe_a4': 4.0}


def build_arm(arm, dense_ck, block_size, lr, aux_loss=0.01):
    dcfg = dict(dense_ck['cfg'])
    dcfg['block_size'] = max(dcfg['block_size'], block_size)
    if arm == 'dense':
        m = GPTv2(dcfg, drop=0.0)
        m.load_state_dict({k: v.float() for k, v in dense_ck['model'].items()})
        return m, False
    if arm not in MOE_SCALES:
        raise ValueError(f"Unknown arm: {arm} (expected dense or {', '.join(MOE_SCALES)})")
    scale = MOE_SCALES[arm]
    msd, mcfg = upcycle_state_dict(
        dense_ck['model'], dense_ck['cfg'],
        n_experts=16, top_k=4, h_exp=384, w_down_scale=scale,
        pad_noise=1e-3, core_noise=0.0, router_std=0.01, seed=42,
    )
    mcfg['block_size'] = max(mcfg['block_size'], block_size)
    mcfg['router_z_loss_coef'] = 1e-3
    mcfg['aux_loss_coef'] = float(aux_loss)
    m = GPTv2MoE(mcfg, drop=0.0, init_weights=False)
    m.load_state_dict(msd)
    return m, True


def run_arm(arm, dense_ck, train_mm, val_batches, a, device, amp_dtype):
    print(f"\n=== [{arm}] 시작 (max_steps={a.max_steps}, dtype={amp_dtype}) ===", flush=True)
    model, is_moe = build_arm(arm, dense_ck, a.block_size, a.lr, aux_loss=a.aux_loss)
    model = model.to(device)
    decay = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() >= 2]
    nodecay = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() < 2]
    opt = torch.optim.AdamW(
        [{'params': decay, 'weight_decay': a.weight_decay}, {'params': nodecay, 'weight_decay': 0.0}],
        lr=a.lr, betas=(0.9, 0.95),
    )

    use_amp = amp_dtype is not None and amp_dtype != torch.float32 and device.type in ('cuda', 'cpu')
    scaler = torch.amp.GradScaler('cuda') if (device.type == 'cuda' and amp_dtype == torch.float16) else None
    rng = np.random.default_rng(20261217)
    eval_points = {}
    s0 = evaluate_arm(model, val_batches, device, is_moe=is_moe, amp_dtype=amp_dtype)
    eval_points['0'] = s0
    print(f"  step   0 | val={s0['val_loss']:.4f}" +
          (f" | load_m/m={s0['load_max_over_mean']:.2f} ent={s0['load_entropy_ratio']:.4f} "
           f"cos={s0['intra_group_cos']:.5f}" if is_moe else ""), flush=True)

    t_start = time.time()
    tokens_per_step = a.batch_size * a.block_size * a.grad_accum
    cooldown_start = int(0.85 * a.max_steps)

    model.train()
    for step in range(1, a.max_steps + 1):
        lr = lr_schedule(step, a.max_steps, a.lr, a.min_lr, a.warmup)
        for pg in opt.param_groups:
            pg['lr'] = lr

        if is_moe and step >= cooldown_start:
            # GGUF 호환을 위해 마지막 15% 구간에서 dynamic bias를 0으로 선형 감쇠 (aux_loss 유지)
            rem = max(a.max_steps - cooldown_start, 1)
            progress = (step - cooldown_start) / rem
            gamma = a.bias_gamma * max(0.0, 1.0 - progress)
            model.aux_loss_coef = a.aux_loss
            model.decay_expert_biases(0.85)
        else:
            gamma = a.bias_gamma
            if is_moe:
                model.aux_loss_coef = a.aux_loss

        opt.zero_grad(set_to_none=True)
        last_loss = 0.0
        for _ in range(a.grad_accum):
            xb, yb = train_batch(train_mm, rng, a.block_size, a.batch_size, device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                _, loss = model(xb, yb)
                loss_scaled = loss / a.grad_accum
            if scaler is not None:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()
            last_loss += float(loss.detach()) / a.grad_accum

        if not math.isfinite(last_loss):
            raise RuntimeError(f"[{arm}] step {step} non-finite loss: {last_loss}")
        if scaler is not None:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if scaler is not None:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()

        if is_moe:
            if step >= cooldown_start and step == a.max_steps:
                model.decay_expert_biases(0.0)
            elif gamma > 0:
                model.update_expert_biases(gamma)

        if device.type == 'mps' and step % 25 == 0:
            torch.mps.empty_cache()

        if step % a.eval_every == 0 or step == a.max_steps:
            sync_dev(device)
            elapsed = time.time() - t_start
            tok_s = (step * tokens_per_step) / max(elapsed, 1e-6)
            ev = evaluate_arm(model, val_batches, device, is_moe=is_moe, amp_dtype=amp_dtype)
            ev['train_loss'] = last_loss
            ev['tok_s'] = tok_s
            ev['elapsed_s'] = elapsed
            eval_points[str(step)] = ev
            msg = f"  step {step:3d} | val={ev['val_loss']:.4f} | tr={last_loss:.4f} | {tok_s:6.0f} tok/s"
            if is_moe:
                msg += (f" | load_m/m={ev['load_max_over_mean']:.2f} ent={ev['load_entropy_ratio']:.4f} "
                        f"cos={ev['intra_group_cos']:.5f} maxb={ev['max_bias']:.4f}")
            print(msg, flush=True)

    sync_dev(device)
    total_s = time.time() - t_start
    total_tok_s = (a.max_steps * tokens_per_step) / max(total_s, 1e-6)
    del model, opt
    gc.collect()
    if device.type == 'mps':
        torch.mps.empty_cache()
    return {
        'arm': arm,
        'is_moe': is_moe,
        'tokens_per_step': tokens_per_step,
        'total_tokens': a.max_steps * tokens_per_step,
        'total_s': round(total_s, 2),
        'tok_s': round(total_tok_s, 1),
        'evals': eval_points,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='runs/25_colab_71m/best.pt')
    ap.add_argument('--data-dir', default='data/cleaned/corpus_v5')
    ap.add_argument('--block-size', type=int, default=512)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--grad-accum', type=int, default=4)
    ap.add_argument('--val-batches', type=int, default=24)
    ap.add_argument('--max-steps', type=int, default=160)
    ap.add_argument('--eval-every', type=int, default=40)
    ap.add_argument('--warmup', type=int, default=30)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--min-lr', type=float, default=3e-5)
    ap.add_argument('--weight-decay', type=float, default=0.1)
    ap.add_argument('--bias-gamma', type=float, default=5e-3)
    ap.add_argument('--aux-loss', type=float, default=0.02)
    ap.add_argument('--device', default='auto', choices=['auto', 'cuda', 'mps', 'cpu'])
    ap.add_argument('--dtype', default='float32', choices=['float32', 'float16', 'bfloat16'])
    ap.add_argument('--arms', default='dense,moe_a2,moe_a4')
    ap.add_argument('--bench', action='store_true', help='10스텝 속도/안정성 벤치마크만 실행')
    ap.add_argument('--out-json', default='runs/52_pilot_moe_75m/pilot_ab.json')
    a = ap.parse_args()

    if a.device == 'auto':
        if torch.cuda.is_available():
            device = torch.device('cuda')
        elif torch.backends.mps.is_available():
            device = torch.device('mps')
        else:
            device = torch.device('cpu')
    else:
        device = torch.device(a.device)
    dtype_map = {'float32': torch.float32, 'float16': torch.float16, 'bfloat16': torch.bfloat16}
    amp_dtype = dtype_map[a.dtype]

    dense_ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    train_mm, val_mm = load_data(a.data_dir)
    val_batches = fixed_val_batches(val_mm, a.block_size, a.batch_size, a.val_batches)

    if a.bench:
        a.max_steps = 10
        a.eval_every = 10
        a.arms = 'dense,moe_a4'

    results = []
    for arm in [s.strip() for s in a.arms.split(',') if s.strip()]:
        res = run_arm(arm, dense_ck, train_mm, val_batches, a, device, amp_dtype)
        results.append(res)

    if not a.bench:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
        with open(a.out_json, 'w', encoding='utf-8') as f:
            json.dump({'args': vars(a), 'results': results}, f, ensure_ascii=False, indent=2)
        print(f"\nSaved -> {a.out_json}")


if __name__ == '__main__':
    main()
