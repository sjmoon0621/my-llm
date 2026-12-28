"""Stage 2 On-Policy RLAIF — SimPO + 0.1 NLL + 0.15 사전학습 Replay (pure PyTorch, GPTv2).

    .venv/bin/python -u src/rl/train_simpo.py \
        --init runs/41_rlvr_grpo_400m/best.pt \
        --run 42_rlaif_simpo_r1 \
        --data runs/42_rlaif_400m/pairs_r1.jsonl \
        --replay-data data/cleaned/decay_v6/p1_tok/tokens_train.bin \
        --device cuda --bf16

손실 (Meng et al. 2024 SimPO + RPO/Replay 안정화):
  - 길이 정규화 평균 로그확률: avg_lp(y|x) = (1/|y|) Σ log π(y_t | x, y_{<t})
  - SimPO: L_simpo = -log σ( β · (avg_lp(chosen) - avg_lp(rejected)) - γ )
  - Anchor NLL: L_nll = -avg_lp(chosen)  (선호 마진 확대와 동시에 정답 우도 하락 방지)
  - Replay CE: 사전학습 ReplayStream(w=0.15)로 범용 NLU/상식 망각 억제
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import (  # noqa: E402
    compute_response_logps,
    encode_rl_prompt,
    load_gptv2,
    save_gptv2_ckpt,
)
from train_sft import ReplayStream  # noqa: E402


def encode_pairs(rows, tok, sp, max_len):
    """선호 쌍을 (prompt_ids, chosen_ids, rejected_ids) 목록으로 인코딩 (길이 초과 건너뜀)."""
    eot = sp['eot']
    pairs = []
    skipped = 0
    for r in rows:
        c_txt = (r.get('chosen') or '').strip()
        j_txt = (r.get('rejected') or '').strip()
        if not c_txt or not j_txt or c_txt == j_txt:
            skipped += 1
            continue
        p_ids = encode_rl_prompt(r, tok, sp, max_prompt_len=max_len - 256)
        c_ids = tok.encode(c_txt) + [eot]
        j_ids = tok.encode(j_txt) + [eot]
        if len(p_ids) + max(len(c_ids), len(j_ids)) > max_len:
            skipped += 1
            continue
        pairs.append({'id': r.get('id', ''), 'p': p_ids, 'c': c_ids, 'r': j_ids})
    return pairs, skipped


@torch.no_grad()
def eval_simpo(model, val_pairs, pad_id, beta, gamma, nll_w, device, use_bf16, micro_bs):
    if not val_pairs:
        return {'loss': 0.0, 'acc': 0.0, 'margin': 0.0}
    model.eval()
    losses, accs, margins = [], [], []
    for s0 in range(0, len(val_pairs), micro_bs):
        batch = val_pairs[s0:s0 + micro_bs]
        ps = [b['p'] for b in batch]
        cs = [b['c'] for b in batch]
        rs = [b['r'] for b in batch]
        lpc, mc = compute_response_logps(model, ps, cs, pad_id, device, use_bf16=use_bf16, chunk_size=len(batch))
        lpr, mr = compute_response_logps(model, ps, rs, pad_id, device, use_bf16=use_bf16, chunk_size=len(batch))
        avg_c = (lpc * mc).sum(-1) / mc.sum(-1).clamp_min(1.0)
        avg_r = (lpr * mr).sum(-1) / mr.sum(-1).clamp_min(1.0)
        diff = avg_c - avg_r
        loss = -F.logsigmoid(beta * diff - gamma) - nll_w * avg_c
        losses.extend(loss.tolist())
        accs.extend((diff > 0).float().tolist())
        margins.extend(diff.tolist())
    n = max(1, len(losses))
    return {
        'loss': round(sum(losses) / n, 4),
        'acc': round(sum(accs) / n, 4),
        'margin': round(sum(margins) / n, 4),
    }


def cosine_lr(step, total_steps, warmup, lr, min_lr):
    if step < warmup:
        return lr * (step + 1) / max(1, warmup)
    prog = (step - warmup) / max(1, total_steps - warmup)
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--data', nargs='+', required=True)
    ap.add_argument('--replay-data', default='')
    ap.add_argument('--replay-weight', type=float, default=0.15)
    ap.add_argument('--replay-len', type=int, default=512)
    ap.add_argument('--replay-bs', type=int, default=2)
    ap.add_argument('--beta', type=float, default=2.0)
    ap.add_argument('--gamma', type=float, default=0.5)
    ap.add_argument('--nll-weight', type=float, default=0.10)
    ap.add_argument('--lr', type=float, default=1.5e-6)
    ap.add_argument('--min-lr', type=float, default=3e-7)
    ap.add_argument('--epochs', type=float, default=1.0)
    ap.add_argument('--micro-bs', type=int, default=4)
    ap.add_argument('--grad-accum', type=int, default=8)
    ap.add_argument('--max-len', type=int, default=1536)
    ap.add_argument('--n-val', type=int, default=64)
    ap.add_argument('--eval-every', type=int, default=10)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--bf16', action='store_true')
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)

    out_dir = a.run if os.path.isabs(a.run) else os.path.join(ROOT, 'runs', a.run)
    os.makedirs(out_dir, exist_ok=True)
    log_f = open(os.path.join(out_dir, 'train.log'), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + '\n')
        log_f.flush()

    ck_meta, tok, sp, model = load_gptv2(a.init, device=a.device, drop=0.0)
    pad_id = sp['eot']
    use_bf16 = bool(a.bf16 and str(a.device).startswith('cuda'))

    raw_rows = []
    for dp in a.data:
        p = dp if os.path.isabs(dp) else os.path.join(ROOT, dp)
        raw_rows += [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]

    pairs, skipped = encode_pairs(raw_rows, tok, sp, min(a.max_len, model.block_size))
    assert pairs, '유효 SimPO 학습 쌍이 0건입니다'
    rng.shuffle(pairs)
    n_va = min(a.n_val, max(1, len(pairs) // 10)) if len(pairs) >= 10 else 0
    va_pairs, tr_pairs = pairs[:n_va], pairs[n_va:]

    replay = None
    if a.replay_data and a.replay_weight > 0:
        rp = a.replay_data if os.path.isabs(a.replay_data) else os.path.join(ROOT, a.replay_data)
        replay = ReplayStream(rp, a.replay_len, a.replay_bs, a.seed + 19, 0, ck_meta['cfg']['vocab_size'])

    eff_bs = a.micro_bs * a.grad_accum
    steps_per_epoch = max(1, len(tr_pairs) // eff_bs)
    total_steps = max(1, int(round(steps_per_epoch * a.epochs)))
    warmup = max(2, total_steps // 10)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)

    log(f'# SimPO init={a.init} | tr={len(tr_pairs)} va={len(va_pairs)} skip={skipped} | '
        f'steps={total_steps} (micro_bs={a.micro_bs} accum={a.grad_accum}) beta={a.beta} '
        f'gamma={a.gamma} nll={a.nll_weight} rep={a.replay_weight if replay else 0.0}')

    v0 = eval_simpo(model, va_pairs, pad_id, a.beta, a.gamma, a.nll_weight, a.device, use_bf16, a.micro_bs)
    best_acc = v0['acc']
    best_loss = v0['loss']
    log(f"step    0 VAL loss={v0['loss']:.4f} acc={v0['acc']*100:5.1f}% margin={v0['margin']:+.4f}")
    save_gptv2_ckpt(os.path.join(out_dir, 'best.pt'), model, ck_meta, 0, best_loss, extra={'simpo_val': v0})

    idx_pool = list(range(len(tr_pairs)))
    rng.shuffle(idx_pool)
    ptr = 0
    t0 = time.time()

    for step in range(1, total_steps + 1):
        cur_lr = cosine_lr(step - 1, total_steps, warmup, a.lr, a.min_lr)
        for pg in opt.param_groups:
            pg['lr'] = cur_lr

        opt.zero_grad(set_to_none=True)
        model.train()
        st_simpo, st_nll, st_acc, st_mrg = [], [], [], []

        for _ in range(a.grad_accum):
            if ptr + a.micro_bs > len(idx_pool):
                rng.shuffle(idx_pool)
                ptr = 0
            batch = [tr_pairs[idx_pool[ptr + j]] for j in range(min(a.micro_bs, len(idx_pool) - ptr))]
            ptr += len(batch)
            ps = [b['p'] for b in batch]
            cs = [b['c'] for b in batch]
            rs = [b['r'] for b in batch]

            lpc, mc = compute_response_logps(model, ps, cs, pad_id, a.device, use_bf16=use_bf16, chunk_size=len(batch))
            lpr, mr = compute_response_logps(model, ps, rs, pad_id, a.device, use_bf16=use_bf16, chunk_size=len(batch))
            avg_c = (lpc * mc).sum(-1) / mc.sum(-1).clamp_min(1.0)
            avg_r = (lpr * mr).sum(-1) / mr.sum(-1).clamp_min(1.0)
            diff = avg_c - avg_r

            loss_s = -F.logsigmoid(a.beta * diff - a.gamma).mean()
            loss_n = -avg_c.mean()
            loss = (loss_s + a.nll_weight * loss_n) / a.grad_accum
            loss.backward()

            st_simpo.append(float(loss_s.item()))
            st_nll.append(float(loss_n.item()))
            st_acc.append(float((diff > 0).float().mean().item()))
            st_mrg.append(float(diff.mean().item()))

        rep_val = 0.0
        if replay is not None:
            rx, ry = replay.batch(step)
            rx, ry = rx.to(a.device), ry.to(a.device)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                _, ce_loss = model(rx, targets=ry)
            (a.replay_weight * ce_loss).backward()
            rep_val = float(ce_loss.item())

        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()

        if step == 1 or step % 5 == 0 or step == total_steps:
            log(f'step {step:4d}/{total_steps} | simpo {sum(st_simpo)/len(st_simpo):.4f} '
                f'nll {sum(st_nll)/len(st_nll):.3f} rep {rep_val:.3f} | '
                f'acc {sum(st_acc)/len(st_acc)*100:5.1f}% margin {sum(st_mrg)/len(st_mrg):+.4f} '
                f'| gn {gn:.2f} lr {cur_lr:.2e} | {(time.time()-t0)/60:.1f}m')

        if step % a.eval_every == 0 or step == total_steps:
            vr = eval_simpo(model, va_pairs, pad_id, a.beta, a.gamma, a.nll_weight, a.device, use_bf16, a.micro_bs)
            log(f"step {step:4d} VAL loss={vr['loss']:.4f} acc={vr['acc']*100:5.1f}% margin={vr['margin']:+.4f}")
            if (not va_pairs) or (vr['acc'] > best_acc) or (vr['acc'] == best_acc and vr['loss'] <= best_loss):
                best_acc = vr['acc']
                best_loss = vr['loss']
                save_gptv2_ckpt(os.path.join(out_dir, 'best.pt'), model, ck_meta, step, best_loss, extra={'simpo_val': vr})
                log(f'  -> NEW BEST saved (acc={best_acc*100:.1f}% loss={best_loss:.4f})')
            save_gptv2_ckpt(os.path.join(out_dir, 'last.pt'), model, ck_meta, step, vr['loss'], extra={'simpo_val': vr})

    log_f.close()
    print(f'SIMPO_DONE best_acc={best_acc*100:.1f}% best_loss={best_loss:.4f} out={out_dir}', flush=True)


if __name__ == '__main__':
    main()
