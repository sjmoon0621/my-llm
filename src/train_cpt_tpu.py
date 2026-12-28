"""400M WSD Continued Pretraining (CPT) — Kaggle TPU v5e-8 SPMD (26L Base · 44L UpLoop-local · 44L UpLoop-chunk).

    # 로컬 CPU 소형 스모크 (흐름 · WSD 감쇠 · stable/final 저장 · 44L 언롤 검증)
    .venv/bin/python -u src/train_cpt_tpu.py --tiny --cpu --run zz_cpt_smoke --steps 12 --eval-interval 4 --log 4

    # Kaggle TPU v5e-8 SPMD 본 실행 (고정 모양 B_global × T → 컴파일 1회)
    PJRT_DEVICE=TPU python -u src/train_cpt_tpu.py \
        --init /tmp/init_uploop_chunk.pt \
        --data /kaggle/input/my-llm-v6/tokens_train.bin \
        --val-data /kaggle/input/my-llm-v6/tokens_val.bin \
        --mix-data /kaggle/input/run28-decay-p1/tokens_train.bin --mix-ratio 0.5 \
        --mix-val /kaggle/input/run28-decay-p1/tokens_val.bin \
        --run 39c_cpt_uploop_chunk --block-size 2048 --per-chip-bs 4 --grad-accum 4 \
        --steps 3000 --warmup 100 --decay-frac 0.2 --lr 1e-4 --min-lr 3e-6 --gate-lr 3e-4 \
        --eval-interval 300 --grad-ckpt --save-fp16

설계 원칙 (notes/50, notes/51):
  1. WSD (Warmup → Stable → 1-sqrt Decay): Stable 끝 지점에 stable.pt를 저장해 필요 시
     감쇠 전 상태에서 그대로 연장(--resume) 가능하고, 마지막 decay_frac 구간은 1-sqrt 감쇠 후 final.pt 저장.
  2. TPU v5e-8 SPMD 최적화:
     - 입력 모양 (world × per_chip_bs, block_size) 1종 고정 → XLA 컴파일 1회.
     - 실수 RoPE(apply_rope_real) + dtype 정렬 SDPA(sdpa_same_dtype) + torch_xla reentrant grad_ckpt.
  3. UpLoop 분리형 벡터 게이트(loop_gate_attn, loop_gate_ffn)는 weight_decay=0.0 및 별도 --gate-lr 적용.
     매 eval마다 게이트 |tanh| 분포(mean/p95/max)와 val_v6 · val_p1를 함께 기록한다.
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_v2                      # noqa: E402
from model_v2 import GPTv2           # noqa: E402


def apply_rope_real(x, fr, pos=0):
    """model_v2.apply_rope의 실수 곱셈 판 (XLA 복소수 뷰 회피)."""
    T = x.shape[2]
    xr = x.float().reshape(*x.shape[:-1], -1, 2)
    f = fr[pos:pos + T]
    cos, sin = f[..., 0].view(1, 1, T, -1), f[..., 1].view(1, 1, T, -1)
    a, b = xr[..., 0], xr[..., 1]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).type_as(x)


def sdpa_same_dtype(q, k, v, *args, **kwargs):
    """XLA autocast에서 QK-Norm(fp32)과 V(bf16)의 dtype 불일치를 맞춘다."""
    if q.dtype != v.dtype or k.dtype != v.dtype:
        q, k = q.to(v.dtype), k.to(v.dtype)
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, *args, **kwargs)


class _FunctionalForTPU:
    scaled_dot_product_attention = staticmethod(sdpa_same_dtype)

    def __getattr__(self, name):
        return getattr(torch.nn.functional, name)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--init', default='', help='시작 체크포인트 (base_400M.pt 또는 upcycle_loop 산출물)')
    p.add_argument('--data', default='', help='주 사전학습 uint16 .bin 경로')
    p.add_argument('--val-data', default='', help='주 검증 uint16 .bin 경로')
    p.add_argument('--mix-data', default='', help='혼합 고품질 uint16 .bin 경로 (선택)')
    p.add_argument('--mix-val', default='', help='혼합 검증 uint16 .bin 경로 (비우면 mix-data 끝 --mix-val-tail 토큰 자동 분리)')
    p.add_argument('--mix-val-tail', type=int, default=4_000_000, help='--mix-val 없을 때 mix-data 끝에서 떼어낼 검증 토큰 수')
    p.add_argument('--mix-ratio', type=float, default=0.5, help='배치 내 mix-data 행 비율 (0~1)')
    p.add_argument('--run', required=True)
    p.add_argument('--block-size', type=int, default=2048)
    p.add_argument('--per-chip-bs', type=int, default=4, help='칩당 마이크로배치 행 수')
    p.add_argument('--grad-accum', type=int, default=4, help='스텝당 기울기 누적 횟수')
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--warmup', type=int, default=100)
    p.add_argument('--decay-frac', type=float, default=0.2, help='마지막 1-sqrt 감쇠 비율 (0이면 전 구간 Stable)')
    p.add_argument('--decay-steps', type=int, default=-1, help='>=0이면 --decay-frac 대신 고정 감쇠 스텝 수 사용')
    p.add_argument('--skip-steps', type=int, default=0, help='데이터 RNG를 정확히 N스텝만큼 미리 진행(이어가기 비중복)')
    p.add_argument('--step-offset', type=int, default=0, help='로그·체크포인트·eval 정렬용 누적 전역 스텝 오프셋')
    p.add_argument('--preload-ram', action='store_true', help='memmap 대신 np.fromfile로 RAM에 직접 올림(I/O 병목 회피)')
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--min-lr', type=float, default=3e-6)
    p.add_argument('--gate-lr', type=float, default=3e-4, help='loop_gate_* 전용 학습률')
    p.add_argument('--z-loss', type=float, default=1e-4)
    p.add_argument('--seed', type=int, default=20261209)
    p.add_argument('--eval-interval', type=int, default=300)
    p.add_argument('--eval-batches', type=int, default=8, help='검증 시 평가할 고정 글로벌 배치 수')
    p.add_argument('--log', type=int, default=20)
    p.add_argument('--minutes', type=float, default=0, help='시간 한도(분, 0이면 무제한)')
    p.add_argument('--grad-ckpt', action='store_true')
    p.add_argument('--save-fp16', action='store_true')
    p.add_argument('--no-save-stable', action='store_true')
    p.add_argument('--cpu', action='store_true')
    p.add_argument('--cpu-world', type=int, default=1)
    p.add_argument('--tiny', action='store_true', help='CPU 스모크용 소형 무작위 모델·데이터')
    p.add_argument('--tiny-mode', default='chunk', choices=('base', 'local', 'chunk'))
    return p.parse_args()


def wsd_mult(step, total_steps, warmup, decay_steps):
    """WSD 스케줄 배율 (0~1): Warmup → Stable(1.0) → 1-sqrt Decay."""
    if warmup > 0 and step < warmup:
        return (step + 1) / float(warmup)
    if decay_steps <= 0:
        return 1.0
    decay_start = max(warmup, total_steps - decay_steps)
    if step < decay_start:
        return 1.0
    prog = min(1.0, max(0.0, (step - decay_start) / float(decay_steps)))
    return max(0.0, 1.0 - math.sqrt(prog))


def sample_windows(arr, n_rows, T, rng):
    """uint16 memmap에서 결정적 RNG로 고정 길이 (x, y) 청크를 추출한다."""
    hi = len(arr) - T - 1
    assert hi > 0, f'데이터 길이({len(arr)}) <= T+1({T + 1})'
    starts = rng.integers(0, hi, size=n_rows)
    xs = np.empty((n_rows, T), dtype=np.int64)
    ys = np.empty((n_rows, T), dtype=np.int64)
    for r, s in enumerate(starts):
        chunk = arr[s:s + T + 1]
        xs[r] = chunk[:-1]
        ys[r] = chunk[1:]
    return xs, ys


def gate_stats_str(model):
    """게이트 |tanh| 분포(mean/p95/max)와 2회차 Norm 드리프트를 요약 문자열로 반환 (CPU에서 계산)."""
    parts = []
    if getattr(model, 'loop_gate_attn', None) is not None:
        ga = torch.tanh(model.loop_gate_attn.detach().cpu().float()).abs()
        gf = torch.tanh(model.loop_gate_ffn.detach().cpu().float()).abs()
        parts.append(
            f'g_attn={ga.mean():.3f}/p95={torch.quantile(ga, 0.95):.3f}/max={ga.max():.3f} '
            f'g_ffn={gf.mean():.3f}/p95={torch.quantile(gf, 0.95):.3f}/max={gf.max():.3f}'
        )
    elif getattr(model, 'loop_gates', None) is not None:
        gs = torch.tanh(model.loop_gates.detach().cpu().float()).abs()
        parts.append(f'gate={gs.mean():.3f}/max={gs.max():.3f}')
    if getattr(model, 'loop_n1', None) is not None:
        diffs = []
        for phys_i, g_i in model._plan:
            if g_i is not None:
                d1 = (model.loop_n1[g_i].weight.detach().cpu().float() - model.blocks[phys_i].n1.weight.detach().cpu().float()).abs().mean().item()
                diffs.append(d1)
        if diffs:
            parts.append(f'dn1={sum(diffs)/len(diffs):.4f}')
    return ' · '.join(parts)


def forward_tpu(model, idx, use_ckpt=False, ckpt_fn=None):
    """model_v2.GPTv2의 TPU XLA 호환 순전파 (reentrant grad_ckpt 지원)."""
    B, T = idx.shape
    x = model.tok_emb(idx)
    f = model.freqs_cis[:T]
    do_ckpt = use_ckpt and torch.is_grad_enabled() and ckpt_fn is not None
    for phys_i, g_i in model._plan:
        blk = model.blocks[phys_i]
        sa, sf, n1, n2 = model._step_mods(g_i)
        if do_ckpt:
            if g_i is None:
                x = ckpt_fn(lambda a, b, _blk=blk: _blk(a, b), x, f, use_reentrant=True)
            else:
                x = ckpt_fn(
                    lambda a, b, s1, s2, _blk=blk, _n1=n1, _n2=n2: _blk(a, b, None, 0, s1, s2, _n1, _n2),
                    x, f, sa, sf, use_reentrant=True,
                )
        else:
            x = blk(x, f) if g_i is None else blk(x, f, None, 0, sa, sf, n1, n2)
    return model.head(model.norm_f(x))


def run(a):
    if a.cpu:
        xm = met = xs = mesh = None
        device, world = torch.device('cpu'), a.cpu_world
    else:
        import torch_xla.core.xla_model as xm
        import torch_xla.debug.metrics as met
        import torch_xla.distributed.spmd as xs
        import torch_xla.runtime as xr
        xr.use_spmd()
        world = xr.global_runtime_device_count()
        mesh = xs.Mesh(np.arange(world), (world, 1), ('data', 'model'))
        device = xm.xla_device()

    ckpt_fn = None
    if a.grad_ckpt:
        try:
            from torch_xla.utils.checkpoint import checkpoint as ckpt_fn
        except ImportError:
            from torch.utils.checkpoint import checkpoint as ckpt_fn

    out_dir = os.path.join('runs', a.run)
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, 'train.log'), 'a', encoding='utf-8')

    def say(*s):
        msg = ' '.join(str(x) for x in s)
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    def put(xb, yb):
        xb, yb = xb.to(device), yb.to(device)
        if xs is not None:
            xs.mark_sharding(xb, mesh, (0, None))
            xs.mark_sharding(yb, mesh, (0, None))
        return xb, yb

    # 1. 모델 로드
    if a.tiny:
        from upcycle_loop import upcycle_uploop
        torch.manual_seed(0)
        cfg = dict(arch='v2', n_layer=10, n_embd=64, n_head=4, n_kv_head=4,
                   block_size=a.block_size, vocab_size=256, qk_norm=True, tie_emb=False)
        m0 = GPTv2(cfg, drop=0.0)
        ck = {'cfg': cfg, 'model': m0.state_dict()}
        if a.tiny_mode in ('local', 'chunk'):
            ck = upcycle_uploop(ck, start=2, end=8, repeats=2, mode=a.tiny_mode,
                                chunk_size=3, gate_type='vector', sep_norm=True)
        cfg = dict(ck['cfg'])
        model = GPTv2(cfg, drop=0.0)
        model.load_state_dict(ck['model'])
        base_meta = {}
    else:
        ck = torch.load(a.init, map_location='cpu', weights_only=False, mmap=True)
        cfg = dict(ck['cfg'])
        model = GPTv2(cfg, drop=0.0)
        model.load_state_dict(ck['model'])
        if cfg['block_size'] < a.block_size:
            model.grow_positions(a.block_size)
            cfg['block_size'] = a.block_size
        base_meta = {k: v for k, v in ck.items() if k not in ('model', 'opt', 'optimizer', 'scaler')}

    # TPU용 실수 RoPE & dtype 정렬 SDPA 적용
    model_v2.apply_rope = apply_rope_real
    model_v2.F = _FunctionalForTPU()
    model.freqs_cis = torch.view_as_real(model.freqs_cis).contiguous()

    def export_sd():
        d = {}
        for k, v in model.state_dict().items():
            t = v.detach().cpu()
            if k == 'freqs_cis':
                t = torch.view_as_complex(t.float().contiguous())
            elif a.save_fp16 and t.is_floating_point() and not k.startswith(('loop_gate', 'loop_n')):
                t = t.half()
            d[k] = t
        return d

    def save_ckpt(name, step, val_dict):
        path = os.path.join(out_dir, name)
        payload = {**base_meta, 'cfg': cfg, 'model': export_sd(), 'iter': step,
                   'val': val_dict.get('v6', float('inf')), 'vals': val_dict}
        torch.save(payload, path)
        say(f'  저장: {path} (step {step}, {os.path.getsize(path)/1e6:.1f} MB)')

    # 2. 데이터 memmap (또는 tiny 무작위 배열)
    if a.tiny:
        rng_d = np.random.default_rng(0)
        tr_main = rng_d.integers(0, cfg['vocab_size'], size=max(10000, a.block_size * 32), dtype=np.uint16)
        va_main = rng_d.integers(0, cfg['vocab_size'], size=max(4000, a.block_size * 16), dtype=np.uint16)
        tr_mix = rng_d.integers(0, cfg['vocab_size'], size=max(10000, a.block_size * 32), dtype=np.uint16)
        va_mix = rng_d.integers(0, cfg['vocab_size'], size=max(4000, a.block_size * 16), dtype=np.uint16)
    else:
        loader = (lambda p: np.fromfile(p, dtype=np.uint16)) if a.preload_ram else (lambda p: np.memmap(p, dtype=np.uint16, mode='r'))
        tr_main = loader(a.data)
        va_main = loader(a.val_data) if a.val_data else None
        tr_mix = loader(a.mix_data) if a.mix_data else None
        if a.mix_val:
            va_mix = loader(a.mix_val)
        elif tr_mix is not None and a.mix_val_tail > 0 and len(tr_mix) > a.mix_val_tail + a.block_size * 4:
            va_mix = tr_mix[-a.mix_val_tail:]
            tr_mix = tr_mix[:-a.mix_val_tail]
        else:
            va_mix = None

    B_micro = world * a.per_chip_bs
    n_mix_rows = int(round(B_micro * a.mix_ratio)) if tr_mix is not None else 0
    n_main_rows = B_micro - n_mix_rows
    tok_per_step = B_micro * a.grad_accum * a.block_size
    total_tok = tok_per_step * a.steps
    if a.decay_steps >= 0:
        decay_steps = min(a.steps, a.decay_steps)
    else:
        decay_steps = int(round(a.steps * a.decay_frac)) if a.decay_frac > 0 else 0
    decay_start = max(a.warmup, a.steps - decay_steps) if decay_steps > 0 else a.steps

    # 고정 val 배치 미리 생성 (모든 Arm이 100% 동일 val 창 비교)
    def make_val_batches(arr, seed_v):
        if arr is None:
            return []
        rv = np.random.default_rng(seed_v)
        out = []
        for _ in range(a.eval_batches):
            xs, ys = sample_windows(arr, B_micro, a.block_size, rv)
            out.append((torch.from_numpy(xs), torch.from_numpy(ys)))
        return out

    val_v6 = make_val_batches(va_main, 777001)
    val_p1 = make_val_batches(va_mix, 777002)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    g_end = a.step_offset + a.steps
    say(f'# {time.strftime("%Y-%m-%d %H:%M")} · {a.run} · {n_params:.2f}M ({model.effective_layers}L, '
        f'mode={cfg.get("loop_mode", "base")}) · 칩 {world} × bs {a.per_chip_bs} × accum {a.grad_accum} × T{a.block_size} '
        f'= {tok_per_step:,} tok/step · {a.steps:,}스텝 (전역 {a.step_offset:,}→{g_end:,}, +{total_tok/1e9:.3f}B / 누적 {g_end*tok_per_step/1e9:.3f}B) · '
        f'WSD warmup {a.warmup} / stable→{a.step_offset + decay_start} / 1-sqrt→{g_end} · lr {a.lr}→{a.min_lr} (gate {a.gate_lr})'
        + (f' · skip {a.skip_steps:,}' if a.skip_steps else '')
        + (' · RAM' if a.preload_ram else ''))

    model.to(device).train()

    # 3. Optimizer param groups (gate는 wd=0 + 별도 lr)
    gate_p, decay_p, nodecay_p = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if 'loop_gate' in n:
            gate_p.append(p)
        elif p.dim() >= 2 and 'tok_emb' not in n:
            decay_p.append(p)
        else:
            nodecay_p.append(p)
    groups = [
        {'params': decay_p, 'weight_decay': 0.1, 'base_lr': a.lr, 'min_lr': a.min_lr},
        {'params': nodecay_p, 'weight_decay': 0.0, 'base_lr': a.lr, 'min_lr': a.min_lr},
    ]
    if gate_p:
        groups.append({'params': gate_p, 'weight_decay': 0.0, 'base_lr': a.gate_lr, 'min_lr': a.gate_lr * (a.min_lr / max(a.lr, 1e-9))})
    opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.95))

    dev_type = 'cpu' if a.cpu else 'xla'
    compiles = lambda: (met.metric_data('CompileTime') or [0])[0] if met else 0

    def mem_str():
        if xm is None:
            return ''
        try:
            m = xm.get_memory_info(device)
            return f' · HBM {m.get("bytes_used",0)/1e9:.1f}/{m.get("bytes_limit",0)/1e9:.1f}GB(pk {m.get("peak_bytes_used",0)/1e9:.1f})'
        except Exception:
            return ''

    def eval_set(batches_list):
        if not batches_list:
            return float('nan')
        model.eval()
        tot = torch.zeros((), device=device)
        with torch.no_grad():
            for xb_c, yb_c in batches_list:
                xb, yb = put(xb_c, yb_c)
                with torch.autocast(dev_type, dtype=torch.bfloat16):
                    logits = forward_tpu(model, xb, use_ckpt=False)
                tot = tot + F.cross_entropy(logits.float().view(-1, logits.size(-1)), yb.view(-1))
                if xm is not None:
                    xm.mark_step()
        model.train()
        return tot.item() / len(batches_list)

    def do_eval(step):
        vv6 = eval_set(val_v6)
        vp1 = eval_set(val_p1)
        gs = gate_stats_str(model)
        el = (time.time() - t_start) / 60.0
        extra = f' · {gs}' if gs else ''
        say(f'EVAL step {step:5d} ({step*tok_per_step/1e6:6.1f}M tok) | val_v6 {vv6:.4f} | val_p1 {vp1:.4f}{extra} | {el:.1f}분')
        return {'v6': vv6, 'p1': vp1}

    def next_microbatch(rng):
        if n_mix_rows == 0:
            xs, ys = sample_windows(tr_main, B_micro, a.block_size, rng)
        elif n_main_rows == 0:
            xs, ys = sample_windows(tr_mix, B_micro, a.block_size, rng)
        else:
            x1, y1 = sample_windows(tr_main, n_main_rows, a.block_size, rng)
            x2, y2 = sample_windows(tr_mix, n_mix_rows, a.block_size, rng)
            xs = np.concatenate([x1, x2], axis=0)
            ys = np.concatenate([y1, y2], axis=0)
        return torch.from_numpy(xs), torch.from_numpy(ys)

    t_start = t_win = time.time()
    rng = np.random.default_rng(a.seed)
    if a.skip_steps > 0:
        hi_main = len(tr_main) - a.block_size - 1
        hi_mix = (len(tr_mix) - a.block_size - 1) if tr_mix is not None else 0
        for _ in range(a.skip_steps * a.grad_accum):
            if n_main_rows > 0:
                rng.integers(0, hi_main, size=n_main_rows)
            if n_mix_rows > 0:
                rng.integers(0, hi_mix, size=n_mix_rows)
    v0 = do_eval(a.step_offset)
    best_v6 = v0['v6']

    loss_acc = []
    saved_stable = False
    last_val = v0
    # XLA 그래프 단일화: step 1에서 grad 버퍼 할당 후 set_to_none=False로 재사용
    timed_out = False
    g_step = a.step_offset
    for step in range(1, a.steps + 1):
        g_step = a.step_offset + step
        mult = wsd_mult(step - 1, a.steps, a.warmup, decay_steps)
        for g in opt.param_groups:
            g['lr'] = g['min_lr'] + (g['base_lr'] - g['min_lr']) * mult

        opt.zero_grad(set_to_none=(step == 1))
        step_loss = torch.zeros((), device=device)
        for _ in range(a.grad_accum):
            xb_c, yb_c = next_microbatch(rng)
            xb, yb = put(xb_c, yb_c)
            with torch.autocast(dev_type, dtype=torch.bfloat16):
                logits = forward_tpu(model, xb, use_ckpt=a.grad_ckpt, ckpt_fn=ckpt_fn)
            lf = logits.float()
            ce = F.cross_entropy(lf.view(-1, lf.size(-1)), yb.view(-1))
            loss = ce
            if a.z_loss > 0:
                lz = torch.logsumexp(lf, dim=-1)
                loss = loss + a.z_loss * (lz ** 2).mean()
            (loss / a.grad_accum).backward()
            step_loss = step_loss + ce.detach() / a.grad_accum
            if xm is not None and a.grad_accum > 1:
                xm.mark_step()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if xm is not None:
            xm.mark_step()
        loss_acc.append(step_loss)

        want_stable = (not a.no_save_stable and not saved_stable and decay_steps > 0 and step == decay_start)
        want_eval = (g_step % a.eval_interval == 0 or step == a.steps or want_stable)
        if want_eval:
            last_val = do_eval(g_step)
            if want_stable:
                save_ckpt('stable.pt', g_step, last_val)
                saved_stable = True
            if last_val['v6'] < best_v6:
                best_v6 = last_val['v6']
                save_ckpt('best.pt', g_step, last_val)

        if step % a.log == 0 or step == a.steps:
            if xm is not None:
                xm.wait_device_ops()
            dt = max(1e-3, time.time() - t_win)
            nwin = len(loss_acc)
            mean_l = torch.stack(loss_acc).float().mean().item()
            loss_acc = []
            tps = (nwin * tok_per_step) / dt
            mins = (time.time() - t_start) / 60.0
            cur_lr = opt.param_groups[0]['lr']
            say(f'STEP {step:5d}/{a.steps} (g{g_step:5d} · {g_step*tok_per_step/1e6:6.1f}M) | loss {mean_l:.4f} | lr {cur_lr:.2e} | '
                f'{dt/nwin:.2f}s/st | {tps:,.0f} tok/s | cmp {compiles()}{mem_str()} | {mins:.1f}m')
            t_win = time.time()
            if a.minutes and mins >= a.minutes and step < a.steps:
                last_val = do_eval(g_step)
                save_ckpt('timeout.pt', g_step, last_val)
                say(f'[시간 한도] step {step} (전역 {g_step})에서 종료 ({mins:.1f}분)')
                timed_out = True
                break

    if not timed_out:
        save_ckpt('final.pt', g_step, last_val)
    say(f'CPT_DONE {a.run} · g_step {g_step} · final_v6 {last_val["v6"]:.4f} · best_v6 {best_v6:.4f} · {(time.time()-t_start)/60:.1f}분')
    logf.close()


if __name__ == '__main__':
    run(parse_args())
