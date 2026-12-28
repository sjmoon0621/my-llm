"""400M WSD Continued Pretraining (CPT) — CUDA B200 단일 GPU bf16 + torch.compile + fused AdamW.

    # 로컬 CPU 소형 스모크 (UpLoop-local WSD · stable/best/final 저장 · 재로드 검증)
    .venv/bin/python -u src/train_cpt_cuda.py --tiny --tiny-mode local --cpu \
        --run _zz_cpt_cuda_smoke --block-size 64 --bs 4 --grad-accum 2 \
        --steps 8 --warmup 2 --decay-frac 0.25 --eval-interval 4 \
        --eval-windows 8 --eval-chunk 8 --log 2 --save-fp16

    # Modal B200 본 실행 (+1.000B tok 이어가기, 262,144 tok/step)
    python -u src/train_cpt_cuda.py \
        --init data/cpt_init/39b_local_stable.pt \
        --data data/cleaned/corpus_v6/tokens_train.bin \
        --val-data data/cleaned/corpus_v6/tokens_val.bin \
        --mix-data data/cleaned/decay_v6/p1_tok/tokens_train.bin --mix-ratio 0.5 \
        --run 39b_cpt_uploop_local_1b --block-size 2048 --bs 16 --grad-accum 8 \
        --steps 3815 --warmup 50 --decay-frac 0.25 \
        --lr 4e-5 --min-lr 1e-6 --gate-lr 2e-3 --z-loss 1e-4 \
        --seed 20261212 --step-offset 2720 --tok-offset 356515840 \
        --eval-interval 250 --eval-windows 256 --eval-chunk 32 --log 25 \
        --minutes 210 --compile --save-fp16

설계 원칙 (train_cpt_tpu.py와 수식·평가 100% 정렬):
  1. WSD (Warmup → Stable → 1-sqrt Decay): Stable 끝에서 stable.pt, 최저 val_v6에서 best.pt,
     종료 시 final.pt를 원자적으로(.tmp → replace) 저장한다.
  2. 고정 검증 창 동치성: --eval-chunk 32 단위로 seed 777001/777002에서 256창을 뽑은 뒤
     --bs 단위로 잘라 평가하므로 TPU 3-way(val_v6=2.8635, Base=2.8560)와 동일 창으로 비교된다.
  3. UpLoop 안정성: fp32 마스터 가중치 + CUDA bf16 autocast로 학습하고, --save-fp16 시에도
     loop_gate_* 및 loop_n* 2회차 파라미터는 fp32로 보존한다. 저장 시 원본 모델(raw_model)을
     읽어 torch.compile의 _orig_mod. 접두어가 섞이지 않게 한다.
"""
import argparse
from contextlib import nullcontext
import json
import os
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_v2 import GPTv2                                          # noqa: E402
from train_cpt_tpu import gate_stats_str, sample_windows, wsd_mult  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--init', default='', help='시작 체크포인트 (stable.pt 또는 best.pt)')
    p.add_argument('--data', default='', help='주 사전학습 uint16 .bin 경로')
    p.add_argument('--val-data', default='', help='주 검증 uint16 .bin 경로')
    p.add_argument('--mix-data', default='', help='혼합 고품질 uint16 .bin 경로 (선택)')
    p.add_argument('--mix-val', default='', help='혼합 검증 uint16 .bin 경로 (비우면 mix-data 끝 --mix-val-tail 토큰 분리)')
    p.add_argument('--mix-val-tail', type=int, default=4_000_000, help='--mix-val 없을 때 mix-data 끝 검증 토큰 수')
    p.add_argument('--mix-ratio', type=float, default=0.5, help='배치 내 mix-data 행 비율 (0~1)')
    p.add_argument('--run', required=True)
    p.add_argument('--block-size', type=int, default=2048)
    p.add_argument('--bs', type=int, default=16, help='마이크로배치 행 수')
    p.add_argument('--grad-accum', type=int, default=8, help='스텝당 기울기 누적 횟수')
    p.add_argument('--steps', type=int, default=3815)
    p.add_argument('--warmup', type=int, default=50)
    p.add_argument('--decay-frac', type=float, default=0.25, help='마지막 1-sqrt 감쇠 비율 (0이면 전 구간 Stable)')
    p.add_argument('--decay-steps', type=int, default=-1, help='>=0이면 --decay-frac 대신 고정 감쇠 스텝 수 사용')
    p.add_argument('--skip-steps', type=int, default=0, help='데이터 RNG를 N스텝만큼 미리 진행')
    p.add_argument('--step-offset', type=int, default=0, help='로그·체크포인트용 누적 전역 스텝 오프셋')
    p.add_argument('--tok-offset', type=int, default=0, help='이전 단계 누적 학습 토큰 오프셋')
    p.add_argument('--preload-ram', action='store_true', help='memmap 대신 np.fromfile로 RAM 적재')
    p.add_argument('--lr', type=float, default=4e-5)
    p.add_argument('--min-lr', type=float, default=1e-6)
    p.add_argument('--gate-lr', type=float, default=2e-3, help='loop_gate_* 전용 학습률')
    p.add_argument('--z-loss', type=float, default=1e-4)
    p.add_argument('--seed', type=int, default=20261212)
    p.add_argument('--eval-interval', type=int, default=250)
    p.add_argument('--eval-windows', type=int, default=256, help='고정 검증 총 창 수')
    p.add_argument('--eval-chunk', type=int, default=32, help='RNG 인출 청크 크기 (TPU B_micro=32 정렬용)')
    p.add_argument('--log', type=int, default=25)
    p.add_argument('--minutes', type=float, default=0, help='시간 한도(분, 0이면 무제한)')
    p.add_argument('--compile', action='store_true', help='CUDA torch.compile 활성화')
    p.add_argument('--grad-ckpt', action='store_true', help='블록별 activation checkpointing 활성화')
    p.add_argument('--save-fp16', action='store_true', help='loop_* 제외 가중치를 fp16으로 저장')
    p.add_argument('--no-save-stable', action='store_true')
    p.add_argument('--tokenizer', default='', help='init에 tokenizer가 없을 때 보충할 BPE json 경로')
    p.add_argument('--cpu', action='store_true')
    p.add_argument('--tiny', action='store_true', help='CPU 스모크용 소형 무작위 모델·데이터')
    p.add_argument('--tiny-mode', default='local', choices=('base', 'local', 'chunk'))
    return p.parse_args()


def make_val_batches(arr, seed_v, total_windows, chunk_rows, micro_bs, T):
    """seed_v에서 chunk_rows 단위로 뽑아 micro_bs 배치 목록을 만든다(TPU 3-way 창과 100% 일치)."""
    if arr is None or total_windows <= 0:
        return []
    rv = np.random.default_rng(seed_v)
    out = []
    drawn = 0
    while drawn < total_windows:
        n = min(chunk_rows, total_windows - drawn)
        xs, ys = sample_windows(arr, n, T, rv)
        drawn += n
        for i in range(0, n, micro_bs):
            out.append((torch.from_numpy(xs[i:i + micro_bs]),
                        torch.from_numpy(ys[i:i + micro_bs])))
    return out


def load_model_and_meta(a, device):
    """체크포인트 또는 tiny 모델을 fp32 마스터 가중치로 로드한다."""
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
        raw_model = GPTv2(cfg, drop=0.0)
        raw_model.load_state_dict(ck['model'])
        base_meta = {}
    else:
        ck = torch.load(a.init, map_location='cpu', weights_only=False, mmap=True)
        cfg = dict(ck['cfg'])
        raw_model = GPTv2(cfg, drop=0.0)
        raw_model.load_state_dict(ck['model'])
        if cfg['block_size'] < a.block_size:
            raw_model.grow_positions(a.block_size)
            cfg['block_size'] = a.block_size
        base_meta = {k: v for k, v in ck.items() if k not in ('model', 'opt', 'optimizer', 'scaler')}

    if 'tokenizer' not in base_meta and a.tokenizer and os.path.exists(a.tokenizer):
        with open(a.tokenizer, encoding='utf-8') as f:
            base_meta['tokenizer'] = json.load(f)

    raw_model.grad_ckpt = bool(a.grad_ckpt)
    raw_model.float().to(device)
    return raw_model, cfg, base_meta


def export_state_dict(raw_model, save_fp16):
    """raw_model 가중치를 CPU로 꺼낸다(_orig_mod 없음, freqs_cis complex64, loop_* fp32 유지)."""
    d = {}
    for k, v in raw_model.state_dict().items():
        t = v.detach().cpu()
        if k == 'freqs_cis':
            if t.dtype != torch.complex64:
                t = t.to(torch.complex64)
        elif save_fp16 and t.is_floating_point() and not k.startswith(('loop_gate', 'loop_n')):
            t = t.half()
        d[k] = t
    return d


def build_optimizer(raw_model, a):
    """3개 파라미터 그룹(wd=0.1 / wd=0.0 / loop_gate wd=0.0 + gate_lr)으로 AdamW를 만든다."""
    gate_p, decay_p, nodecay_p = [], [], []
    for n, p in raw_model.named_parameters():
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
        g_min = a.gate_lr * (a.min_lr / max(a.lr, 1e-9))
        groups.append({'params': gate_p, 'weight_decay': 0.0, 'base_lr': a.gate_lr, 'min_lr': g_min})
    kw = dict(lr=a.lr, betas=(0.9, 0.95))
    if not a.cpu:
        kw['fused'] = True
    return torch.optim.AdamW(groups, **kw)


def run(a):
    if not a.cpu and not torch.cuda.is_available():
        raise RuntimeError('CUDA 장치를 찾을 수 없습니다 (--cpu로 테스트하세요)')
    device = torch.device('cpu' if a.cpu else 'cuda')
    if not a.cpu:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision('high')
        torch.cuda.reset_peak_memory_stats()

    out_dir = os.path.join('runs', a.run)
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, 'train.log'), 'a', encoding='utf-8')

    def say(*s):
        msg = ' '.join(str(x) for x in s)
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    raw_model, cfg, base_meta = load_model_and_meta(a, device)
    train_model = torch.compile(raw_model) if (a.compile and not a.cpu) else raw_model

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

    n_mix_rows = int(round(a.bs * a.mix_ratio)) if tr_mix is not None else 0
    n_main_rows = a.bs - n_mix_rows
    tok_per_step = a.bs * a.grad_accum * a.block_size
    add_tok = tok_per_step * a.steps
    decay_steps = min(a.steps, a.decay_steps) if a.decay_steps >= 0 else (int(round(a.steps * a.decay_frac)) if a.decay_frac > 0 else 0)
    decay_start = max(a.warmup, a.steps - decay_steps) if decay_steps > 0 else a.steps

    val_v6 = make_val_batches(va_main, 777001, a.eval_windows, a.eval_chunk, a.bs, a.block_size)
    val_p1 = make_val_batches(va_mix, 777002, a.eval_windows, a.eval_chunk, a.bs, a.block_size)

    n_params = sum(p.numel() for p in raw_model.parameters()) / 1e6
    g_end = a.step_offset + a.steps
    cum_end = a.tok_offset + add_tok
    dev_desc = 'CPU' if a.cpu else torch.cuda.get_device_name(0)
    say(f'# {time.strftime("%Y-%m-%d %H:%M")} · {a.run} · {dev_desc} · {n_params:.2f}M ({raw_model.effective_layers}L, '
        f'mode={cfg.get("loop_mode", "base")}) · bs {a.bs} × accum {a.grad_accum} × T{a.block_size} '
        f'= {tok_per_step:,} tok/step · {a.steps:,}스텝 (전역 {a.step_offset:,}→{g_end:,}, +{add_tok/1e9:.3f}B / 누적 {cum_end/1e9:.3f}B) · '
        f'WSD warmup {a.warmup} / stable→{a.step_offset + decay_start} / 1-sqrt→{g_end} · lr {a.lr}→{a.min_lr} (gate {a.gate_lr})'
        + (f' · compile' if (a.compile and not a.cpu) else '')
        + (f' · grad_ckpt' if a.grad_ckpt else ''))

    opt = build_optimizer(raw_model, a)

    def amp_ctx():
        return nullcontext() if a.cpu else torch.amp.autocast('cuda', dtype=torch.bfloat16)

    def mem_str():
        if a.cpu:
            return ''
        cur = torch.cuda.memory_allocated() / 1e9
        pk = torch.cuda.max_memory_allocated() / 1e9
        return f' · VRAM {cur:.1f}GB(pk {pk:.1f})'

    def save_ckpt(name, g_step, cum_tok, val_dict):
        path = os.path.join(out_dir, name)
        tmp = path + '.tmp'
        payload = {
            **base_meta,
            'cfg': cfg,
            'model': export_state_dict(raw_model, a.save_fp16),
            'iter': g_step,
            'cum_tokens': cum_tok,
            'val': val_dict.get('v6', float('inf')),
            'vals': val_dict,
        }
        torch.save(payload, tmp)
        os.replace(tmp, path)
        say(f'  저장: {path} (step {g_step}, {cum_tok/1e9:.3f}B tok, {os.path.getsize(path)/1e6:.1f} MB)')

    def eval_set(batches_list):
        if not batches_list:
            return float('nan')
        raw_model.eval()
        tot_ce, tot_rows = 0.0, 0
        with torch.no_grad():
            for xb_c, yb_c in batches_list:
                xb = xb_c.to(device, non_blocking=(not a.cpu))
                yb = yb_c.to(device, non_blocking=(not a.cpu))
                with amp_ctx():
                    logits, _ = raw_model(xb)
                ce = F.cross_entropy(logits.float().view(-1, logits.size(-1)), yb.view(-1))
                tot_ce += ce.item() * xb.shape[0]
                tot_rows += xb.shape[0]
        raw_model.train()
        return tot_ce / max(1, tot_rows)

    def do_eval(g_step, step_now):
        cum_tok = a.tok_offset + step_now * tok_per_step
        vv6 = eval_set(val_v6)
        vp1 = eval_set(val_p1)
        gs = gate_stats_str(raw_model)
        el = (time.time() - t_start) / 60.0
        extra = f' · {gs}' if gs else ''
        say(f'EVAL step {g_step:5d} ({cum_tok/1e6:7.1f}M tok) | val_v6 {vv6:.4f} | val_p1 {vp1:.4f}{extra} | {el:.1f}분')
        return {'v6': vv6, 'p1': vp1}

    def next_microbatch(rng):
        if n_mix_rows == 0:
            xs, ys = sample_windows(tr_main, a.bs, a.block_size, rng)
        elif n_main_rows == 0:
            xs, ys = sample_windows(tr_mix, a.bs, a.block_size, rng)
        else:
            x1, y1 = sample_windows(tr_main, n_main_rows, a.block_size, rng)
            x2, y2 = sample_windows(tr_mix, n_mix_rows, a.block_size, rng)
            xs = np.concatenate([x1, x2], axis=0)
            ys = np.concatenate([y1, y2], axis=0)
        xb = torch.from_numpy(xs)
        yb = torch.from_numpy(ys)
        if not a.cpu:
            xb = xb.pin_memory()
            yb = yb.pin_memory()
        return xb, yb

    raw_model.train()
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

    v0 = do_eval(a.step_offset, 0)
    best_v6 = v0['v6']
    last_val = v0
    loss_acc = []
    saved_stable = False
    timed_out = False
    g_step = a.step_offset

    for step in range(1, a.steps + 1):
        g_step = a.step_offset + step
        cum_tok = a.tok_offset + step * tok_per_step
        mult = wsd_mult(step - 1, a.steps, a.warmup, decay_steps)
        for g in opt.param_groups:
            g['lr'] = g['min_lr'] + (g['base_lr'] - g['min_lr']) * mult

        opt.zero_grad(set_to_none=True)
        step_loss = torch.zeros((), device=device)
        for _ in range(a.grad_accum):
            xb_c, yb_c = next_microbatch(rng)
            xb = xb_c.to(device, non_blocking=(not a.cpu))
            yb = yb_c.to(device, non_blocking=(not a.cpu))
            with amp_ctx():
                logits, _ = train_model(xb)
            lf = logits.float()
            ce = F.cross_entropy(lf.view(-1, lf.size(-1)), yb.view(-1))
            loss = ce
            if a.z_loss > 0:
                lz = torch.logsumexp(lf, dim=-1)
                loss = loss + a.z_loss * (lz ** 2).mean()
            (loss / a.grad_accum).backward()
            step_loss = step_loss + ce.detach() / a.grad_accum

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()
        loss_acc.append(step_loss)

        want_stable = (not a.no_save_stable and not saved_stable and decay_steps > 0 and step == decay_start)
        want_eval = (g_step % a.eval_interval == 0 or step == a.steps or want_stable)
        if want_eval:
            last_val = do_eval(g_step, step)
            if want_stable:
                save_ckpt('stable.pt', g_step, cum_tok, last_val)
                saved_stable = True
            if last_val['v6'] < best_v6:
                best_v6 = last_val['v6']
                save_ckpt('best.pt', g_step, cum_tok, last_val)

        if step % a.log == 0 or step == a.steps:
            if not a.cpu:
                torch.cuda.synchronize()
            dt = max(1e-3, time.time() - t_win)
            nwin = len(loss_acc)
            mean_l = torch.stack(loss_acc).float().mean().item()
            loss_acc = []
            tps = (nwin * tok_per_step) / dt
            mins = (time.time() - t_start) / 60.0
            cur_lr = opt.param_groups[0]['lr']
            say(f'STEP {step:5d}/{a.steps} (g{g_step:5d} · {cum_tok/1e6:7.1f}M) | loss {mean_l:.4f} | lr {cur_lr:.2e} | '
                f'{dt/nwin:.2f}s/st | {tps:,.0f} tok/s{mem_str()} | {mins:.1f}m')
            t_win = time.time()
            if a.minutes and mins >= a.minutes and step < a.steps:
                last_val = do_eval(g_step, step)
                save_ckpt('timeout.pt', g_step, cum_tok, last_val)
                say(f'[시간 한도] step {step} (전역 {g_step})에서 종료 ({mins:.1f}분)')
                timed_out = True
                break

    if not timed_out:
        final_tok = a.tok_offset + a.steps * tok_per_step
        save_ckpt('final.pt', g_step, final_tok, last_val)
    say(f'CPT_DONE {a.run} · g_step {g_step} · final_v6 {last_val["v6"]:.4f} · best_v6 {best_v6:.4f} · {(time.time()-t_start)/60:.1f}분')
    logf.close()


if __name__ == '__main__':
    run(parse_args())
