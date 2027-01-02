"""400M -> 32E Top-4 + MTP MoE Upcycling CPT/WSD — Kaggle TPU v5e-8 SPMD 학습 스크립트.

    # 1. 로컬 CPU 소형 스모크 (--tiny --cpu)
    .venv/bin/python -u src/train_moe_tpu.py --tiny --cpu \
      --run /tmp/zz_moe_tpu_smoke --total-steps 6 --eval-every 3 --log-every 2

    # 2. Kaggle TPU v5e-8 SPMD 본 실행 (Private HF 데이터/체크포인트 자동 스트리밍·이어달리기)
    PJRT_DEVICE=TPU python -u src/train_moe_tpu.py \
      --run /tmp/run_moe_32e_tpu --copy-logs-dir /kaggle/working \
      --hf-data-repo sjmoon21/corpus-v7-20b --hf-cache-dir /tmp/corpus_v7_hf --keep-hf-shards 2 \
      --hf-sync-repo sjmoon21/moe-32e-cpt-ckpts --auto-resume-hf \
      --block-size 2048 --per-chip-bs 1 --grad-accum 16 --capacity-factor 1.25 --capacity-group-size 512 --ce-chunk-size 0 --skip-init-eval --grad-ckpt --save-dtype bf16 \
      --total-tokens 20000000000 --lr 1.5e-4 --min-lr 1.5e-5 --warmup 1000 --re-warmup 50 \
      --decay-frac 0.15 --decay-shape 1-sqrt --max-minutes 490

설계 요약:
  1. 100% 정적 셰이프 XLA 그래프: FineGrainedMoE static capacity factor(CF=1.25)로
     동적 max_c·bincount·argsort·.item() 호스트 동기화를 제거해 단 1회만 컴파일한다.
  2. TPU v5e-8 SPMD 8칩 샤딩: mesh(world, ('fsdp',)) 위에서 전문가(E=32 -> 4E/칩)·어텐션·임베딩
     파라미터와 마이크로배치를 샤딩해 칩당 HBM 사용량을 ~5~8 GB(< 16 GB)로 유지한다.
  3. CUDA <-> TPU 교차 장치 이어달리기: bf16(router/expert_bias는 fp32) latest_weights.pt(4.3 GB) +
     train_state.json(stream 커서, cum_tokens)만 동기화하고, 재개 시 --re-warmup 50으로 복귀한다.
"""
import argparse
import gc
import json
import math
import os
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_v2                                                     # noqa: E402
from model_moe import GPTv2MoE                                      # noqa: E402
from to_gguf_qwen3moe import remap_qwen3moe                         # noqa: E402
from train_moe_cpt import (                                         # noqa: E402
    ShardedBinStream,
    fixed_val_batches,
    resolve_data_sources,
    wsd_lr_mult,
)
from upcycle_moe import upcycle_state_dict                          # noqa: E402


# ── TPU XLA 호환 RoPE · SDPA · 정적 순전파 ────────────────────────────────────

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


def patch_model_for_tpu(model):
    """model_v2 전역 연산을 실수 RoPE/dtype-정렬 SDPA로 교체하고 freqs_cis를 실수 뷰로 변환한다."""
    model_v2.apply_rope = apply_rope_real
    model_v2.F = _FunctionalForTPU()
    if torch.is_complex(model.freqs_cis):
        model.freqs_cis = torch.view_as_real(model.freqs_cis).contiguous()


def _chunked_ce_and_zloss(head, hidden, targets, chunk_size, z_loss_coef=0.0,
                          do_ckpt=False, ckpt_fn=None):
    """(B, L, C) hidden에 대해 청크 단위 Cross-Entropy(+선택 z-loss)를 정확 평균으로 계산한다.

    MTP(L = T-1 = 2047)처럼 chunk_size 배수가 아닌 길이도 `reduction='sum'` 후
    전체 유효 토큰 수(targets != -100)로 나눠 전체 시퀀스 계산과 수치적으로 일치한다.
    """
    B, L, _ = hidden.shape
    valid = (targets != -100).sum().to(torch.float32).clamp_min(1.0)
    use_z = z_loss_coef > 0.0

    def _chunk_sum(h_c, t_c):
        lg = head(h_c).float()
        ce_s = F.cross_entropy(lg.reshape(-1, lg.size(-1)), t_c.reshape(-1), reduction='sum')
        if use_z:
            lz = torch.logsumexp(lg, dim=-1)
            mask = (t_c != -100).to(lz.dtype)
            z_s = ((lz ** 2) * mask).sum()
            return ce_s, z_s
        return ce_s

    if chunk_size <= 0 or chunk_size >= L:
        if use_z:
            ce_tot, z_tot = _chunk_sum(hidden, targets)
            return ce_tot / valid, z_tot / valid
        lg = head(hidden).float()
        return F.cross_entropy(lg.reshape(-1, lg.size(-1)), targets.reshape(-1))

    ce_tot = None
    z_tot = None
    for s in range(0, L, chunk_size):
        e = min(s + chunk_size, L)
        h_c = hidden[:, s:e, :]
        t_c = targets[:, s:e]
        if do_ckpt and ckpt_fn is not None:
            res = ckpt_fn(_chunk_sum, h_c, t_c, use_reentrant=True)
        else:
            res = _chunk_sum(h_c, t_c)
        if use_z:
            cs, zs = res
            ce_tot = cs if ce_tot is None else (ce_tot + cs)
            z_tot = zs if z_tot is None else (z_tot + zs)
        else:
            ce_tot = res if ce_tot is None else (ce_tot + res)
    if use_z:
        return ce_tot / valid, z_tot / valid
    return ce_tot / valid


def forward_moe_tpu(model, idx, targets=None, use_ckpt=False, ckpt_fn=None, ce_chunk_size=0):
    """XLA-안전 GPTv2MoE 순전파 (그래프 내부 .item()/float() 호출 0회, 청크 CE + reentrant grad_ckpt)."""
    B, T = idx.shape
    x = model.tok_emb(idx)
    f = model.freqs_cis[:T]
    do_ckpt = bool(use_ckpt and torch.is_grad_enabled() and ckpt_fn is not None)

    rz_list = []
    aux_list = []
    for blk in model.blocks:
        if do_ckpt:
            def _run_blk(a, b, _blk=blk):
                xo = _blk(a, b)
                return xo, _blk.ffn.last_z_loss, _blk.ffn.last_aux_loss
            x, rz_t, aux_t = ckpt_fn(_run_blk, x, f, use_reentrant=True)
        else:
            x = blk(x, f)
            rz_t = blk.ffn.last_z_loss
            aux_t = blk.ffn.last_aux_loss
        rz_list.append(rz_t)
        aux_list.append(aux_t)

    h_out = model.norm_f(x)
    if targets is None:
        return model.head(h_out), None

    use_z = model.training and model.z_loss > 0
    if use_z:
        ce, z_loss_mean = _chunked_ce_and_zloss(
            model.head, h_out, targets, ce_chunk_size,
            z_loss_coef=model.z_loss, do_ckpt=do_ckpt, ckpt_fn=ckpt_fn,
        )
    else:
        ce = _chunked_ce_and_zloss(
            model.head, h_out, targets, ce_chunk_size,
            z_loss_coef=0.0, do_ckpt=do_ckpt, ckpt_fn=ckpt_fn,
        )
        z_loss_mean = None

    loss = ce
    zero = ce.detach() * 0.0
    mtp_t = zero

    if model.training and model.mtp is not None and model.mtp_weight > 0 and T > 1:
        next_ids = torch.where(targets[:, :-1] >= 0, targets[:, :-1], idx[:, 1:])
        z = model.mtp.proj(torch.cat([
            model.mtp.norm_h(x[:, :-1, :]),
            model.mtp.norm_e(model.tok_emb(next_ids)),
        ], dim=-1))
        if do_ckpt:
            z = ckpt_fn(lambda a, b, _m=model.mtp.block: _m(a, b), z, f[:T - 1], use_reentrant=True)
        else:
            z = model.mtp.block(z, f[:T - 1])
        mtp_h = model.mtp.norm_out(z)
        mtp_loss = _chunked_ce_and_zloss(
            model.head, mtp_h, targets[:, 1:], ce_chunk_size,
            z_loss_coef=0.0, do_ckpt=do_ckpt, ckpt_fn=ckpt_fn,
        )
        loss = loss + model.mtp_weight * mtp_loss
        mtp_t = mtp_loss.detach()

    rz_mean = torch.stack(rz_list).float().mean() if rz_list else zero
    aux_sum = torch.stack(aux_list).float().sum() if aux_list else zero
    aux_mean = aux_sum / max(len(model.blocks), 1)

    if model.training:
        if z_loss_mean is not None:
            loss = loss + model.z_loss * z_loss_mean
        if model.router_z_loss_coef > 0:
            loss = loss + model.router_z_loss_coef * rz_mean
        if model.aux_loss_coef > 0:
            loss = loss + model.aux_loss_coef * aux_sum

    stats = {
        'ce': ce.detach(),
        'mtp': mtp_t,
        'aux': aux_mean.detach(),
        'rz': rz_mean.detach(),
    }
    return loss, stats


def _param_sharding_spec(p, world):
    """SPMD 메시('fsdp',)에 대한 파라미터·옵티마이저 상태의 샤딩 스펙을 반환한다."""
    if p.ndim == 3 and p.shape[0] % world == 0:
        return ('fsdp', None, None)
    if p.ndim == 2:
        if p.shape[0] % world == 0:
            return ('fsdp', None)
        if p.shape[1] % world == 0:
            return (None, 'fsdp')
    return None


def shard_model_spmd(model, xs, mesh, world):
    """8칩 TPU v5e FSDP 메시('fsdp',) 위로 3D 전문가·2D 가중치를 균등 샤딩한다."""
    n_sharded = 0
    for _, p in model.named_parameters():
        spec = _param_sharding_spec(p, world)
        if spec is not None:
            xs.mark_sharding(p, mesh, spec)
            n_sharded += 1
    return n_sharded


def move_and_shard_model_spmd(model, device, xs, mesh, world, xla_sync=None):
    """모델을 모듈·블록 단위로 device에 올리고 즉시 SPMD 샤딩해 복제 피크(8.62 GB)를 없앤다."""
    if xs is None:
        model.to(device)
        return 0

    seen_ids = set()
    n_sharded = 0
    tied = (
        getattr(model, 'head', None) is not None
        and getattr(model, 'tok_emb', None) is not None
        and model.head.weight is model.tok_emb.weight
    )

    def _place_module(mod):
        nonlocal n_sharded
        mod.to(device)
        for _, p in mod.named_parameters():
            pid = id(p)
            if pid in seen_ids:
                continue
            seen_ids.add(pid)
            spec = _param_sharding_spec(p, world)
            if spec is not None:
                xs.mark_sharding(p, mesh, spec)
                n_sharded += 1
        if xla_sync is not None:
            xla_sync()

    for attr in ('tok_emb', 'norm_f', 'head', 'mtp'):
        if attr == 'head' and tied:
            continue
        sub = getattr(model, attr, None)
        if sub is not None:
            _place_module(sub)
    if tied:
        model.head.weight = model.tok_emb.weight
    for blk in model.blocks:
        _place_module(blk)

    # 샤딩 완료된 파라미터 재순회를 피하기 위해 최상위 비파라미터 버퍼(freqs_cis 등)만 device로 이동
    for name, buf in list(model.named_buffers(recurse=False)):
        if buf is not None and buf.device != device:
            model.register_buffer(
                name, buf.to(device), persistent=(name not in model._non_persistent_buffers_set),
            )
    assert all(p.device == device for p in model.parameters()), (
        '일부 파라미터가 device로 이동되지 않았습니다'
    )
    if xla_sync is not None:
        xla_sync()
    return n_sharded


def init_and_shard_adamw_spmd(opt, xs, mesh, world):
    """AdamW 상태(exp_avg, exp_avg_sq)를 사전 할당해 파라미터와 동일한 SPMD 샤딩을 적용한다."""
    n_opt_sharded = 0
    for pg in opt.param_groups:
        for p in pg['params']:
            if not p.requires_grad:
                continue
            st = opt.state[p]
            if len(st) == 0:
                # non-capturable AdamW의 step 스칼라는 CPU에 두어야 XLA 호스트 동기화가 없다
                st['step'] = torch.tensor(0.0, dtype=torch.float32, device='cpu')
                st['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                st['exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)
            if xs is not None:
                spec = _param_sharding_spec(p, world)
                if spec is not None:
                    xs.mark_sharding(st['exp_avg'], mesh, spec)
                    xs.mark_sharding(st['exp_avg_sq'], mesh, spec)
                    n_opt_sharded += 2
    return n_opt_sharded


def init_and_shard_grads_spmd(model, xs, mesh, world):
    """p.grad를 사전 할당해 파라미터와 동일한 SPMD 샤딩을 적용한다 (단일 XLA 그래프 유지)."""
    n_grad_sharded = 0
    for p in model.parameters():
        if not p.requires_grad:
            continue
        p.grad = torch.zeros_like(p)
        if xs is not None:
            spec = _param_sharding_spec(p, world)
            if spec is not None:
                xs.mark_sharding(p.grad, mesh, spec)
                n_grad_sharded += 1
    return n_grad_sharded


def zero_grads_spmd(model):
    """p.grad를 mul_(0.0)으로 제자리 초기화해 XLA GSPMD 샤딩 애노테이션을 보존한다."""
    for p in model.parameters():
        if p.grad is not None:
            p.grad.mul_(0.0)


def export_model_weights_tpu(model, save_dtype, xm=None, xla_sync=None):
    """XLA/CPU 가중치를 CPU bf16/fp32로 추출한다 (router.weight·expert_bias는 fp32 고정)."""
    if xla_sync is not None:
        xla_sync()
    elif xm is not None:
        xm.mark_step()
    out = {}
    for k, v in model.state_dict().items():
        t = v.detach().cpu()
        if k == 'freqs_cis':
            out[k] = torch.view_as_complex(t.float().contiguous()) if not torch.is_complex(t) else t
        elif (save_dtype == 'bf16' and t.is_floating_point()
              and not (k.endswith('router.weight') or k.endswith('expert_bias'))):
            out[k] = t.bfloat16()
        else:
            out[k] = t
    return out


# ── --tiny 용 합성 데이터 생성 ────────────────────────────────────────────────

def prepare_tiny_data(run_dir, block_size, vocab_size=256):
    tdir = os.path.join(run_dir, '_tiny_data')
    os.makedirs(tdir, exist_ok=True)
    sp = os.path.join(tdir, 'split.json')
    if os.path.exists(sp):
        return tdir
    rng = np.random.default_rng(1234)
    n_tok = max(8192, block_size * 128)
    tr0 = rng.integers(0, vocab_size, size=n_tok, dtype=np.uint16)
    tr1 = rng.integers(0, vocab_size, size=n_tok, dtype=np.uint16)
    va = rng.integers(0, vocab_size, size=max(4096, block_size * 32), dtype=np.uint16)
    tr0.tofile(os.path.join(tdir, 'shard_00.bin'))
    tr1.tofile(os.path.join(tdir, 'shard_01.bin'))
    va.tofile(os.path.join(tdir, 'val_v7.bin'))
    with open(sp, 'w', encoding='utf-8') as f:
        json.dump({
            'vocab_size': vocab_size,
            'format': 'sharded-bin-uint16',
            'n_shards': 2,
            'shards': ['shard_00.bin', 'shard_01.bin'],
            'val_file': 'val_v7.bin',
        }, f, indent=2)
    return tdir


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True, help='실행 디렉토리 (예: /tmp/run_moe_32e_tpu)')
    p.add_argument('--init-dense', default='', help='base_400M 체크포인트 (메모리 내 업사이클링)')
    p.add_argument('--init-moe', default='', help='기존 MoE 가중치 체크포인트')
    p.add_argument('--resume', action='store_true', help='<run>/latest_weights.pt에서 재개')
    p.add_argument('--auto-resume-hf', action='store_true', help='HF sync repo의 latest_weights.pt 존재 시 자동 재개')
    p.add_argument('--resume-cursor', default='', help="'auto' 또는 train_state.json 경로")
    p.add_argument('--re-warmup', type=int, default=50, help='교차 장치 가중치 재개 시 선형 재워밍업 스텝 수')
    p.add_argument('--drop-mtp', action='store_true')

    # 아키텍처 (400M -> 32E 확정 레시피 기본값)
    p.add_argument('--n-experts', type=int, default=32)
    p.add_argument('--top-k', type=int, default=4)
    p.add_argument('--h-exp', type=int, default=768)
    p.add_argument('--w-down-scale', type=float, default=4.0)
    p.add_argument('--pad-noise', type=float, default=1e-3)
    p.add_argument('--core-noise', type=float, default=0.0)
    p.add_argument('--router-std', type=float, default=0.01)
    p.add_argument('--use-mtp', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--mtp-weight', type=float, default=0.1)
    p.add_argument('--aux-coef', type=float, default=0.02)
    p.add_argument('--router-z-coef', type=float, default=1e-3)
    p.add_argument('--bias-gamma', type=float, default=1e-3)
    p.add_argument('--capacity-factor', type=float, default=1.25)
    p.add_argument('--capacity-group-size', type=int, default=512)
    p.add_argument('--ce-chunk-size', type=int, default=0,
                   help='청크 단위 체크포인트 CE 길이 (0=비활성화/기본, >0이면 청크 체크포인트)')
    p.add_argument('--z-loss', type=float, default=0.0)
    p.add_argument('--dropout', type=float, default=0.0)

    # 데이터
    p.add_argument('--data', default='')
    p.add_argument('--val-v6', default='')
    p.add_argument('--hf-data-repo', default='')
    p.add_argument('--hf-cache-dir', default='/tmp/corpus_v7_hf')
    p.add_argument('--keep-hf-shards', type=int, default=2)
    p.add_argument('--preload-ram', action='store_true')
    p.add_argument('--eval-windows', type=int, default=16)

    # 학습 & WSD 스케줄
    p.add_argument('--block-size', type=int, default=2048)
    p.add_argument('--per-chip-bs', type=int, default=1)
    p.add_argument('--grad-accum', type=int, default=16)
    p.add_argument('--total-steps', type=int, default=0)
    p.add_argument('--total-tokens', type=int, default=20_000_000_000)
    p.add_argument('--warmup', type=int, default=1000)
    p.add_argument('--decay-frac', type=float, default=0.15)
    p.add_argument('--decay-steps', type=int, default=-1)
    p.add_argument('--decay-shape', choices=('1-sqrt', 'linear', 'cosine'), default='1-sqrt')
    p.add_argument('--decay-only', action='store_true')
    p.add_argument('--lr', type=float, default=1.5e-4)
    p.add_argument('--min-lr', type=float, default=1.5e-5)

    # TPU / 저장 / 동기화 / 테스트
    p.add_argument('--save-dtype', choices=('bf16', 'fp32'), default='bf16')
    p.add_argument('--grad-ckpt', action='store_true')
    p.add_argument('--log-every', type=int, default=10)
    p.add_argument('--eval-every', type=int, default=250)
    p.add_argument('--snap-tokens', type=float, default=2.5e9)
    p.add_argument('--sync-every-minutes', type=float, default=90.0)
    p.add_argument('--max-minutes', type=float, default=490.0)
    p.add_argument('--probe-steps', type=int, default=0, help='>0이면 세션 N스텝 후 조기 종료 (벤치/검증용)')
    p.add_argument('--skip-init-eval', action='store_true', help='Step 0 별도 eval 컴파일 생략 (첫 스텝 컴파일 1회 집중)')
    p.add_argument('--hf-sync-repo', default='')
    p.add_argument('--copy-logs-dir', default='', help='로그·metrics.jsonl·train_state.json 사본 저장 폴더')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--cpu', action='store_true')
    p.add_argument('--cpu-world', type=int, default=1)
    p.add_argument('--tiny', action='store_true', help='CPU 스모크용 소형 합성 모델·데이터')
    return p.parse_args()


def _try_hf_download(repo_id, filename, repo_type, local_dir):
    from huggingface_hub import hf_hub_download
    tok = os.environ.get('HF_TOKEN') or None
    return hf_hub_download(
        repo_id=repo_id, filename=filename, repo_type=repo_type,
        local_dir=local_dir, token=tok,
    )


def main():
    args = parse_args()
    os.makedirs(args.run, exist_ok=True)
    log_path = os.path.join(args.run, 'train.log')
    metrics_path = os.path.join(args.run, 'metrics.jsonl')
    state_json_path = os.path.join(args.run, 'train_state.json')
    latest_path = os.path.join(args.run, 'latest_weights.pt')
    logf = open(log_path, 'a', encoding='utf-8')

    def sync_logs_dir():
        if not args.copy_logs_dir:
            return
        os.makedirs(args.copy_logs_dir, exist_ok=True)
        for p in (log_path, metrics_path, state_json_path):
            if os.path.exists(p):
                try:
                    shutil.copy2(p, os.path.join(args.copy_logs_dir, os.path.basename(p)))
                except OSError:
                    pass

    def say(*parts):
        msg = ' '.join(str(p) for p in parts)
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    if args.tiny:
        if args.block_size == 2048:
            args.block_size = 64
        if args.per_chip_bs == 2:
            args.per_chip_bs = 2
        if args.grad_accum == 8:
            args.grad_accum = 2
        if args.n_experts == 32:
            args.n_experts = 8
        if args.top_k == 4:
            args.top_k = 2
        if args.h_exp == 768:
            args.h_exp = 128
        if args.eval_windows == 16:
            args.eval_windows = 4
        if args.snap_tokens == 2.5e9:
            args.snap_tokens = 0

    if args.cpu:
        xm = met = xs = mesh = None
        xla_sync = None
        device, world = torch.device('cpu'), args.cpu_world
    else:
        import torch_xla
        import torch_xla.core.xla_model as xm
        import torch_xla.debug.metrics as met
        import torch_xla.distributed.spmd as xs
        import torch_xla.runtime as xr
        xr.use_spmd()
        world = xr.global_runtime_device_count()
        mesh = xs.Mesh(np.arange(world), (world,), ('fsdp',))
        device = torch_xla.device() if hasattr(torch_xla, 'device') else xm.xla_device()
        xla_sync = getattr(torch_xla, 'sync', xm.mark_step)

    ckpt_fn = None
    if args.grad_ckpt:
        try:
            from torch_xla.utils.checkpoint import checkpoint as ckpt_fn
        except ImportError:
            from torch.utils.checkpoint import checkpoint as ckpt_fn

    torch.manual_seed(args.seed)

    # ── 1. 모델 초기화 / HF 자동 재개 / 교차 장치 재개 ──────────────────────
    init_moe_meta = {}
    resuming_weights = False
    hf_dl_dir = os.path.join(args.hf_cache_dir, '_ckpts')
    downloaded_tmp_ckpt = ''
    downloaded_tmp_dense = ''

    resolved_init_moe = args.init_moe
    if not resolved_init_moe and args.resume and os.path.exists(latest_path):
        resolved_init_moe = latest_path
        resuming_weights = True
    elif not resolved_init_moe and args.auto_resume_hf and args.hf_sync_repo:
        try:
            os.makedirs(hf_dl_dir, exist_ok=True)
            resolved_init_moe = _try_hf_download(
                args.hf_sync_repo, 'latest_weights.pt', 'model', hf_dl_dir,
            )
            downloaded_tmp_ckpt = resolved_init_moe
            resuming_weights = True
            say(f'[auto-resume-hf] {args.hf_sync_repo}/latest_weights.pt 다운로드 완료')
            if not args.resume_cursor:
                args.resume_cursor = 'auto'
        except Exception as e:
            say(f'[auto-resume-hf] 원격 체크포인트 없음 또는 미확인({e}) -> 신규 초기화 진행')

    if resolved_init_moe:
        m_ck = torch.load(resolved_init_moe, map_location='cpu', weights_only=False)
        cfg = dict(m_ck['cfg'])
        if args.drop_mtp:
            cfg['use_mtp'] = False
            cfg['mtp_weight'] = 0.0
        elif args.use_mtp and not cfg.get('use_mtp'):
            cfg['use_mtp'] = True
            cfg['mtp_weight'] = args.mtp_weight
        if args.block_size > cfg['block_size']:
            cfg['block_size'] = args.block_size
        init_moe_meta = {
            k: m_ck.get(k) for k in ('stream', 'cum_tokens', 'iter', 'step', 'best_val', 'next_snap_tok')
        }
        model = GPTv2MoE(cfg, drop=args.dropout, init_weights=True)
        sd_in = {
            k: (v.float() if v.is_floating_point() else v)
            for k, v in m_ck['model'].items()
            if not (args.drop_mtp and k.startswith('mtp.'))
        }
        res = model.load_state_dict(sd_in, strict=not args.drop_mtp)
        assert not res.unexpected_keys, res
        base_meta = {k: m_ck.get(k) for k in ('tokenizer', 'special', 'chars_per_token', 'source_ckpt')}
        del m_ck, sd_in
        gc.collect()
        if downloaded_tmp_ckpt and os.path.exists(downloaded_tmp_ckpt):
            try:
                os.remove(downloaded_tmp_ckpt)
                say(f'[hf-cleanup] 임시 체크포인트 삭제: {downloaded_tmp_ckpt}')
            except OSError as e:
                say(f'[경고] 임시 체크포인트 삭제 실패({downloaded_tmp_ckpt}): {e}')
        if args.resume_cursor or resuming_weights:
            resuming_weights = True
        say(f'[init-moe] {resolved_init_moe} 로드 완료 (decay_only={args.decay_only})')
    else:
        resolved_dense = args.init_dense
        if not resolved_dense and args.hf_data_repo and not args.tiny:
            os.makedirs(hf_dl_dir, exist_ok=True)
            resolved_dense = _try_hf_download(
                args.hf_data_repo, 'base_400M/best.pt', 'dataset', hf_dl_dir,
            )
            downloaded_tmp_dense = resolved_dense
            say(f'[hf-init-dense] {args.hf_data_repo}/base_400M/best.pt 다운로드 완료')

        if resolved_dense:
            d_ck = torch.load(resolved_dense, map_location='cpu', weights_only=False)
            d_sd, d_cfg = d_ck['model'], d_ck['cfg']
            base_meta = {
                'tokenizer': d_ck.get('tokenizer'),
                'special': d_ck.get('special'),
                'chars_per_token': d_ck.get('chars_per_token'),
                'source_ckpt': resolved_dense,
            }
            del d_ck
        elif args.tiny:
            from model_v2 import GPTv2
            d_cfg = dict(
                arch='v2', n_layer=4, n_embd=64, n_head=4, n_kv_head=4,
                block_size=args.block_size, vocab_size=256, qk_norm=True, tie_emb=False,
            )
            d_sd = GPTv2(d_cfg, drop=0.0).state_dict()
            base_meta = {}
        else:
            raise ValueError('--init-dense, --init-moe, --hf-data-repo, 또는 --tiny 중 하나가 필요합니다')

        moe_sd, cfg = upcycle_state_dict(
            d_sd, d_cfg,
            n_experts=args.n_experts, top_k=args.top_k, h_exp=args.h_exp,
            w_down_scale=args.w_down_scale, pad_noise=args.pad_noise,
            core_noise=args.core_noise, router_std=args.router_std, seed=args.seed,
            use_mtp=args.use_mtp, mtp_weight=args.mtp_weight if args.use_mtp else 0.0,
            aux_loss_coef=args.aux_coef, router_z_loss_coef=args.router_z_coef,
        )
        del d_sd
        gc.collect()
        if downloaded_tmp_dense and os.path.exists(downloaded_tmp_dense):
            try:
                os.remove(downloaded_tmp_dense)
                say(f'[hf-cleanup] 임시 dense 체크포인트 삭제: {downloaded_tmp_dense}')
            except OSError as e:
                say(f'[경고] 임시 dense 체크포인트 삭제 실패({downloaded_tmp_dense}): {e}')
        if args.block_size > cfg['block_size']:
            cfg['block_size'] = args.block_size
        model = GPTv2MoE(cfg, drop=args.dropout, init_weights=True)
        res = model.load_state_dict(moe_sd, strict=False)
        assert not res.unexpected_keys and all(k.startswith('mtp.') for k in res.missing_keys), res
        del moe_sd
        gc.collect()
        say(f'[init-dense] -> {cfg["n_experts"]}E top-{cfg["top_k"]} (h={cfg["expert_hidden"]}) 업사이클 완료')

    def mem_str():
        if xm is None:
            return ''
        try:
            m = xm.get_memory_info(device)
            return f' HBM={m.get("bytes_used", 0)/1e9:.1f}/{m.get("bytes_limit", 0)/1e9:.1f}G(pk {m.get("peak_bytes_used", 0)/1e9:.1f}G)'
        except Exception:
            return ''

    def host_mem_str():
        if not os.path.exists('/proc/meminfo'):
            return ''
        try:
            info = {}
            with open('/proc/meminfo', encoding='utf-8') as mf:
                for line in mf:
                    parts = line.split(':')
                    if len(parts) == 2:
                        val = parts[1].strip().split()
                        if val:
                            info[parts[0].strip()] = int(val[0])
            total_kb = info.get('MemTotal', 0)
            avail_kb = info.get('MemAvailable', 0)
            if total_kb > 0:
                return f' RAM_avail={avail_kb/1048576:.1f}/{total_kb/1048576:.1f}G'
        except Exception:
            pass
        return ''

    model.z_loss = float(args.z_loss)
    model.set_static_capacity(True, args.capacity_factor, args.capacity_group_size)
    patch_model_for_tpu(model)
    n_sharded = move_and_shard_model_spmd(model, device, xs, mesh, world, xla_sync=xla_sync)
    if xm is not None:
        say(f'[hbm-init] after_model_shard{mem_str()}{host_mem_str()}')

    pb = model.param_breakdown()

    # ── 2. 데이터 스트림 & 검증 배치 ────────────────────────────────────────
    data_arg = args.data
    if args.tiny and not data_arg and not args.hf_data_repo:
        data_arg = prepare_tiny_data(args.run, args.block_size, vocab_size=cfg['vocab_size'])

    data_spec = resolve_data_sources(data_arg, args.hf_data_repo, args.hf_cache_dir)

    # 재개 커서를 스트림 생성 전에 먼저 해석해 미사용 shard 0 선다운로드를 막는다
    cur_meta = {}
    has_resume_meta = bool(resolved_init_moe and (args.resume_cursor or resuming_weights))
    if has_resume_meta:
        cur_meta = init_moe_meta
        if args.resume_cursor and args.resume_cursor != 'auto' and os.path.exists(args.resume_cursor):
            with open(args.resume_cursor, encoding='utf-8') as cf:
                cur_meta = json.load(cf)
        elif not cur_meta.get('stream') and args.auto_resume_hf and args.hf_sync_repo:
            try:
                js_p = _try_hf_download(args.hf_sync_repo, 'train_state.json', 'model', hf_dl_dir)
                with open(js_p, encoding='utf-8') as cf:
                    cur_meta = json.load(cf)
            except Exception:
                pass

    stream = ShardedBinStream(
        data_spec, args.block_size, seed=args.seed,
        preload_ram=args.preload_ram, keep_hf_shards=args.keep_hf_shards,
        init_state=cur_meta.get('stream') if has_resume_meta else None,
    )

    B_micro = world * args.per_chip_bs
    val_v7 = fixed_val_batches(data_spec['val_path'], args.block_size, B_micro, args.eval_windows, seed=777001)
    val_v6_path = args.val_v6
    if not val_v6_path and args.hf_data_repo and not args.tiny:
        try:
            val_v6_path = _try_hf_download(
                args.hf_data_repo, 'val_v6/tokens_val.bin', 'dataset', args.hf_cache_dir,
            )
        except Exception:
            val_v6_path = ''
    val_v6 = fixed_val_batches(val_v6_path, args.block_size, B_micro, args.eval_windows, seed=777002)

    tok_per_step = B_micro * args.grad_accum * args.block_size
    total_steps = args.total_steps if args.total_steps > 0 else max(1, args.total_tokens // tok_per_step)
    if args.decay_only:
        decay_steps = total_steps
        decay_start = 0
        bias_cd_start = 0
    else:
        decay_steps = min(total_steps, args.decay_steps) if args.decay_steps >= 0 else int(round(total_steps * args.decay_frac))
        decay_start = max(args.warmup, total_steps - decay_steps) if decay_steps > 0 else total_steps
        bias_cd_start = decay_start

    # 커서 & 누적 토큰 복원
    start_step = 0
    cum_tokens = 0
    best_val = float('inf')
    next_snap_tok = args.snap_tokens if args.snap_tokens > 0 else float('inf')

    if has_resume_meta:
        if not args.decay_only and cur_meta.get('cum_tokens') is not None:
            cum_tokens = int(cur_meta['cum_tokens'])
            start_step = min(total_steps, cum_tokens // tok_per_step)
            if cur_meta.get('best_val') is not None and not math.isnan(float(cur_meta['best_val'])):
                best_val = float(cur_meta['best_val'])
            if cur_meta.get('next_snap_tok') is not None:
                next_snap_tok = float(cur_meta['next_snap_tok'])
            while args.snap_tokens > 0 and next_snap_tok <= cum_tokens:
                next_snap_tok += args.snap_tokens
        say(f'[resume-cursor] stream={stream.state_dict()} cum_tokens={cum_tokens:,} '
            f'start_step={start_step}/{total_steps} re_warmup={args.re_warmup}')

    # ── 3. Optimizer & XLA 헬퍼 ───────────────────────────────────────────────
    decay_p, nodecay_p = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2 and 'tok_emb' not in n and 'head' not in n:
            decay_p.append(p)
        else:
            nodecay_p.append(p)
    opt = torch.optim.AdamW(
        [{'params': decay_p, 'weight_decay': 0.1}, {'params': nodecay_p, 'weight_decay': 0.0}],
        lr=args.lr, betas=(0.9, 0.95), foreach=False,
    )
    n_opt_sharded = init_and_shard_adamw_spmd(opt, xs, mesh, world)
    if xla_sync is not None:
        xla_sync()
    if xm is not None:
        say(f'[hbm-init] after_opt_shard{mem_str()}{host_mem_str()}')

    dev_type = 'cpu' if args.cpu else 'xla'
    compiles = (lambda: (met.metric_data('CompileTime') or [0])[0]) if met is not None else (lambda: 0)

    def put_batch(xb_c, yb_c):
        xb = xb_c.to(device)
        yb = yb_c.to(device)
        if xs is not None:
            xs.mark_sharding(xb, mesh, ('fsdp', None))
            xs.mark_sharding(yb, mesh, ('fsdp', None))
        return xb, yb

    def eval_set(batches_list):
        if not batches_list:
            return float('nan')
        model.eval()
        tot = torch.zeros((), device=device)
        with torch.no_grad():
            for xb_c, yb_c in batches_list:
                xb, yb = put_batch(xb_c, yb_c)
                with torch.autocast(dev_type, dtype=torch.bfloat16):
                    _, st = forward_moe_tpu(model, xb, yb, use_ckpt=False, ce_chunk_size=args.ce_chunk_size)
                tot = tot + st['ce']
                if xla_sync is not None:
                    xla_sync()
        model.train()
        return float(tot.item()) / len(batches_list)

    def write_train_state(step_now, tok_now, val_v7_loss=None, val_v6_loss=None):
        def _fin(v):
            if v is None:
                return None
            fv = float(v)
            return fv if math.isfinite(fv) else None

        st_payload = {
            'step': int(step_now),
            'cum_tokens': int(tok_now),
            'best_val': _fin(best_val),
            'next_snap_tok': _fin(next_snap_tok),
            'stream': stream.state_dict(),
            'last_val_v7': _fin(val_v7_loss),
            'last_val_v6': _fin(val_v6_loss),
            'source_device': 'cpu' if args.cpu else f'tpu-v5e-{world}',
            'updated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        }
        tmp_j = state_json_path + '.tmp'
        with open(tmp_j, 'w', encoding='utf-8') as jf:
            json.dump(st_payload, jf, indent=2, allow_nan=False)
        os.replace(tmp_j, state_json_path)
        return state_json_path

    def upload_hf(local_p, rfilename):
        if not args.hf_sync_repo:
            return False
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=os.environ.get('HF_TOKEN') or None)
            api.upload_file(path_or_fileobj=local_p, path_in_repo=rfilename,
                            repo_id=args.hf_sync_repo, repo_type='model')
            return True
        except Exception as e:
            say(f'  [경고] HF 업로드 건너뜀({rfilename}): {e}')
            return False

    def save_weights_ckpt(fname, step_now, tok_now, val_v7_loss, val_v6_loss):
        path = os.path.join(args.run, fname)
        tmp = path + '.tmp'
        sd_cpu = export_model_weights_tpu(model, args.save_dtype, xm=xm, xla_sync=xla_sync)
        payload = {
            **base_meta,
            'cfg': dict(model.cfg),
            'model': sd_cpu,
            'iter': step_now,
            'cum_tokens': tok_now,
            'best_val': best_val,
            'next_snap_tok': next_snap_tok,
            'stream': stream.state_dict(),
            'source_device': 'cpu' if args.cpu else f'tpu-v5e-{world}',
            'updated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            'val': val_v7_loss,
            'vals': {'v7': val_v7_loss, 'v6': val_v6_loss},
        }
        torch.save(payload, tmp)
        os.replace(tmp, path)
        sync_state = fname in ('latest_weights.pt', 'final.pt')
        if sync_state:
            write_train_state(step_now, tok_now, val_v7_loss, val_v6_loss)
        say(f'  저장: {path} (step {step_now}, {tok_now/1e9:.3f}B tok, {os.path.getsize(path)/1e6:.1f} MB)')
        uploaded = upload_hf(path, fname)
        if fname == 'latest_weights.pt' and args.hf_sync_repo:
            if uploaded:
                state_ok = upload_hf(state_json_path, 'train_state.json')
                if not state_ok:
                    say(f'  [경고] {fname} 업로드 성공했으나 train_state.json 업로드 실패 — 원격 커서가 구버전일 수 있음')
            else:
                say(f'  [경고] {fname} 업로드 실패로 원격 train_state.json 업로드 생략 (커서 불일치 방지)')
        if args.hf_sync_repo and uploaded and fname not in ('latest_weights.pt', 'final.pt'):
            os.remove(path)
            say(f'  로컬 스냅샷 정리(HF 업로드 확인): {path}')
        sync_logs_dir()
        return sd_cpu

    say(f'# {time.strftime("%Y-%m-%d %H:%M")} | {args.run} | dev={dev_type}×{world} (sharded={n_sharded}, opt_sharded={n_opt_sharded}) | '
        f'train={pb["total_params"]/1e6:.2f}M infer={pb["infer_total_params"]/1e6:.2f}M active={pb["active_params"]/1e6:.2f}M | '
        f'{B_micro}×{args.grad_accum}×T{args.block_size}={tok_per_step:,} tok/st | steps={start_step}->{total_steps} | '
        f'CF={args.capacity_factor} S={args.capacity_group_size} ce_chunk={args.ce_chunk_size} WSD warmup={args.warmup} decay@{decay_start} ({args.decay_shape})')
    sync_logs_dir()

    # ── 4. 학습 루프 ──────────────────────────────────────────────────────────
    t0 = t_win = t_sync = time.time()
    last_v7 = best_val
    last_v6 = float('nan')
    if start_step == 0 and not args.skip_init_eval and args.probe_steps == 0:
        last_v7 = eval_set(val_v7)
        last_v6 = eval_set(val_v6)
        best_val = last_v7 if not math.isnan(last_v7) else best_val
        say(f'EVAL step {0:6d} (  0.000B) | val_v7={last_v7:.4f} | val_v6={last_v6:.4f}')
        sync_logs_dir()

    model.train()
    ce_acc = []
    mtp_acc = []
    saved_stable = (start_step >= decay_start)
    best_ckpt_saved = (
        os.path.exists(os.path.join(args.run, 'best.pt'))
        or (resuming_weights and math.isfinite(best_val))
    )
    re_warmup_steps = args.re_warmup if resuming_weights else 0
    session_steps = 0
    last_drop_frac = 0.0

    for step in range(start_step, total_steps):
        mult = wsd_lr_mult(step, total_steps, args.warmup, decay_start, args.decay_shape, args.decay_only)
        lr_now = args.min_lr + (args.lr - args.min_lr) * mult
        if re_warmup_steps > 0 and session_steps < re_warmup_steps:
            lr_now *= (session_steps + 1) / float(re_warmup_steps)
        for pg in opt.param_groups:
            pg['lr'] = lr_now

        opt.zero_grad(set_to_none=True)
        mb_ce = []
        mb_mtp = []
        t_step0 = time.time() if step == start_step else 0.0

        for mb_idx in range(args.grad_accum):
            xb_c, yb_c = stream.next_batch(B_micro)
            xb, yb = put_batch(xb_c, yb_c)
            with torch.autocast(dev_type, dtype=torch.bfloat16):
                loss, st = forward_moe_tpu(
                    model, xb, yb, use_ckpt=args.grad_ckpt, ckpt_fn=ckpt_fn,
                    ce_chunk_size=args.ce_chunk_size,
                )
            (loss / args.grad_accum).backward()
            mb_ce.append(st['ce'])
            mb_mtp.append(st['mtp'])
            if xla_sync is not None and args.grad_accum > 1:
                xla_sync()
            if step == start_step and mb_idx in (0, 1, args.grad_accum - 1):
                say(f'[step0] mb={mb_idx}/{args.grad_accum - 1} done ({time.time() - t_step0:.1f}s){mem_str()}{host_mem_str()}')
                if mb_idx in (0, 1):
                    sync_logs_dir()

        step_ce = torch.stack(mb_ce).mean()
        step_mtp = torch.stack(mb_mtp).mean()

        # XLA에서 foreach=True는 임시 텐서/그래프 폭발을 유발할 수 있어 foreach=False로 고정
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
        if xla_sync is not None:
            xla_sync()
        if step == start_step:
            say(f'[step0] clip done ({time.time() - t_step0:.1f}s){mem_str()}{host_mem_str()}')
        opt.step()

        # Aux-Loss-Free 동적 바이어스 갱신 / Decay 구간 b -> 0 선형 Cooldown
        if step < bias_cd_start:
            model.update_expert_biases(args.bias_gamma)
        else:
            rem = total_steps - step
            model.decay_expert_biases((rem - 1) / rem)

        opt.zero_grad(set_to_none=True)
        if xla_sync is not None:
            xla_sync()
        if step == start_step:
            say(f'[step0] opt.step done ({time.time() - t_step0:.1f}s){mem_str()}{host_mem_str()}')
            sync_logs_dir()

        ce_acc.append(step_ce)
        mtp_acc.append(step_mtp)
        cur_step = step + 1
        session_steps += 1
        cum_tokens += tok_per_step

        if (cur_step <= start_step + 2) or (cur_step % args.log_every == 0) or (cur_step == total_steps) or (args.probe_steps > 0 and session_steps == args.probe_steps):
            if xm is not None:
                xm.wait_device_ops()
            dt = max(1e-3, time.time() - t_win)
            nwin = len(ce_acc)
            mean_ce = float(torch.stack(ce_acc).float().mean().item())
            mean_mtp = float(torch.stack(mtp_acc).float().mean().item())
            ce_acc.clear()
            mtp_acc.clear()
            tps = (nwin * tok_per_step) / dt

            loads = [b.ffn.last_load.detach().cpu() for b in model.blocks if b.ffn.last_load is not None]
            drops = [float(b.ffn.last_drop_frac.detach().cpu().item()) for b in model.blocks if b.ffn.last_drop_frac is not None]
            maxb = max((float(b.ffn.expert_bias.detach().cpu().abs().max().item()) for b in model.blocks), default=0.0)
            if loads:
                stk = torch.stack(loads, dim=0)
                mm = float((stk.max(dim=-1).values / (1.0 / model.n_experts)).mean().item())
                p_l = stk.clamp_min(1e-12)
                ent = float((-(p_l * p_l.log()).sum(dim=-1) / math.log(model.n_experts)).mean().item())
                dead = int((stk == 0).sum().item())
            else:
                mm, ent, dead = 0.0, 0.0, 0
            last_drop_frac = sum(drops) / max(1, len(drops)) if drops else 0.0

            mins = (time.time() - t0) / 60.0
            eta_h = ((total_steps - cur_step) * tok_per_step / max(tps, 1.0)) / 3600.0
            mtp_s = f' mtp={mean_mtp:.4f}' if model.mtp is not None else ''
            say(f'step {cur_step:6d}/{total_steps} ({cum_tokens/1e9:6.3f}B) | ce={mean_ce:.4f}{mtp_s} '
                f'| lr={lr_now:.2e} | m/m={mm:.2f} ent={ent:.3f} dead={dead} maxb={maxb:.4f} drop={last_drop_frac:.4f} '
                f'| {tps:,.0f} tok/s cmp={compiles()}{mem_str()} | {mins:.1f}m eta={eta_h:.1f}h')
            with open(metrics_path, 'a', encoding='utf-8') as mf:
                mf.write(json.dumps({
                    'step': cur_step, 'cum_tokens': cum_tokens, 'ce_loss': round(mean_ce, 5),
                    'mtp_loss': round(mean_mtp, 5) if model.mtp is not None else None,
                    'lr': lr_now, 'm_over_m': round(mm, 3), 'ent': round(ent, 4),
                    'dead': dead, 'max_bias': round(maxb, 5), 'drop_frac': round(last_drop_frac, 5),
                    'tok_per_s': round(tps, 1), 'elapsed_min': round(mins, 2),
                }) + '\n')
            sync_logs_dir()
            t_win = time.time()

        want_stable = (not args.decay_only and not saved_stable and decay_steps > 0 and cur_step == decay_start)
        want_eval = (cur_step % args.eval_every == 0) or (cur_step == total_steps) or want_stable
        if want_eval:
            last_v7 = eval_set(val_v7)
            last_v6 = eval_set(val_v6)
            say(f'EVAL step {cur_step:6d} ({cum_tokens/1e9:6.3f}B) | val_v7={last_v7:.4f} | val_v6={last_v6:.4f}')
            sync_logs_dir()
            if want_stable:
                save_weights_ckpt('stable.pt', cur_step, cum_tokens, last_v7, last_v6)
                saved_stable = True
            if (math.isnan(best_val) or last_v7 <= best_val
                    or not best_ckpt_saved):
                best_val = last_v7 if math.isnan(best_val) else min(best_val, last_v7)
                save_weights_ckpt('best.pt', cur_step, cum_tokens, last_v7, last_v6)
                best_ckpt_saved = True

        if args.snap_tokens > 0 and cum_tokens >= next_snap_tok and cur_step < total_steps:
            save_weights_ckpt(f'snap_{cum_tokens/1e9:.2f}B.pt', cur_step, cum_tokens, last_v7, last_v6)
            while next_snap_tok <= cum_tokens:
                next_snap_tok += args.snap_tokens

        if args.probe_steps > 0 and session_steps >= args.probe_steps:
            save_weights_ckpt('latest_weights.pt', cur_step, cum_tokens, last_v7, last_v6)
            say(f'[PROBE_DONE] session_steps={session_steps} g_step={cur_step} cum_tokens={cum_tokens:,} cmp={compiles()}')
            logf.close()
            sync_logs_dir()
            return

        if args.sync_every_minutes > 0 and (time.time() - t_sync) / 60.0 >= args.sync_every_minutes and cur_step < total_steps:
            save_weights_ckpt('latest_weights.pt', cur_step, cum_tokens, last_v7, last_v6)
            t_sync = time.time()

        if args.max_minutes > 0 and (time.time() - t0) / 60.0 >= args.max_minutes and cur_step < total_steps:
            save_weights_ckpt('latest_weights.pt', cur_step, cum_tokens, last_v7, last_v6)
            say(f'[시간 한도] step {cur_step} ({cum_tokens/1e9:.3f}B tok)에서 latest_weights.pt + train_state.json 저장 후 안전 종료')
            logf.close()
            sync_logs_dir()
            return

    # ── 5. 최종 저장 & GGUF 호환 자가 검증 ───────────────────────────────────
    final_sd = save_weights_ckpt('final.pt', total_steps, cum_tokens, last_v7, last_v6)
    shutil.copy2(os.path.join(args.run, 'final.pt'), latest_path)
    latest_ok = upload_hf(latest_path, 'latest_weights.pt')
    if args.hf_sync_repo:
        if latest_ok:
            if not upload_hf(state_json_path, 'train_state.json'):
                say('  [경고] latest_weights.pt 업로드 성공했으나 train_state.json 업로드 실패 — 원격 커서가 구버전일 수 있음')
        else:
            say('  [경고] latest_weights.pt 업로드 실패로 원격 train_state.json 업로드 생략 (커서 불일치 방지)')
    max_b_end = max((float(b.ffn.expert_bias.detach().cpu().abs().max().item()) for b in model.blocks), default=0.0)
    g_sd = remap_qwen3moe(final_sd, model.cfg)
    gguf_clean = (max_b_end < 1e-4) and (not any('mtp' in k for k in g_sd))
    del final_sd, g_sd
    say(f'DONE | step={total_steps} | cum={cum_tokens/1e9:.3f}B | best_v7={best_val:.4f} | '
        f'max_bias={max_b_end:.5f} | gguf_remap_clean={gguf_clean}')
    logf.close()
    sync_logs_dir()


if __name__ == '__main__':
    main()
