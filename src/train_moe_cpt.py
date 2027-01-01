"""400M -> 32E Top-4 + MTP MoE Upcycling CPT/WSD 본 학습 스크립트 (CUDA / molab용)

    # 1. molab / RTX PRO 6000 / H100 본 학습 (base_400M에서 메모리 내 즉석 Upcycling + 20B CPT)
    .venv/bin/python -u src/train_moe_cpt.py \
      --run runs/54_moe_32e_cpt_20b \
      --init-dense runs/28_400M_pretrain/best.pt \
      --data data/cleaned/corpus_v7 --val-v6 data/cleaned/corpus_v6/tokens_val.bin \
      --n-experts 32 --top-k 4 --h-exp 768 --w-down-scale 4.0 \
      --use-mtp --mtp-weight 0.1 --aux-coef 0.02 --router-z-coef 1e-3 \
      --block-size 2048 --bs 8 --grad-accum 16 \
      --total-tokens 20000000000 --lr 1.5e-4 --min-lr 1.5e-5 \
      --warmup 1000 --decay-frac 0.15 --decay-shape 1-sqrt \
      --dtype bf16 --grouped-mm --grad-ckpt --compile

    # 2. 세션 끊김 시 이어달리기 (모델·옵티마이저·샤드 커서·RNG 완벽 복원)
    .venv/bin/python -u src/train_moe_cpt.py --run runs/54_moe_32e_cpt_20b --resume

    # 3. Stable 체크포인트(stable.pt / snap_10.0B.pt)에서 Decay + Bias Cooldown만 별도 분기
    .venv/bin/python -u src/train_moe_cpt.py \
      --run runs/54_moe_32e_cpt_10b_decay \
      --init-moe runs/54_moe_32e_cpt_20b/snap_10.0B.pt \
      --data data/cleaned/corpus_v7 --decay-only \
      --total-tokens 2000000000 --lr 1.5e-4 --min-lr 1.5e-5 --decay-shape 1-sqrt

설계 요약 (Kaggle 75M A/B 파일럿 확정 레시피 반영):
  1. α = top_k (4.0) + Global Top-4 from Step 0: 75M 파일럿에서 α=2.0 및 VG 커리큘럼을 모두 우위.
  2. 로짓 공간 Aux-Loss-Free bias (γ=1e-3) + 층 합산 aux_loss(0.02) + Decay 구간 b→0 Cooldown:
     죽은 전문가 0명(dead=0) 유지 후 GGUF(qwen3moe)와 100% 일치하는 bias=0 체크포인트 생성.
  3. MTP (+1 head, λ=0.1) 학습 전용 탑재: 평가(eval)·GGUF 변환 시 자동 분리되어 추론 비용 0%.
  4. corpus_v7(20B, 1B×20샤드) 스트리밍 + 선택적 --hf-data-repo(1샤드씩 받아 임시 디스크 <6GB 유지).
"""
import argparse
import contextlib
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
from model_moe import FineGrainedMoE, GPTv2MoE         # noqa: E402
from to_gguf_qwen3moe import remap_qwen3moe              # noqa: E402
from upcycle_moe import upcycle_state_dict               # noqa: E402


# ── 데이터 스트림 (로컬 corpus_v7 20샤드 / 단일 bin·npy / 클라우드 HF 샤드 스트리밍) ──

def _open_array(path, preload=False):
    if path.endswith('.npy'):
        return np.load(path, mmap_mode=None if preload else 'r')
    if preload:
        return np.fromfile(path, dtype=np.uint16)
    return np.memmap(path, dtype=np.uint16, mode='r')


def resolve_data_sources(data_arg, hf_repo='', hf_cache_dir=''):
    """train 샤드 목록, val_v7 경로, 선택적 HF 메타를 해석한다."""
    if hf_repo and (not data_arg or not os.path.exists(data_arg)):
        from huggingface_hub import hf_hub_download
        os.makedirs(hf_cache_dir, exist_ok=True)
        sp = hf_hub_download(repo_id=hf_repo, filename='split.json', repo_type='dataset', local_dir=hf_cache_dir)
        meta = json.load(open(sp, encoding='utf-8'))
        val_p = hf_hub_download(repo_id=hf_repo, filename=meta['val_file'], repo_type='dataset', local_dir=hf_cache_dir)
        shards = meta['shards']
        return {'mode': 'hf', 'hf_repo': hf_repo, 'hf_cache': hf_cache_dir,
                'shards': shards, 'val_path': val_p, 'meta': meta}

    if os.path.isdir(data_arg):
        sp = os.path.join(data_arg, 'split.json')
        if os.path.exists(sp):
            meta = json.load(open(sp, encoding='utf-8'))
            shards = [os.path.join(data_arg, s) for s in meta['shards']]
            val_p = os.path.join(data_arg, meta['val_file'])
            return {'mode': 'local_sharded', 'shards': shards, 'val_path': val_p, 'meta': meta}
        for name in ('tokens_train.bin', 'tokens_train.npy'):
            cand = os.path.join(data_arg, name)
            if os.path.exists(cand):
                val_cand = os.path.join(data_arg, name.replace('train', 'val'))
                return {'mode': 'single', 'shards': [cand],
                        'val_path': val_cand if os.path.exists(val_cand) else '', 'meta': {}}
    elif data_arg.endswith('split.json') and os.path.exists(data_arg):
        root = os.path.dirname(os.path.abspath(data_arg))
        meta = json.load(open(data_arg, encoding='utf-8'))
        return {'mode': 'local_sharded', 'shards': [os.path.join(root, s) for s in meta['shards']],
                'val_path': os.path.join(root, meta['val_file']), 'meta': meta}
    elif os.path.exists(data_arg):
        return {'mode': 'single', 'shards': [data_arg], 'val_path': '', 'meta': {}}

    raise FileNotFoundError(f'학습 데이터를 찾을 수 없습니다: data={data_arg!r}, hf_repo={hf_repo!r}')


class ShardedBinStream:
    """셔플된 uint16 샤드를 순차 훑으며 exact (epoch, shard_pos, tok_ptr) 재개를 지원한다."""

    def __init__(self, data_spec, block_size, seed=42, preload_ram=False, keep_hf_shards=2,
                 init_state=None):
        self.spec = data_spec
        self.block_size = int(block_size)
        self.seed = int(seed)
        self.preload = bool(preload_ram)
        self.keep_hf_shards = max(1, int(keep_hf_shards))
        self.n_shards = len(data_spec['shards'])
        assert self.n_shards >= 1

        self.epoch = 0
        self.shard_pos = 0
        self.tok_ptr = 0
        self._perm = self._make_perm(0)
        self._cur_arr = None
        self._downloaded = []
        if init_state:
            self.load_state_dict(init_state)
        else:
            self._open_current_shard()

    def _make_perm(self, epoch):
        rng = np.random.default_rng(self.seed + int(epoch) * 1009)
        return rng.permutation(self.n_shards).tolist()

    def _shard_path(self, shard_idx):
        name_or_path = self.spec['shards'][shard_idx]
        if self.spec['mode'] != 'hf':
            return name_or_path
        from huggingface_hub import hf_hub_download
        local_p = os.path.join(self.spec['hf_cache'], name_or_path)
        if not os.path.exists(local_p):
            local_p = hf_hub_download(
                repo_id=self.spec['hf_repo'],
                filename=name_or_path,
                repo_type='dataset',
                local_dir=self.spec['hf_cache'],
            )
        if local_p not in self._downloaded:
            self._downloaded.append(local_p)
        while len(self._downloaded) > self.keep_hf_shards:
            old = self._downloaded.pop(0)
            if old != local_p and os.path.exists(old):
                try:
                    os.remove(old)
                except OSError:
                    pass
        return local_p

    def _open_current_shard(self):
        self._cur_arr = None
        idx = self._perm[self.shard_pos]
        self._cur_arr = _open_array(self._shard_path(idx), preload=self.preload)
        if self.tok_ptr + self.block_size + 1 > len(self._cur_arr):
            self.tok_ptr = 0

    def _advance_shard(self):
        self.shard_pos += 1
        self.tok_ptr = 0
        if self.shard_pos >= self.n_shards:
            self.epoch += 1
            self.shard_pos = 0
            self._perm = self._make_perm(self.epoch)
        self._open_current_shard()

    def next_batch(self, bs):
        xs = np.empty((bs, self.block_size), dtype=np.int64)
        ys = np.empty((bs, self.block_size), dtype=np.int64)
        need = self.block_size + 1
        for i in range(bs):
            if self.tok_ptr + need > len(self._cur_arr):
                if len(self._cur_arr) >= need:
                    self._advance_shard()
                else:
                    self.tok_ptr = 0
            seg = np.asarray(self._cur_arr[self.tok_ptr:self.tok_ptr + need], dtype=np.int64)
            xs[i] = seg[:-1]
            ys[i] = seg[1:]
            self.tok_ptr += self.block_size
        return torch.from_numpy(xs), torch.from_numpy(ys)

    def state_dict(self):
        return {
            'epoch': int(self.epoch),
            'shard_pos': int(self.shard_pos),
            'tok_ptr': int(self.tok_ptr),
        }

    def load_state_dict(self, st):
        self.epoch = int(st['epoch'])
        self.shard_pos = int(st['shard_pos']) % self.n_shards
        self.tok_ptr = int(st['tok_ptr'])
        self._perm = self._make_perm(self.epoch)
        self._open_current_shard()


def fixed_val_batches(val_path, block_size, bs, n_batches, seed=12345):
    if not val_path or not os.path.exists(val_path):
        return []
    arr = _open_array(val_path, preload=False)
    hi = len(arr) - block_size - 1
    if hi <= 0:
        return []
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_batches):
        starts = rng.integers(0, hi, size=bs)
        x = np.stack([arr[s:s + block_size] for s in starts]).astype(np.int64)
        y = np.stack([arr[s + 1:s + 1 + block_size] for s in starts]).astype(np.int64)
        out.append((torch.from_numpy(x), torch.from_numpy(y)))
    return out


# ── WSD 스케줄 · 옵티마이저 · grouped_mm 자가점검 ────────────────────────────

def wsd_lr_mult(step_idx, total_steps, warmup, decay_start, decay_shape, decay_only=False):
    if decay_only:
        t = min(1.0, max(0.0, step_idx / max(1, total_steps)))
        return _decay_curve(t, decay_shape)
    if step_idx < warmup:
        return (step_idx + 1) / max(1, warmup)
    if step_idx < decay_start:
        return 1.0
    d_len = max(1, total_steps - decay_start)
    t = min(1.0, max(0.0, (step_idx - decay_start) / d_len))
    return _decay_curve(t, decay_shape)


def _decay_curve(t, shape):
    if shape == '1-sqrt':
        return max(0.0, 1.0 - math.sqrt(t))
    if shape == 'linear':
        return max(0.0, 1.0 - t)
    if shape == 'cosine':
        return 0.5 * (1.0 + math.cos(math.pi * t))
    raise ValueError(f'알 수 없는 decay_shape: {shape}')


def build_optimizer(raw_model, args, device):
    decay_p, nodecay_p = [], []
    for n, p in raw_model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2 and 'tok_emb' not in n and 'head' not in n:
            decay_p.append(p)
        else:
            nodecay_p.append(p)
    groups = [
        {'params': decay_p, 'weight_decay': 0.1},
        {'params': nodecay_p, 'weight_decay': 0.0},
    ]
    if args.adam8bit:
        import bitsandbytes as bnb
        return bnb.optim.AdamW8bit(groups, lr=args.lr, betas=(0.9, 0.95))
    kw = {'lr': args.lr, 'betas': (0.9, 0.95)}
    if device.type == 'cuda':
        kw['fused'] = True
    return torch.optim.AdamW(groups, **kw)


def try_enable_grouped_mm(raw_model, device, amp_dtype):
    """SM>=80 bf16 환경에서 grouped_mm과 bmm의 순전파·역전파 동등성을 1층 미니배치로 사전 검증한다."""
    if device.type != 'cuda' or amp_dtype != torch.bfloat16:
        return False, 'bf16 CUDA 환경이 아님 → bmm 유지'
    if torch.cuda.get_device_capability(device)[0] < 8 or not hasattr(F, 'grouped_mm'):
        return False, 'SM<80 또는 F.grouped_mm 미지원 → bmm 유지'
    try:
        m = FineGrainedMoE(64, 8, 4, 64, norm_topk_prob=True, use_grouped_mm=False).to(device=device, dtype=torch.bfloat16)
        torch.manual_seed(0)
        with torch.no_grad():
            m.router.weight.normal_(0.0, 0.5)
            m.w_gate.normal_(0.0, 0.02)
            m.w_up.normal_(0.0, 0.02)
            m.w_down.normal_(0.0, 0.02)
        x = torch.randn(2, 16, 64, device=device, dtype=torch.bfloat16)
        x1 = x.clone().requires_grad_(True)
        y1 = m(x1)
        y1.pow(2).mean().backward()
        g_ref = [x1.grad.detach().clone(), m.w_gate.grad.detach().clone()]

        m.zero_grad(set_to_none=True)
        m.use_grouped_mm = True
        x2 = x.clone().requires_grad_(True)
        y2 = m(x2)
        y2.pow(2).mean().backward()
        fwd_diff = float((y1.detach() - y2.detach()).float().abs().max())
        g_diff = max(
            float((g_ref[0] - x2.grad).float().abs().max()),
            float((g_ref[1] - m.w_gate.grad).float().abs().max()),
        )
        del m, x, x1, x2, y1, y2, g_ref
        if fwd_diff < 5e-2 and g_diff < 5e-2 and torch.isfinite(torch.tensor([fwd_diff, g_diff])).all():
            raw_model.set_grouped_mm(True)
            return True, f'grouped_mm 활성 (bmm 대비 fwd={fwd_diff:.2e}, grad={g_diff:.2e})'
        return False, f'grouped_mm 오차 초과(fwd={fwd_diff:.2e}, grad={g_diff:.2e}) → bmm 폴백'
    except Exception as e:
        return False, f'grouped_mm 검증 예외({e}) → bmm 폴백'


def export_model_weights(raw_model, save_dtype):
    """저장용 가중치 추출 (_orig_mod 제거, router/expert_bias는 항상 fp32 유지)."""
    out = {}
    for k, v in raw_model.state_dict().items():
        t = v.detach().cpu()
        if k == 'freqs_cis':
            out[k] = t.to(torch.complex64) if t.dtype != torch.complex64 else t
        elif (save_dtype == 'bf16' and t.is_floating_point()
              and not (k.endswith('router.weight') or k.endswith('expert_bias'))):
            out[k] = t.bfloat16()
        else:
            out[k] = t
    return out


# ── 평가 및 체크포인트 저장 ─────────────────────────────────────────────────

@torch.no_grad()
def evaluate_batches(raw_model, batches, device, autocast_fn):
    if not batches:
        return float('nan')
    was_train = raw_model.training
    raw_model.eval()
    tot_ce, tot_rows = 0.0, 0
    for xb_c, yb_c in batches:
        xb = xb_c.to(device, non_blocking=(device.type == 'cuda'))
        yb = yb_c.to(device, non_blocking=(device.type == 'cuda'))
        with autocast_fn():
            _, ce = raw_model(xb, yb)
        tot_ce += float(ce) * xb.shape[0]
        tot_rows += xb.shape[0]
    if was_train:
        raw_model.train()
    return tot_ce / max(1, tot_rows)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True, help='실행 디렉토리 (예: runs/54_moe_32e_cpt_20b)')
    p.add_argument('--init-dense', default='', help='base_400M Dense 체크포인트 (메모리 내 Upcycling)')
    p.add_argument('--init-moe', default='', help='기존 MoE 체크포인트 (--decay-only 분기 등)')
    p.add_argument('--resume', action='store_true', help='<run>/last.pt에서 이어달리기')
    p.add_argument('--auto-resume-hf', action='store_true', help='HF sync repo의 latest_weights.pt 존재 시 자동 재개')
    p.add_argument('--resume-cursor', default='', help="'auto'(--init-moe 내부 커서) 또는 train_state.json 경로")
    p.add_argument('--re-warmup', type=int, default=50, help='가중치 전용 이어달리기(fresh AdamW) 시 초기 재워밍업 스텝 수')
    p.add_argument('--drop-mtp', action='store_true', help='--init-moe 로드 시 MTP 헤드 제외')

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
    p.add_argument('--dropout', type=float, default=0.0)

    # 데이터
    p.add_argument('--data', default='data/cleaned/corpus_v7')
    p.add_argument('--val-v6', default='')
    p.add_argument('--hf-data-repo', default='')
    p.add_argument('--hf-cache-dir', default='/tmp/corpus_v7_hf')
    p.add_argument('--keep-hf-shards', type=int, default=2)
    p.add_argument('--preload-ram', action='store_true')
    p.add_argument('--eval-windows', type=int, default=24)

    # 학습 & WSD 스케줄
    p.add_argument('--block-size', type=int, default=2048)
    p.add_argument('--bs', type=int, default=8)
    p.add_argument('--grad-accum', type=int, default=16)
    p.add_argument('--total-steps', type=int, default=0, help='>0이면 --total-tokens 대신 스텝 수 직접 지정')
    p.add_argument('--total-tokens', type=int, default=20_000_000_000)
    p.add_argument('--warmup', type=int, default=1000)
    p.add_argument('--decay-frac', type=float, default=0.15)
    p.add_argument('--decay-steps', type=int, default=-1)
    p.add_argument('--decay-shape', choices=('1-sqrt', 'linear', 'cosine'), default='1-sqrt')
    p.add_argument('--decay-only', action='store_true', help='전체 스텝을 Decay + Bias Cooldown으로 실행')
    p.add_argument('--lr', type=float, default=1.5e-4)
    p.add_argument('--min-lr', type=float, default=1.5e-5)

    # 성능 · 저장 · 동기화
    p.add_argument('--dtype', choices=('auto', 'bf16', 'fp16', 'fp32'), default='auto')
    p.add_argument('--save-dtype', choices=('bf16', 'fp32'), default='bf16')
    p.add_argument('--grad-ckpt', action='store_true')
    p.add_argument('--compile', action='store_true')
    p.add_argument('--grouped-mm', action='store_true')
    p.add_argument('--adam8bit', action='store_true')
    p.add_argument('--log-every', type=int, default=10)
    p.add_argument('--eval-every', type=int, default=250)
    p.add_argument('--save-every', type=int, default=500, help='last.pt(재개용) 저장 주기')
    p.add_argument('--snap-tokens', type=float, default=2.5e9, help='Stable 스냅샷 저장 토큰 주기 (0이면 끔)')
    p.add_argument('--max-minutes', type=float, default=0.0, help='>0이면 제한시간 전 last.pt 저장 후 종료')
    p.add_argument('--hf-sync-repo', default='', help='체크포인트 완료 시 업로드할 HF 모델 저장소')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--cpu', action='store_true')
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
    last_path = os.path.join(args.run, 'last.pt')
    logf = open(log_path, 'a', encoding='utf-8')

    def say(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    if args.cpu:
        device = torch.device('cpu')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
        say('[경고] CUDA 미감지 → CPU 폴백 실행')

    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision('high')
        torch.cuda.reset_peak_memory_stats()

    if args.dtype == 'auto':
        if device.type == 'cuda':
            amp_mode = 'bf16' if torch.cuda.get_device_capability(device)[0] >= 8 else 'fp16'
        else:
            amp_mode = 'fp32'
    else:
        amp_mode = args.dtype
    amp_dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': torch.float32}[amp_mode]

    def autocast_fn():
        if device.type == 'cuda' and amp_mode in ('bf16', 'fp16'):
            return torch.amp.autocast('cuda', dtype=amp_dtype)
        return contextlib.nullcontext()

    use_scaler = (device.type == 'cuda' and amp_mode == 'fp16')
    scaler = torch.amp.GradScaler('cuda', enabled=use_scaler) if use_scaler else None

    torch.manual_seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)

    # ── 1. 모델 로드 / 초기화 / 재개 ─────────────────────────────────────────
    resume_ck = None
    init_moe_meta = {}
    resuming_weights = False
    hf_dl_dir = os.path.join(args.hf_cache_dir, '_ckpts')
    downloaded_tmp_ckpt = ''
    downloaded_tmp_dense = ''

    has_local_resume = bool(args.resume and os.path.exists(last_path))
    resolved_init_moe = '' if has_local_resume else args.init_moe
    if not has_local_resume and not resolved_init_moe and args.auto_resume_hf and args.hf_sync_repo:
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

    if has_local_resume:
        resume_ck = torch.load(last_path, map_location='cpu', weights_only=False)
        cfg = dict(resume_ck['cfg'])
        cfg['use_static_capacity'] = False
        raw_model = GPTv2MoE(cfg, drop=args.dropout, init_weights=False)
        raw_model.load_state_dict(resume_ck['model'])
        base_meta = {k: resume_ck.get(k) for k in ('tokenizer', 'special', 'chars_per_token', 'source_ckpt')}
        say(f"[resume] {last_path} 로드 완료 (step={resume_ck['step']}, tok={resume_ck['cum_tokens']:,})")
    elif resolved_init_moe:
        m_ck = torch.load(resolved_init_moe, map_location='cpu', weights_only=False)
        cfg = dict(m_ck['cfg'])
        cfg['use_static_capacity'] = False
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
        raw_model = GPTv2MoE(cfg, drop=args.dropout, init_weights=True)
        sd_in = {k: (v.float() if v.is_floating_point() else v) for k, v in m_ck['model'].items()
                 if not (args.drop_mtp and k.startswith('mtp.'))}
        res = raw_model.load_state_dict(sd_in, strict=not args.drop_mtp)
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
        say(f"[init-moe] {resolved_init_moe} 로드 완료 (decay_only={args.decay_only})")
    else:
        resolved_dense = args.init_dense
        if not resolved_dense and args.hf_data_repo:
            os.makedirs(hf_dl_dir, exist_ok=True)
            resolved_dense = _try_hf_download(
                args.hf_data_repo, 'base_400M/best.pt', 'dataset', hf_dl_dir,
            )
            downloaded_tmp_dense = resolved_dense
            say(f'[hf-init-dense] {args.hf_data_repo}/base_400M/best.pt 다운로드 완료')
        if not resolved_dense:
            raise ValueError('--init-dense, --init-moe, --hf-data-repo, 또는 --resume 중 하나가 필요합니다')
        d_ck = torch.load(resolved_dense, map_location='cpu', weights_only=False)
        moe_sd, cfg = upcycle_state_dict(
            d_ck['model'], d_ck['cfg'],
            n_experts=args.n_experts, top_k=args.top_k, h_exp=args.h_exp,
            w_down_scale=args.w_down_scale, pad_noise=args.pad_noise,
            core_noise=args.core_noise, router_std=args.router_std, seed=args.seed,
            use_mtp=args.use_mtp, mtp_weight=args.mtp_weight if args.use_mtp else 0.0,
            aux_loss_coef=args.aux_coef, router_z_loss_coef=args.router_z_coef,
        )
        base_meta = {
            'tokenizer': d_ck.get('tokenizer'),
            'special': d_ck.get('special'),
            'chars_per_token': d_ck.get('chars_per_token'),
            'source_ckpt': resolved_dense,
        }
        del d_ck
        gc.collect()
        if downloaded_tmp_dense and os.path.exists(downloaded_tmp_dense):
            try:
                os.remove(downloaded_tmp_dense)
                say(f'[hf-cleanup] 임시 dense 체크포인트 삭제: {downloaded_tmp_dense}')
            except OSError as e:
                say(f'[경고] 임시 dense 체크포인트 삭제 실패({downloaded_tmp_dense}): {e}')
        if args.block_size > cfg['block_size']:
            cfg['block_size'] = args.block_size
        cfg['use_static_capacity'] = False
        raw_model = GPTv2MoE(cfg, drop=args.dropout, init_weights=True)
        res = raw_model.load_state_dict(moe_sd, strict=False)
        assert not res.unexpected_keys and all(k.startswith('mtp.') for k in res.missing_keys), res
        del moe_sd
        gc.collect()
        say(f"[init-dense] {resolved_dense} -> {cfg['n_experts']}E top-{cfg['top_k']} (h={cfg['expert_hidden']}) 업사이클 완료")

    raw_model.to(device)
    if args.grad_ckpt:
        raw_model.grad_ckpt = True

    if args.grouped_mm:
        ok, gmsg = try_enable_grouped_mm(raw_model, device, amp_dtype)
        say(f'[grouped_mm] {gmsg}')

    train_model = torch.compile(raw_model) if (args.compile and device.type == 'cuda') else raw_model
    pb = raw_model.param_breakdown()

    # ── 2. 데이터 스트림 & 검증셋 ───────────────────────────────────────────
    data_spec = resolve_data_sources(args.data, args.hf_data_repo, args.hf_cache_dir)

    # 재개 커서를 스트림 생성 전에 먼저 해석해 미사용 shard 0 선다운로드를 막는다
    cur_meta = {}
    has_resume_meta = bool(resume_ck is None and resolved_init_moe and (args.resume_cursor or resuming_weights))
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

    init_stream_state = (
        resume_ck.get('stream') if resume_ck is not None
        else (cur_meta.get('stream') if has_resume_meta else None)
    )
    stream = ShardedBinStream(data_spec, args.block_size, seed=args.seed,
                              preload_ram=args.preload_ram, keep_hf_shards=args.keep_hf_shards,
                              init_state=init_stream_state)
    val_v7 = fixed_val_batches(data_spec['val_path'], args.block_size, args.bs, args.eval_windows, seed=777001)
    val_v6 = fixed_val_batches(args.val_v6, args.block_size, args.bs, args.eval_windows, seed=777002)

    tok_per_step = args.bs * args.grad_accum * args.block_size
    total_steps = args.total_steps if args.total_steps > 0 else max(1, args.total_tokens // tok_per_step)
    if args.decay_only:
        decay_steps = total_steps
        decay_start = 0
        bias_cd_start = 0
    else:
        decay_steps = min(total_steps, args.decay_steps) if args.decay_steps >= 0 else int(round(total_steps * args.decay_frac))
        decay_start = max(args.warmup, total_steps - decay_steps) if decay_steps > 0 else total_steps
        bias_cd_start = decay_start

    opt = build_optimizer(raw_model, args, device)
    start_step = 0
    cum_tokens = 0
    best_val = float('inf')
    next_snap_tok = args.snap_tokens if args.snap_tokens > 0 else float('inf')

    if resume_ck is not None:
        opt.load_state_dict(resume_ck['opt'])
        if scaler is not None and resume_ck.get('scaler') is not None:
            scaler.load_state_dict(resume_ck['scaler'])
        start_step = int(resume_ck['step'])
        cum_tokens = int(resume_ck['cum_tokens'])
        best_val = float(resume_ck.get('best_val', float('inf')))
        next_snap_tok = float(resume_ck.get('next_snap_tok', next_snap_tok))
        if 'torch_rng' in resume_ck:
            torch.set_rng_state(resume_ck['torch_rng'])
        if device.type == 'cuda' and 'cuda_rng' in resume_ck:
            torch.cuda.set_rng_state(resume_ck['cuda_rng'], device)
        del resume_ck
        gc.collect()
    elif has_resume_meta:
        if not args.decay_only and cur_meta.get('cum_tokens') is not None:
            cum_tokens = int(cur_meta['cum_tokens'])
            start_step = min(total_steps, cum_tokens // tok_per_step)
            if cur_meta.get('best_val') is not None and not math.isnan(float(cur_meta['best_val'])):
                best_val = float(cur_meta['best_val'])
            if cur_meta.get('next_snap_tok') is not None:
                next_snap_tok = float(cur_meta['next_snap_tok'])
            while args.snap_tokens > 0 and next_snap_tok <= cum_tokens:
                next_snap_tok += args.snap_tokens
        say(f"[resume-cursor] source={args.resume_cursor or 'auto'} stream={stream.state_dict()} "
            f"cum_tokens={cum_tokens:,} start_step={start_step}/{total_steps} re_warmup={args.re_warmup}")

    dev_name = torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'
    say(f'# {time.strftime("%Y-%m-%d %H:%M")} | {args.run} | {dev_name} | amp={amp_mode} | '
        f'train={pb["total_params"]/1e6:.2f}M infer={pb["infer_total_params"]/1e6:.2f}M active={pb["active_params"]/1e6:.2f}M | '
        f'steps={start_step}->{total_steps} ({tok_per_step:,} tok/st) | '
        f'WSD warmup={args.warmup} decay@{decay_start} ({args.decay_shape})')

    state_json_path = os.path.join(args.run, 'train_state.json')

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
            'source_device': 'cuda' if device.type == 'cuda' else 'cpu',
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
        now_s = time.strftime('%Y-%m-%d %H:%M:%S')
        src_dev = 'cuda' if device.type == 'cuda' else 'cpu'
        payload = {
            **base_meta,
            'cfg': dict(raw_model.cfg),
            'model': export_model_weights(raw_model, args.save_dtype),
            'iter': step_now,
            'cum_tokens': tok_now,
            'best_val': best_val,
            'next_snap_tok': next_snap_tok,
            'stream': stream.state_dict(),
            'source_device': src_dev,
            'updated_at': now_s,
            'val': val_v7_loss,
            'vals': {'v7': val_v7_loss, 'v6': val_v6_loss},
        }
        torch.save(payload, tmp)
        os.replace(tmp, path)
        if fname in ('latest_weights.pt', 'final.pt'):
            write_train_state(step_now, tok_now, val_v7_loss, val_v6_loss)
        say(f'  저장: {path} (step {step_now}, {tok_now/1e9:.3f}B tok, {os.path.getsize(path)/1e6:.1f} MB)')
        uploaded = upload_hf(path, fname)
        if fname == 'latest_weights.pt' and args.hf_sync_repo:
            if uploaded:
                if not upload_hf(state_json_path, 'train_state.json'):
                    say(f'  [경고] {fname} 업로드 성공했으나 train_state.json 업로드 실패 — 원격 커서가 구버전일 수 있음')
            else:
                say(f'  [경고] {fname} 업로드 실패로 원격 train_state.json 업로드 생략 (커서 불일치 방지)')
        return payload['model']

    def save_resume_ckpt(step_now, tok_now, best_v, next_sn):
        tmp = last_path + '.tmp'
        payload = {
            **base_meta,
            'cfg': dict(raw_model.cfg),
            'model': {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
            'opt': opt.state_dict(),
            'scaler': scaler.state_dict() if scaler is not None else None,
            'stream': stream.state_dict(),
            'step': step_now,
            'cum_tokens': tok_now,
            'best_val': best_v,
            'next_snap_tok': next_sn,
            'torch_rng': torch.get_rng_state(),
        }
        if device.type == 'cuda':
            payload['cuda_rng'] = torch.cuda.get_rng_state(device)
        torch.save(payload, tmp)
        os.replace(tmp, last_path)

    # ── 3. 초기 검증 & 학습 루프 ────────────────────────────────────────────
    t0 = t_win = time.time()
    if start_step == 0:
        v7_0 = evaluate_batches(raw_model, val_v7, device, autocast_fn)
        v6_0 = evaluate_batches(raw_model, val_v6, device, autocast_fn)
        best_val = v7_0 if not math.isnan(v7_0) else best_val
        say(f'EVAL step {0:6d} (  0.000B) | val_v7={v7_0:.4f} | val_v6={v6_0:.4f} | cos={raw_model.mean_intra_group_cosine():.4f}')

    raw_model.train()
    win_ce = 0.0
    win_n = 0
    last_v7 = best_val
    last_v6 = float('nan')
    saved_stable = (start_step >= decay_start)
    best_ckpt_saved = (
        os.path.exists(os.path.join(args.run, 'best.pt'))
        or (has_resume_meta and math.isfinite(best_val))
        or (start_step > 0 and math.isfinite(best_val))
    )
    re_warmup_steps = args.re_warmup if has_resume_meta else 0

    for step in range(start_step, total_steps):
        mult = wsd_lr_mult(step, total_steps, args.warmup, decay_start, args.decay_shape, args.decay_only)
        lr_now = args.min_lr + (args.lr - args.min_lr) * mult
        if re_warmup_steps > 0 and (step - start_step) < re_warmup_steps:
            lr_now *= (step - start_step + 1) / float(re_warmup_steps)
        for pg in opt.param_groups:
            pg['lr'] = lr_now

        opt.zero_grad(set_to_none=True)
        step_ce = 0.0
        for _ in range(args.grad_accum):
            xb, yb = stream.next_batch(args.bs)
            xb = xb.to(device, non_blocking=(device.type == 'cuda'))
            yb = yb.to(device, non_blocking=(device.type == 'cuda'))
            with autocast_fn():
                _, loss = train_model(xb, yb)
                loss_scaled = loss / args.grad_accum
            if scaler is not None:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()
            step_ce += float(raw_model.last_moe_stats.get('ce_loss', float(loss.detach()))) / args.grad_accum

        if scaler is not None:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        if scaler is not None:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()

        # Aux-Loss-Free 동적 바이어스 갱신 / Decay 구간 b -> 0 선형 Cooldown
        if step < bias_cd_start:
            raw_model.update_expert_biases(args.bias_gamma)
        else:
            rem = total_steps - step
            raw_model.decay_expert_biases((rem - 1) / rem)

        cur_step = step + 1
        cum_tokens += tok_per_step
        win_ce += step_ce
        win_n += 1

        if (cur_step % args.log_every == 0) or (cur_step == total_steps):
            if device.type == 'cuda':
                torch.cuda.synchronize()
            dt = max(time.time() - t_win, 1e-4)
            tps = (win_n * tok_per_step) / dt
            st_moe = raw_model.last_moe_stats
            maxb = max((float(b.ffn.expert_bias.abs().max()) for b in raw_model.blocks), default=0.0)
            dead = sum(int((b.ffn.last_load == 0).sum()) for b in raw_model.blocks if b.ffn.last_load is not None)
            mtp_s = f" mtp={st_moe['mtp_loss']:.4f}" if 'mtp_loss' in st_moe else ''
            eta_h = ((total_steps - cur_step) * tok_per_step / max(tps, 1.0)) / 3600.0
            vram_s = f" VRAM={torch.cuda.max_memory_allocated()/1e9:.1f}G" if device.type == 'cuda' else ''
            say(f"step {cur_step:6d}/{total_steps} ({cum_tokens/1e9:6.3f}B) | ce={win_ce/win_n:.4f}{mtp_s} "
                f"| lr={lr_now:.2e} | m/m={st_moe.get('load_max_over_mean', 0):.2f} "
                f"ent={st_moe.get('load_entropy_ratio', 0):.3f} dead={dead} maxb={maxb:.4f} "
                f"| {tps:,.0f} tok/s eta={eta_h:.1f}h{vram_s}")
            with open(metrics_path, 'a', encoding='utf-8') as mf:
                mf.write(json.dumps({
                    'step': cur_step, 'cum_tokens': cum_tokens, 'ce_loss': round(win_ce / win_n, 5),
                    'mtp_loss': st_moe.get('mtp_loss'), 'aux_loss': st_moe.get('aux_loss'),
                    'lr': lr_now, 'm_over_m': st_moe.get('load_max_over_mean'),
                    'ent': st_moe.get('load_entropy_ratio'), 'dead': dead, 'max_bias': maxb,
                    'tok_per_s': round(tps, 1),
                }) + '\n')
            win_ce = 0.0
            win_n = 0
            t_win = time.time()

        want_stable = (not args.decay_only and not saved_stable and decay_steps > 0 and cur_step == decay_start)
        want_eval = (cur_step % args.eval_every == 0) or (cur_step == total_steps) or want_stable
        if want_eval:
            last_v7 = evaluate_batches(raw_model, val_v7, device, autocast_fn)
            last_v6 = evaluate_batches(raw_model, val_v6, device, autocast_fn)
            cos_now = raw_model.mean_intra_group_cosine()
            say(f'EVAL step {cur_step:6d} ({cum_tokens/1e9:6.3f}B) | val_v7={last_v7:.4f} | val_v6={last_v6:.4f} | intra_cos={cos_now:.4f}')
            if want_stable:
                save_weights_ckpt('stable.pt', cur_step, cum_tokens, last_v7, last_v6)
                saved_stable = True
            if (math.isnan(best_val) or last_v7 <= best_val
                    or not best_ckpt_saved):
                best_val = last_v7 if math.isnan(best_val) else min(best_val, last_v7)
                save_weights_ckpt('best.pt', cur_step, cum_tokens, last_v7, last_v6)
                best_ckpt_saved = True

        if cum_tokens >= next_snap_tok and cur_step < total_steps:
            save_weights_ckpt(f'snap_{cum_tokens/1e9:.2f}B.pt', cur_step, cum_tokens, last_v7, last_v6)
            while next_snap_tok <= cum_tokens:
                next_snap_tok += args.snap_tokens

        if (args.save_every > 0 and cur_step % args.save_every == 0) or cur_step == total_steps:
            save_resume_ckpt(cur_step, cum_tokens, best_val, next_snap_tok)
            write_train_state(cur_step, cum_tokens, last_v7, last_v6)
            if args.hf_sync_repo and cur_step < total_steps:
                save_weights_ckpt('latest_weights.pt', cur_step, cum_tokens, last_v7, last_v6)

        if args.max_minutes > 0 and (time.time() - t0) / 60.0 >= args.max_minutes and cur_step < total_steps:
            save_resume_ckpt(cur_step, cum_tokens, best_val, next_snap_tok)
            save_weights_ckpt('latest_weights.pt', cur_step, cum_tokens, last_v7, last_v6)
            say(f'[시간 한도] step {cur_step} ({cum_tokens/1e9:.3f}B tok)에서 last.pt · latest_weights.pt 저장 후 안전 종료')
            logf.close()
            return

    # ── 4. 최종 저장 & GGUF(qwen3moe) 호환 자가 검증 ─────────────────────────
    final_sd = save_weights_ckpt('final.pt', total_steps, cum_tokens, last_v7, last_v6)
    latest_path = os.path.join(args.run, 'latest_weights.pt')
    shutil.copy2(os.path.join(args.run, 'final.pt'), latest_path)
    latest_ok = upload_hf(latest_path, 'latest_weights.pt')
    if args.hf_sync_repo:
        if latest_ok:
            if not upload_hf(state_json_path, 'train_state.json'):
                say('  [경고] latest_weights.pt 업로드 성공했으나 train_state.json 업로드 실패 — 원격 커서가 구버전일 수 있음')
        else:
            say('  [경고] latest_weights.pt 업로드 실패로 원격 train_state.json 업로드 생략 (커서 불일치 방지)')
    max_b_end = max((float(b.ffn.expert_bias.abs().max()) for b in raw_model.blocks), default=0.0)
    g_sd = remap_qwen3moe(final_sd, raw_model.cfg)
    gguf_clean = (max_b_end < 1e-4) and (not any('mtp' in k for k in g_sd))
    del final_sd, g_sd
    say(f'DONE | step={total_steps} | cum={cum_tokens/1e9:.3f}B | best_v7={best_val:.4f} | '
        f'max_bias={max_b_end:.5f} | gguf_remap_clean={gguf_clean}')
    say(f'GGUF 변환 명령: .venv/bin/python -u src/to_gguf_qwen3moe.py --ckpt {os.path.join(args.run, "final.pt")} --name sj-moe-2b-cpt --quant q4_k_m --meta')
    logf.close()


if __name__ == '__main__':
    main()
