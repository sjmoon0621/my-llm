"""400M SFT — Kaggle TPU v5e-8 (PyTorch/XLA). GPU용 train_sft.py는 건드리지 않고 build()만 빌려 쓴다.

    PJRT_DEVICE=TPU python -u src/train_sft_tpu.py --init base_400M.pt --data sft/*.jsonl --run 33_sft-tpu_400M_2ep \\
        --epochs 2 --minutes 40 --resume                       # 세션마다 같은 명령. last.pt가 있으면 이어 간다
    python -u src/train_sft_tpu.py --tiny --cpu --data ... --run zz_tpu_A --epochs 2 --limit 300   # 맥: 작은 모델로 흐름·이어 하기 검사

────────────────────────────────────────────────────────────────
GPU 판과 다른 점 (왜)
────────────────────────────────────────────────────────────────
| GPU (train_sft.py)                  | TPU (이 파일)                                     |
|-------------------------------------|---------------------------------------------------|
| 길이를 64 단위로 맞춤 (최대 64종)    | 길이 4종 버킷 512·1024·2048·4096. XLA는 입력 모양이 바뀔 때마다 다시 컴파일한다 |
| 배치 행 수 고정                      | 배치당 토큰 수 고정 (T×B = --tokens) → 버킷마다 모양 1종 |
| fp16 autocast + GradScaler          | bf16 autocast. 지수 범위가 fp32와 같아 스케일러가 필요 없다 |
| DDP + nccl, torchrun                | SPMD 1프로세스가 칩 8개를 씀: 배치(같은 길이 8행)를 칩마다 1행씩 나눈다 |

칩마다 프로세스를 띄우는 방식(torch_xla.launch/xmp.spawn)은 Kaggle v5e-8에서 초기화가 실패했다
(11-27 실측: 'Expected 8 worker addresses, got 1', TPU_PROCESS_ADDRESSES=local). 그래서 SPMD로 간다.
| 매 스텝 loss.item()                  | --log 스텝마다만 값을 꺼낸다 (.item()은 TPU 동기화를 강제) |

같은 것: epoch 수, 학습률 cosine(--lr → --min-lr, 워밍업), 문맥 4096, val 500쌍(GPU 판과 같은 섞기에서 앞 500쌍),
val은 **토큰 가중**(전체 답 토큰의 손실 합 / 토큰 수). 배치 크기는 다르다(칩 8개 × --tokens).

────────────────────────────────────────────────────────────────
이어 하기 — "끊었다 이은 결과 = 한 번에 돈 결과"
────────────────────────────────────────────────────────────────
- 데이터 순서는 저장하지 않고 **다시 만든다**: epoch e의 배치 순서는 시드 e로만 정해진다.
  스텝 it → (epoch, 위치) = divmod(it, epoch당 스텝)이라 어느 스텝에서 끊어도 같은 배치가 나온다.
- last.pt = 모델·옵티마이저·'다음에 돌 스텝'·best val. 학습률은 스텝 번호로 계산하므로 따로 저장할 게 없다.
- 시간 한도(--minutes)·정기 저장(--save-minutes)은 --log 스텝마다 확인한다(프로세스가 하나라 칩 사이 합의가 필요 없다).
- 드롭아웃이 0이라 난수 상태는 필요 없다.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE                       # noqa: E402
import model_v2                           # noqa: E402
from model_v2 import GPTv2                # noqa: E402
from train_sft import IGNORE, build       # noqa: E402

BUCKETS = (512, 1024, 2048, 4096)


def apply_rope_real(x, fr, pos=0):
    """model_v2.apply_rope와 같은 회전을 실수 곱셈으로. fr = view_as_real(freqs_cis), (T, hd/2, 2).

    model_v2는 view_as_complex로 복소수 곱을 한다(MPS에서 14배 빠름). XLA는 복소수와 dtype을
    재해석하는 뷰를 제대로 못 다루므로 TPU에서는 이 판을 끼운다. GPU 판 코드는 그대로다.
    (a+bi)(cos+i·sin) = (a·cos − b·sin) + i(a·sin + b·cos), 쌍은 마지막 축의 인접 (2j, 2j+1).
    """
    T = x.shape[2]
    xr = x.float().reshape(*x.shape[:-1], -1, 2)
    f = fr[pos:pos + T]
    cos, sin = f[..., 0].view(1, 1, T, -1), f[..., 1].view(1, 1, T, -1)
    a, b = xr[..., 0], xr[..., 1]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).type_as(x)


def sdpa_same_dtype(q, k, v, *args, **kwargs):
    """q·k·v dtype을 맞춰 SDPA를 부른다. CUDA·CPU autocast는 여기서 알아서 맞추지만 XLA autocast는 안 맞춘다.

    11-28 실측: QK-Norm(RMSNorm)을 거친 q·k는 float32, 선형층만 거친 v는 bf16이라
    'Expected query, key, and value to have the same dtype'로 멈췄다. CUDA autocast처럼 v의 dtype(낮은 정밀도)으로 맞춘다.
    """
    if q.dtype != v.dtype or k.dtype != v.dtype:
        q, k = q.to(v.dtype), k.to(v.dtype)
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, *args, **kwargs)


class _FunctionalForTPU:
    """model_v2가 참조하는 F(torch.nn.functional) 대신. SDPA만 위 판으로, 나머지는 그대로 넘긴다."""
    scaled_dot_product_attention = staticmethod(sdpa_same_dtype)

    def __getattr__(self, name):
        return getattr(torch.nn.functional, name)
SPECIAL = {'user': '<|user|>', 'assistant': '<|assistant|>', 'system': '<|system|>', 'think': '<|think|>',
           'tool': '<|tool|>', 'result': '<|result|>', 'end': '<|end|>'}


def args():
    p = argparse.ArgumentParser()
    p.add_argument('--init')
    p.add_argument('--data', nargs='+', required=True)
    p.add_argument('--run', required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--epochs', type=float, default=2.0)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--min-lr', type=float, default=3e-6)
    p.add_argument('--warmup', type=int, default=100)
    p.add_argument('--tokens', type=int, default=8192, help='칩 하나의 미니배치 토큰 수 (T × B)')
    p.add_argument('--n-val', type=int, default=500)
    p.add_argument('--eval-interval', type=int, default=250)
    p.add_argument('--minutes', type=float, default=0, help='이 세션의 학습 시간 한도. 닿으면 last.pt 저장 후 끝')
    p.add_argument('--save-minutes', type=float, default=60)
    p.add_argument('--stop-at', type=int, default=0, help='시험용: 이 스텝까지 돌고 시간 한도처럼 저장 후 끝')
    p.add_argument('--log', type=int, default=10)
    p.add_argument('--limit', type=int, default=0, help='시험용: 쓸 대화 수')
    p.add_argument('--grad-ckpt', action='store_true')
    p.add_argument('--grad-ckpt-min', type=int, default=0,
                   help='이 길이 이상인 버킷만 체크포인트(0 = 전부). 짧은 버킷은 메모리가 남아 재계산을 아낀다')
    p.add_argument('--cpu', action='store_true', help='XLA 없이 CPU 1프로세스 (맥 흐름 시험)')
    p.add_argument('--cpu-world', type=int, default=1, help='--cpu 시험에서 칩 수를 흉내 낸다(배치 행 수만 바뀜)')
    p.add_argument('--tiny', action='store_true', help='--init 대신 작은 무작위 모델 + data/tokenizer/bpe_v6_32k.json')
    return p.parse_args()


def bucket_of(n):
    for b in BUCKETS:
        if n <= b:
            return b
    return None


def batches(X, tokens, seed, world, pad=False):
    """버킷별로 묶고 순서를 섞는다. 버킷마다 (B, T)가 하나뿐이라 컴파일되는 모양도 버킷 수뿐이다.
    B = 칩 수 × 칩당 행. pad면 자투리를 빈 행(-1)으로 채워 버리지 않는다 (val용)."""
    by = {b: [] for b in BUCKETS}
    for i, x in enumerate(X):
        b = bucket_of(len(x))
        if b:
            by[b].append(i)
    rng = random.Random(seed)
    out = []
    for T, ix in by.items():
        B = world * max(1, tokens // T)
        rng.shuffle(ix)
        if pad and len(ix) % B:
            ix = ix + [-1] * (B - len(ix) % B)
        for s in range(0, len(ix) - B + 1, B):          # 자투리는 버린다 (모양이 달라지므로)
            out.append((T, ix[s:s + B]))
    rng.shuffle(out)
    return out


def tensors(X, Y, T, ix, eot):
    x = np.full((len(ix), T), eot, dtype=np.int64)
    y = np.full((len(ix), T), IGNORE, dtype=np.int64)
    for r, i in enumerate(ix):
        if i < 0:
            continue
        x[r, :len(X[i])] = X[i]
        y[r, :len(Y[i])] = Y[i]
    return torch.from_numpy(x), torch.from_numpy(y)


def load_model(a):
    if a.tiny:
        tok = BPE.load('data/tokenizer/bpe_v6_32k.json')
        cfg = dict(arch='v2', n_layer=2, n_embd=128, n_head=4, n_kv_head=4, block_size=4096,
                   vocab_size=len(tok.vocab), qk_norm=True, tie_emb=False)
        torch.manual_seed(0)
        return GPTv2(cfg, drop=0.0), tok, cfg, {}
    ck = torch.load(a.init, map_location='cpu', weights_only=False, mmap=True)
    tok = BPE([tuple(m) for m in ck['tokenizer']['merges']], list(ck['tokenizer']['vocab']))
    cfg = dict(ck['cfg'])
    m = GPTv2(cfg, drop=0.0)
    m.load_state_dict(ck['model'])
    if cfg['block_size'] < BUCKETS[-1]:
        m.grow_positions(BUCKETS[-1])
        cfg['block_size'] = BUCKETS[-1]
    return m, tok, cfg, {k: v for k, v in ck.items() if k not in ('model', 'optimizer')}


def tocpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: tocpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(tocpu(v) for v in obj)
    return obj


def run(a):
    if a.cpu:
        xm = met = xs = mesh = None
        device, world = torch.device('cpu'), a.cpu_world
    else:
        import torch_xla.core.xla_model as xm
        import torch_xla.debug.metrics as met
        import torch_xla.distributed.spmd as xs
        import torch_xla.runtime as xr
        xr.use_spmd()                           # XLA 텐서를 만들기 전에 불러야 한다
        world = xr.global_runtime_device_count()
        mesh = xs.Mesh(np.arange(world), (world, 1), ('data', 'model'))
        device = xm.xla_device()
    master = True

    def save_(obj, path):
        torch.save(tocpu(obj), path)

    def put(xb, yb):
        xb, yb = xb.to(device), yb.to(device)
        if xs:                                  # 배치 축을 칩 8개에 나눈다. 모델은 복제
            xs.mark_sharding(xb, mesh, (0, None))
            xs.mark_sharding(yb, mesh, (0, None))
        return xb, yb
    OUT = os.path.join('runs', a.run)
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, 'train.log'), 'a', encoding='utf-8') if master else None

    def say(*s):
        if master:
            msg = ' '.join(str(x) for x in s)
            print(msg, flush=True)
            logf.write(msg + '\n'); logf.flush()

    model, tok, cfg, base = load_model(a)
    special = {k: tok.stoi[v] for k, v in SPECIAL.items() if v in tok.stoi}
    assert {'user', 'assistant', 'tool', 'result', 'end'} <= set(special), special   # v6 예약 토큰
    special['eot'] = tok.eot_id

    pairs = []
    for path in sorted(a.data):
        pairs += [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]
    random.Random(1337).shuffle(pairs)
    val_pairs, train_pairs = pairs[:a.n_val], pairs[a.n_val:]
    if a.limit:
        train_pairs = train_pairs[:a.limit]
    t0 = time.time()
    bargs = dict(verbose=False, special=special, tool_mode='auto')
    X, Y = build(train_pairs, tok, special['user'], special['assistant'], tok.eot_id, BUCKETS[-1], **bargs)
    Xv, Yv = build(val_pairs, tok, special['user'], special['assistant'], tok.eot_id, BUCKETS[-1], **bargs)
    val_plan = batches(Xv, a.tokens, 10 ** 6, world, pad=True)
    spe = len(batches(X, a.tokens, 0, world))          # 버킷별 배치 수는 섞는 시드와 무관
    max_iters = int(a.epochs * spe)
    say('# {} · {} · 칩 {}개 · 칩당 토큰 {:,} · epoch당 {:,}스텝 · 전체 {:,}스텝({} epoch) · lr {}→{} 워밍업 {} · 데이터 {:.0f}초'.format(
        time.strftime('%Y-%m-%d %H:%M'), a.run, world, a.tokens, spe, max_iters, a.epochs, a.lr, a.min_lr, a.warmup, time.time() - t0))

    def plan_of(epoch, cache={}):
        if epoch not in cache:
            cache.clear()
            cache[epoch] = batches(X, a.tokens, 1000 * epoch, world)
        return cache[epoch]

    start, best = 0, float('inf')
    last_path = os.path.join(OUT, 'last.pt')
    resume = None
    if a.resume and os.path.exists(last_path):
        resume = torch.load(last_path, map_location='cpu', weights_only=False)
        model.load_state_dict(resume['model'])
        start, best = resume['iter'], resume['best_val']
        assert resume.get('max_iters', max_iters) == max_iters, (resume.get('max_iters'), max_iters)
        say('재개: step {}부터 (best val {:.4f})'.format(start, best))

    # 이어 하기 체크포인트를 읽은 뒤에 바꾼다(저장본은 복소수 freqs_cis). 저장할 때는 model_sd()가 되돌린다
    model_v2.apply_rope = apply_rope_real
    model_v2.F = _FunctionalForTPU()
    model.freqs_cis = torch.view_as_real(model.freqs_cis).contiguous()

    def model_sd():
        d = model.state_dict()
        if 'freqs_cis' in d:
            d = dict(d)
            d['freqs_cis'] = torch.view_as_complex(d['freqs_cis'].detach().cpu().contiguous())
        return d

    if a.grad_ckpt:
        try:
            from torch_xla.utils.checkpoint import checkpoint     # XLA가 재계산을 지우지 않게 막는 판
        except ImportError:
            from torch.utils.checkpoint import checkpoint
        for blk in model.blocks:
            def wrap(orig):
                def f(x, fc, cache=None, pos=0):
                    if cache is None and torch.is_grad_enabled() and x.shape[1] >= a.grad_ckpt_min:
                        # torch_xla판은 reentrant만 받는다(11-27 실측: use_reentrant=False면 ValueError).
                        # 맥 CPU 시험도 같은 방식을 쓰도록 둘 다 True
                        return checkpoint(orig, x, fc, use_reentrant=True)
                    return orig(x, fc, cache, pos)
                return f
            blk.forward = wrap(blk.forward)
    model.to(device).train()
    decay = [q for n, q in model.named_parameters() if q.dim() >= 2 and 'tok_emb' not in n]
    nodecay = [q for n, q in model.named_parameters() if q.dim() < 2 or 'tok_emb' in n]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': 0.1}, {'params': nodecay, 'weight_decay': 0.0}],
                            lr=a.lr, betas=(0.9, 0.95))
    if resume is not None:
        opt.load_state_dict(resume['optimizer'])
        resume = None

    def lr_at(i):                               # train_sft.py와 같은 식
        if i < a.warmup:
            return a.lr * i / a.warmup
        r = (i - a.warmup) / max(1, max_iters - a.warmup)
        return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * r))

    dev = 'cpu' if a.cpu else 'xla'
    compiles = lambda: (met.metric_data('CompileTime') or [0])[0] if met else 0

    def mem():
        """칩 0의 사용·최대 메모리(GB). 체크포인트를 줄여도 되는지 다음 세션에서 정하려고 남긴다."""
        if not xm:
            return ''
        try:
            m = xm.get_memory_info(device)
            g = lambda k: m.get(k, 0) / 1e9
            return ' · 메모리 {:.1f}/{:.1f}GB(최대 {:.1f})'.format(g('bytes_used'), g('bytes_limit'), g('peak_bytes_used'))
        except Exception as e:
            return ' · 메모리 읽기 실패({})'.format(type(e).__name__)
    meta = {**base, 'cfg': cfg, 'special': special, 'tool_mode': 'auto', 'max_iters': max_iters}

    def cpu_sd(sd):
        return {k: v.detach().cpu() for k, v in sd.items()}

    def save_last(next_it):
        save_({**meta, 'model': model_sd(), 'optimizer': opt.state_dict(), 'iter': next_it, 'best_val': best}, last_path)
        say('  last.pt 저장 (다음 step {})'.format(next_it))

    def evaluate():
        model.eval()
        s = torch.zeros((), device=device); n = torch.zeros((), device=device)
        with torch.no_grad():
            for T, ix in val_plan:
                xb, yb = put(*tensors(Xv, Yv, T, ix, tok.eot_id))
                with torch.autocast(dev, dtype=torch.bfloat16):
                    logits, _ = model(xb)
                s += F.cross_entropy(logits.float().view(-1, logits.size(-1)), yb.view(-1), ignore_index=IGNORE, reduction='sum')
                n += (yb != IGNORE).sum()
                if xm:
                    xm.mark_step()
        model.train()
        return s.item() / max(1.0, n.item())

    t_start = t_save = t_win = time.time(); win_rows = win_tok = 0; loss_acc = []
    it = start
    while it < max_iters:
        e, k = divmod(it, spe)
        T, ix = plan_of(e)[k]
        xb, yb = tensors(X, Y, T, ix, tok.eot_id)
        win_rows += len(ix); win_tok += int((xb != tok.eot_id).sum())
        xb, yb = put(xb, yb)
        for g in opt.param_groups:
            g['lr'] = lr_at(it)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(dev, dtype=torch.bfloat16):
            logits, _ = model(xb)
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), yb.view(-1), ignore_index=IGNORE)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if xm:
            xm.mark_step()
        loss_acc.append(loss.detach())
        it += 1
        if it % a.eval_interval == 0 or it == max_iters:
            v = evaluate()
            say('step {:>6}  val {:.4f} (토큰 가중)  {:.1f}분'.format(it, v, (time.time() - t_start) / 60))
            if v < best:
                best = v
                save_({**meta, 'model': model_sd(), 'val': best, 'iter': it}, os.path.join(OUT, 'best.pt'))
        stop = save = False
        if it % a.log == 0 or it == max_iters:
            if xm:
                xm.wait_device_ops()
            mins = (time.time() - t_start) / 60
            stop = (bool(a.minutes) and mins > a.minutes) or a.stop_at == it
            save = (time.time() - t_save) / 60 > a.save_minutes
            nwin = len(loss_acc)
            l = torch.stack(loss_acc).float().mean().item(); loss_acc = []
            dt = time.time() - t_win
            say('STEP {:>6}/{} ep {:.2f} loss {:.4f} lr {:.1e} · {:.2f}초/스텝 · 칩당 {:.1f}행/초 · 전체 실토큰 {:,.0f}/초 · 컴파일 누적 {} · {:.1f}분'.format(
                it, max_iters, it / spe, l, lr_at(it - 1), dt / nwin, win_rows / world / dt,
                win_tok / dt, compiles(), mins) + ' · T{}'.format(T) + mem())
            t_win, win_rows, win_tok = time.time(), 0, 0
        if stop and it < max_iters:
            save_last(it)
            say('[시간 한도] step {}에서 멈춤 (--resume으로 이어감)'.format(it))
            break
        if save and it < max_iters:
            save_last(it); t_save = time.time()
    if it >= max_iters:
        save_({**meta, 'model': model_sd(), 'iter': it}, os.path.join(OUT, 'final.pt'))
        save_last(it)
        say('완료 · best val {:.4f} · {:.1f}분'.format(best, (time.time() - t_start) / 60))
    if master and met:
        print(met.short_metrics_report(), flush=True)
    say('TPU_RUN_END step {}/{}'.format(it, max_iters))


if __name__ == '__main__':
    run(args())
