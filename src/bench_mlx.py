"""MLX vs PyTorch MPS — v1·v2 두 아키텍처를 같은 조건으로 비교

    .venv/bin/python -u src/bench_mlx.py

**다른 훈련이 도는 중에는 재지 말 것.** run 08 중에 v2를 재서 1.42배 느리다고
잘못 보고한 적이 있다 (깨끗한 환경에서는 1.10배였다).

────────────────────────────────────────────────────────────────
왜 v1까지 재는가
────────────────────────────────────────────────────────────────
"MLX로 바꾸면 몇 배 빨라지나"는 **아키텍처마다 답이 다르다.**

  v1은 헤드마다 별도 Linear를 돌리고 어텐션을 손으로 쓴다 -> 작은 커널이 많다
  v2는 SDPA 한 방으로 융합한다                            -> 큰 커널이 적다

작은 커널이 많을수록 **실행 오버헤드(launch overhead)** 비중이 크고,
MLX의 지연 계산·커널 융합이 먹힐 여지도 크다.
따라서 v1에서 잰 배속을 v2에 그대로 옮기면 틀린다. 둘 다 재야 한다.

**공정성**: MLX v1도 PyTorch v1과 **똑같이** 헤드별 Linear + 수동 어텐션으로 짰다.
융합해서 짜면 프레임워크 차이가 아니라 구현 차이를 재게 된다.

────────────────────────────────────────────────────────────────
판단 기준
────────────────────────────────────────────────────────────────
포팅 비용: 훈련 스크립트 전면 재작성 · 체크포인트 호환 안 됨 · GGUF 경로 재확인
  2배 이상 -> 값어치가 있다
  1.2배 이하 -> 비용이 이득을 넘는다
"""
import time

CFG = dict(n_layer=6, n_embd=256, n_head=8, block_size=128, vocab_size=5214)
BATCH = 48
WARMUP, ITERS = 10, 30


# ══════════════════════════════════════════════════════ PyTorch
def bench_torch(cfg, dtype, arch):
    import os
    import sys

    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from model_v2 import GPTv2
    from train_gpt import GPT

    dev = 'mps'
    Model = GPTv2 if arch == 'v2' else GPT
    m = Model({**cfg, 'head_bias': False}, drop=0.0).to(dev)
    if dtype == 'fp16':
        m = m.half()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, betas=(0.9, 0.95))
    x = torch.randint(0, cfg['vocab_size'], (BATCH, cfg['block_size']), device=dev)
    y = torch.randint(0, cfg['vocab_size'], (BATCH, cfg['block_size']), device=dev)

    def step():
        _, loss = m(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    for _ in range(WARMUP):
        step()
    torch.mps.synchronize()
    t0 = time.time()
    for _ in range(ITERS):
        step()
    torch.mps.synchronize()
    dt = (time.time() - t0) / ITERS
    n = sum(p.numel() for p in m.parameters())
    del m, opt
    torch.mps.empty_cache()
    return n, dt


# ══════════════════════════════════════════════════════ MLX
def build_mlx(cfg, arch):
    import mlx.core as mx
    import mlx.nn as nn

    C, H, L, V, T = (cfg['n_embd'], cfg['n_head'], cfg['n_layer'],
                     cfg['vocab_size'], cfg['block_size'])
    hd = C // H

    # ── v1: 헤드별 Linear + 수동 어텐션 (PyTorch v1과 같은 구조)
    class HeadV1(nn.Module):
        def __init__(s):
            super().__init__()
            s.key = nn.Linear(C, hd, bias=False)
            s.query = nn.Linear(C, hd, bias=False)
            s.value = nn.Linear(C, hd, bias=False)

        def __call__(s, x, mask):
            k, q = s.key(x), s.query(x)
            wei = (q @ k.transpose(0, 2, 1)) * (hd ** -0.5)
            return mx.softmax(wei + mask, -1) @ s.value(x)

    class BlockV1(nn.Module):
        def __init__(s):
            super().__init__()
            s.ln1, s.ln2 = nn.LayerNorm(C), nn.LayerNorm(C)
            s.heads = [HeadV1() for _ in range(H)]
            s.proj = nn.Linear(C, C)
            s.fc1, s.fc2 = nn.Linear(C, 4 * C), nn.Linear(4 * C, C)

        def __call__(s, x, mask, _rope):
            h = s.ln1(x)
            x = x + s.proj(mx.concatenate([hh(h, mask) for hh in s.heads], -1))
            return x + s.fc2(nn.gelu(s.fc1(s.ln2(x))))

    # ── v2: RMSNorm + RoPE + SwiGLU + SDPA
    class RMSNorm(nn.Module):
        def __init__(s, d):
            super().__init__()
            s.weight = mx.ones((d,))

        def __call__(s, x):
            return s.weight * x * mx.rsqrt(mx.mean(x * x, -1, keepdims=True) + 1e-6)

    class BlockV2(nn.Module):
        def __init__(s):
            super().__init__()
            s.n1, s.n2 = RMSNorm(C), RMSNorm(C)
            s.wq = nn.Linear(C, C, bias=False)
            s.wk = nn.Linear(C, C, bias=False)
            s.wv = nn.Linear(C, C, bias=False)
            s.wo = nn.Linear(C, C, bias=False)
            h = 64 * ((int(2 * (4 * C) / 3) + 63) // 64)
            s.w_gate = nn.Linear(C, h, bias=False)
            s.w_up = nn.Linear(C, h, bias=False)
            s.w_down = nn.Linear(h, C, bias=False)

        def __call__(s, x, mask, rope):
            B, t, _ = x.shape
            h = s.n1(x)
            q = rope(s.wq(h).reshape(B, t, H, hd).transpose(0, 2, 1, 3))
            k = rope(s.wk(h).reshape(B, t, H, hd).transpose(0, 2, 1, 3))
            v = s.wv(h).reshape(B, t, H, hd).transpose(0, 2, 1, 3)
            o = mx.fast.scaled_dot_product_attention(q, k, v, scale=hd ** -0.5, mask=mask)
            x = x + s.wo(o.transpose(0, 2, 1, 3).reshape(B, t, C))
            h = s.n2(x)
            return x + s.w_down(nn.silu(s.w_gate(h)) * s.w_up(h))

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.v1 = arch == 'v1'
            s.emb = nn.Embedding(V, C)
            s.blocks = [(BlockV1 if s.v1 else BlockV2)() for _ in range(L)]
            if s.v1:
                s.pos = nn.Embedding(T, C)            # 학습되는 위치 임베딩
                s.nf = nn.LayerNorm(C)
                s.rope = None
            else:
                s.nf = RMSNorm(C)
                s.rope = nn.RoPE(hd, traditional=False, base=10000)

        def __call__(s, idx, tgt):
            t = idx.shape[1]
            x = s.emb(idx)
            if s.v1:
                x = x + s.pos(mx.arange(t))
            mask = nn.MultiHeadAttention.create_additive_causal_mask(t).astype(x.dtype)
            for b in s.blocks:
                x = b(x, mask, s.rope)
            logits = s.nf(x) @ s.emb.weight.T          # weight tying
            return mx.mean(nn.losses.cross_entropy(
                logits.reshape(-1, V).astype(mx.float32), tgt.reshape(-1)))

    return Net()


def bench_mlx(cfg, dtype, arch):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    m = build_mlx(cfg, arch)
    if dtype == 'fp16':
        m.set_dtype(mx.float16)
    mx.eval(m.parameters())
    opt = optim.AdamW(learning_rate=3e-4, betas=[0.9, 0.95])
    loss_and_grad = nn.value_and_grad(m, m.__call__)
    x = mx.random.randint(0, cfg['vocab_size'], (BATCH, cfg['block_size']))
    y = mx.random.randint(0, cfg['vocab_size'], (BATCH, cfg['block_size']))

    def step():
        loss, grads = loss_and_grad(x, y)
        opt.update(m, grads)
        mx.eval(m.parameters(), opt.state, loss)

    for _ in range(WARMUP):
        step()
    t0 = time.time()
    for _ in range(ITERS):
        step()
    dt = (time.time() - t0) / ITERS
    n = sum(v.size for _, v in nn.utils.tree_flatten(m.parameters()))
    return n, dt


if __name__ == '__main__':
    tok_per_step = BATCH * CFG['block_size']
    print("모델 {}층 {}차원 {}헤드 · vocab {:,} · 배치 {}x{}".format(
        CFG['n_layer'], CFG['n_embd'], CFG['n_head'],
        CFG['vocab_size'], BATCH, CFG['block_size']))
    print("워밍업 {} · 측정 {}회\n".format(WARMUP, ITERS))
    print("{:<10}{:<10}{:<7}{:>10}{:>9}{:>11}{:>10}".format(
        "아키텍처", "프레임워크", "dtype", "파라미터", "ms/step", "tok/s", "TFLOPS"))
    print("-" * 68)

    res = {}
    for arch in ('v1', 'v2'):
        for fw, fn in (("PyTorch", bench_torch), ("MLX", bench_mlx)):
            for dt in ('fp32', 'fp16'):
                key = (arch, fw, dt)
                try:
                    n, sec = fn(CFG, dt, arch)
                    tps = tok_per_step / sec
                    res[key] = (tps, 6 * n * tps / 1e12)
                    print("{:<11}{:<12}{:<8}{:>8.2f}M{:>9.0f}{:>11,.0f}{:>10.3f}".format(
                        arch, fw, dt, n / 1e6, sec * 1000, tps, res[key][1]))
                except Exception as e:
                    print("{:<11}{:<12}{:<8}실패: {}".format(arch, fw, dt, str(e)[:34]))
        print()

    # ── 요약
    print("=" * 68)
    print("{:<28}{:>13}{:>13}{:>13}".format("", "PyTorch fp32", "MLX fp32", "MLX fp16"))
    print("-" * 68)
    for arch in ('v1', 'v2'):
        base = res.get((arch, "PyTorch", 'fp32'), (None,))[0]
        if base is None:
            continue
        row = [res.get((arch, f, d), (None,))[0] for f, d in
               (("PyTorch", 'fp32'), ("MLX", 'fp32'), ("MLX", 'fp16'))]
        print("{:<28}{}".format(
            "{} · PyTorch fp32 대비".format(arch),
            "".join("{:>13}".format("{:.2f}x".format(v / base) if v else "—") for v in row)))

    b1 = res.get(('v1', "PyTorch", 'fp32'), (None,))[0]
    b2 = res.get(('v2', "PyTorch", 'fp32'), (None,))[0]
    if b1 and b2:
        print("\nPyTorch 안에서 v1 -> v2 : {:.2f}x  (아키텍처만 바꿔 얻은 것)".format(b2 / b1))
    best = max(res.values(), key=lambda v: v[0]) if res else None
    if best:
        print("최고 실효 {:.3f} TFLOPS · M1 이론 최대 2.6 대비 활용률 {:.0f}%".format(
            best[1], best[1] / 2.6 * 100))
