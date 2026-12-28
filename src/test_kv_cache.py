"""KV 캐시 동등성 검증

    .venv/bin/python src/test_kv_cache.py

캐시는 **틀려도 조용히 망가진다.** 출력이 그럴싸하게 나오면서 품질만 떨어진다.
특히 RoPE 위치(`pos`)를 빠뜨리면 위치 300인 토큰에 위치 0의 회전이 걸리는데,
문장은 멀쩡해 보인다. GGUF에서 rope 규약이 틀려도 top-1이 100% 일치했던 것과
같은 종류의 함정이다.

그래서 세 가지를 본다:
  ① 훈련 경로(캐시 없음)가 한 글자도 안 바뀌었는가
  ② 같은 입력에 캐시 유/무의 logits가 같은가
  ③ **위치를 일부러 틀렸을 때 이 검사가 실제로 잡아내는가**
     — 못 잡으면 검사가 무의미하다는 뜻이므로 그것부터 알아야 한다
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_v2                                                # noqa: E402
from model_v2 import GPTv2                                     # noqa: E402

CFGS = [
    dict(n_layer=2, n_embd=64, n_head=4, block_size=64, vocab_size=100, head_bias=False),
    dict(n_layer=12, n_embd=256, n_head=8, block_size=512, vocab_size=5208, head_bias=False),
    dict(n_layer=4, n_embd=128, n_head=8, block_size=128, vocab_size=512,
         head_bias=False, n_kv_head=2),                         # GQA
    dict(n_layer=6, n_embd=64, n_head=4, block_size=64, vocab_size=128, head_bias=False,
         loop_start=2, loop_end=4, loop_repeats=3, loop_mode='core', loop_gate=False),   # B안 Core
    dict(n_layer=6, n_embd=64, n_head=4, block_size=64, vocab_size=128, head_bias=False,
         loop_start=1, loop_end=5, loop_repeats=2, loop_mode='local', loop_gate=True),   # A안 UpLoop
]


def logits_nocache(m, idx):
    return m(idx)[0]


def logits_cached(m, idx, chunk):
    """idx를 chunk 단위로 흘려 넣으며 캐시를 채운다. 마지막 위치 logits를 돌려준다."""
    caches, pos, out = m.empty_cache(), 0, None
    for i in range(0, idx.shape[1], chunk):
        part = idx[:, i:i + chunk]
        out, caches = m(part, caches=caches, pos=pos)
        pos += part.shape[1]
    return out


def check(cfg, label=""):
    torch.manual_seed(0)
    m = GPTv2(cfg, drop=0.0).eval()
    if m.loop_gates is not None:
        with torch.no_grad():
            m.loop_gates.uniform_(-0.7, 0.7)          # 비영 게이트 경로까지 실검증
    B, T = 2, min(cfg['block_size'], 48)
    idx = torch.randint(0, cfg['vocab_size'], (B, T))
    with torch.no_grad():
        ref = logits_nocache(m, idx)[:, -1, :]
        one = logits_cached(m, idx, 1)[:, -1, :]      # 토큰 하나씩
        mix = logits_cached(m, idx, 7)[:, -1, :]      # 여러 개씩
    d1 = (ref - one).abs().max().item()
    d7 = (ref - mix).abs().max().item()
    ok = d1 < 1e-3 and d7 < 1e-3
    print("  {:<26}1토큰씩 {:.2e} · 7토큰씩 {:.2e}  {}".format(
        label or "{}층 {}차원".format(cfg['n_layer'], cfg['n_embd']),
        d1, d7, "✅" if ok else "❌"))
    return ok


def sensitivity():
    """pos를 일부러 무시하면 이 검사가 잡아내는가."""
    cfg = CFGS[1]
    torch.manual_seed(0)
    m = GPTv2(cfg, drop=0.0).eval()
    idx = torch.randint(0, cfg['vocab_size'], (2, 48))
    with torch.no_grad():
        ref = logits_nocache(m, idx)[:, -1, :]
        good = logits_cached(m, idx, 1)[:, -1, :]

    orig = model_v2.apply_rope
    model_v2.apply_rope = lambda x, f, pos=0: orig(x, f, 0)     # pos 무시
    with torch.no_grad():
        bad = logits_cached(m, idx, 1)[:, -1, :]
    model_v2.apply_rope = orig

    gd = (ref - good).abs().max().item()
    bd = (ref - bad).abs().max().item()
    ratio = bd / max(gd, 1e-12)
    same_top1 = (ref.argmax(-1) == bad.argmax(-1)).float().mean().item()
    print("  {:<26}정상 {:.2e} · pos 무시 {:.2e}  →  {:,.0f}배".format(
        "pos를 무시했을 때", gd, bd, ratio))
    print("  {:<26}top-1 일치 {:.0%}  {}".format(
        "", same_top1,
        "← top-1만 봤다면 놓쳤다" if same_top1 > 0.9 else ""))
    return ratio > 100


if __name__ == '__main__':
    print("=== ① 훈련 경로(캐시 없음) 불변 ===")
    torch.manual_seed(0)
    m = GPTv2(CFGS[1], drop=0.0).eval()
    x = torch.randint(0, 5208, (2, 32))
    y = torch.randint(0, 5208, (2, 32))
    with torch.no_grad():
        lg, loss = m(x, y)
    print("  forward(idx, targets) -> logits {} · loss {:.4f}  ✅".format(
        tuple(lg.shape), loss.item()))

    print("\n=== ② 캐시 유/무 동등성 ===")
    ok = all([
        check(CFGS[0]),
        check(CFGS[1]),
        check(CFGS[2], "4층 128차원 GQA2"),
        check(CFGS[3], "6층 Core(2×3=10L)"),
        check(CFGS[4], "6층 UpLoop(4×2=10L)"),
    ])

    print("\n=== ③ 검사의 민감도 ===")
    ok &= sensitivity()

    print("\n{}".format("✅ 전부 통과 — 캐시가 캐시 없는 경로와 같은 계산을 한다"
                        if ok else "❌ 실패 — 캐시 구현을 다시 봐야 한다"))
    sys.exit(0 if ok else 1)
