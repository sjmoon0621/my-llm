"""MLX 엔진이 PyTorch 엔진과 **같은 계산을 하는지** 수치로 검증

    .venv/bin/python src/mlx_engine/test_equiv.py

같은 가중치를 양쪽에 넣고 logits를 비교한다. 이게 통과해야
"MLX로 훈련해서 PyTorch로 내보낸다"는 계획이 성립한다.

특히 **RoPE 규약**(interleaved vs split-half)을 잡기 위한 테스트다.
파라미터가 0개라 모양 검사로는 안 잡히고, 틀려도 loss가 조금 나쁠 뿐이라
훈련을 다 돌린 뒤에야 이상함을 느끼게 된다.
"""
import os
import sys

import mlx.core as mx
import mlx.nn as mnn
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from mlx_engine.convert import torch_to_mlx                     # noqa: E402
from mlx_engine.model import GPTv2 as MLXGPT                    # noqa: E402
from model_v2 import GPTv2 as TorchGPT                          # noqa: E402

CFGS = [
    dict(n_layer=2, n_embd=64, n_head=4, block_size=32, vocab_size=100, head_bias=False),
    dict(n_layer=6, n_embd=256, n_head=8, block_size=128, vocab_size=5214, head_bias=False),
    dict(n_layer=4, n_embd=128, n_head=8, block_size=64, vocab_size=512,
         head_bias=False, n_kv_head=2),                          # GQA
]


def check(cfg):
    torch.manual_seed(0)
    tm = TorchGPT(cfg, drop=0.0).eval()
    w, _ = torch_to_mlx({'model': tm.state_dict()})

    mm = MLXGPT(cfg, drop=0.0)
    mm.update(mnn.utils.tree_unflatten([(k, mx.array(v)) for k, v in w.items()]))
    mx.eval(mm.parameters())

    B, T = 2, min(cfg['block_size'], 48)
    idx = np.random.randint(0, cfg['vocab_size'], (B, T))
    with torch.no_grad():
        a = tm(torch.from_numpy(idx))[0].numpy()
    b = np.array(mm(mx.array(idx)).astype(mx.float32))

    diff = np.abs(a - b).max()
    rel = diff / max(np.abs(a).max(), 1e-9)
    top1 = (a.argmax(-1) == b.argmax(-1)).mean()
    ta = np.argsort(-a, -1)[..., :10]
    tb = np.argsort(-b, -1)[..., :10]
    ov = np.mean([len(set(x) & set(y)) / 10
                  for x, y in zip(ta.reshape(-1, 10), tb.reshape(-1, 10))])
    ok = rel < 2e-3 and top1 > 0.99
    print("  {:<34}최대오차 {:.2e} (상대 {:.1e}) · top1 {:.1%} · top10 {:.0%}  {}".format(
        "{}층 {}차원{}".format(cfg['n_layer'], cfg['n_embd'],
                             " GQA{}".format(cfg['n_kv_head']) if cfg.get('n_kv_head') else ""),
        diff, rel, top1, ov, "✅" if ok else "❌"))
    return ok


def rope_sanity():
    """규약을 일부러 틀리게 했을 때 이 테스트가 정말 잡아내는지 확인.

    ⚠️ **절대 임계값으로 판정하면 안 된다.** 실측:

        올바른 규약   최대오차 5.96e-07
        틀린 규약     최대오차 4.24e-03   <- top-1 예측은 여전히 100% 일치

    난수 가중치는 방향이 등방적이라 회전 규약을 바꿔도 **순위가 거의 안 뒤집힌다.**
    그래서 "top1이 100%니까 같다"는 판정은 이 버그를 통과시킨다.
    훈련된 가중치에서는 훨씬 크게 벌어지지만, 그때는 이미 며칠을 버린 뒤다.

    -> 정상 오차 **대비 비율**로 본다. 7,000배 차이는 잡음이 아니다.
    """
    cfg = CFGS[0]
    torch.manual_seed(0)
    tm = TorchGPT(cfg, drop=0.0).eval()
    w, _ = torch_to_mlx({'model': tm.state_dict()})
    mm = MLXGPT(cfg, drop=0.0)
    mm.update(mnn.utils.tree_unflatten([(k, mx.array(v)) for k, v in w.items()]))
    for blk in mm.blocks:                       # 일부러 틀린 규약으로 바꾼다
        blk.attn.rope = mnn.RoPE(cfg['n_embd'] // cfg['n_head'],
                                 traditional=False, base=10000)
    mx.eval(mm.parameters())
    idx = np.random.randint(0, cfg['vocab_size'], (2, 32))
    with torch.no_grad():
        a = tm(torch.from_numpy(idx))[0].numpy()
    b = np.array(mm(mx.array(idx)).astype(mx.float32))
    d = np.abs(a - b).max()

    # 올바른 규약에서의 오차(부동소수점 잡음)를 기준선으로 삼는다
    mm2 = MLXGPT(cfg, drop=0.0)
    mm2.update(mnn.utils.tree_unflatten([(k, mx.array(v)) for k, v in w.items()]))
    mx.eval(mm2.parameters())
    base = np.abs(a - np.array(mm2(mx.array(idx)).astype(mx.float32))).max()

    ratio = d / max(base, 1e-12)
    print("  {:<34}오차 {:.2e} · 정상({:.2e})의 {:,.0f}배 · top1 {:.1%}".format(
        "traditional=False (틀린 규약)", d, base, ratio,
        (a.argmax(-1) == b.argmax(-1)).mean()))
    print("  {:<34}{}".format(
        "", "✅ 비율로 판정하면 잡아냄 (top1만 봤다면 놓쳤다)"
            if ratio > 100 else "❌ 테스트가 무력함"))
    return ratio > 100


if __name__ == '__main__':
    print("=== PyTorch vs MLX 동등성 ===")
    ok = all([check(c) for c in CFGS])
    print("\n=== 테스트 자체의 민감도 ===")
    ok &= rope_sanity()
    print("\n{}".format("✅ 전부 통과 — MLX 엔진은 PyTorch와 같은 계산을 한다"
                        if ok else "❌ 실패 — 변환·규약을 다시 봐야 한다"))
    sys.exit(0 if ok else 1)
