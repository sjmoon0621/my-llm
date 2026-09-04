"""GGUF 변환 2단계 — 가중치 재배치 (검증 포함)

    .venv/bin/python -u src/gguf_remap.py --ckpt runs/04_260901_pre-trained_6.1M/best.pt

1단계(토크나이저)는 src/gguf_tokenizer_check.py에서 검증 완료.
이 스크립트는 우리 state_dict를 **llama.cpp의 `gpt2` 아키텍처 이름·모양**으로 옮기고,
옮긴 가중치로 순전파를 다시 계산해 **원본과 같은 logits가 나오는지 확인**한다.

────────────────────────────────────────────────────────────────
구조 차이 — 어텐션
────────────────────────────────────────────────────────────────
우리는 헤드마다 개별 Linear를 둔다 (읽기 쉬우라고):

    blocks.0.attn.heads.{0..7}.key.weight     각 (32, 256)
    blocks.0.attn.heads.{0..7}.query.weight
    blocks.0.attn.heads.{0..7}.value.weight

GPT-2는 Q·K·V를 **하나로 융합**한다:

    blk.0.attn_qkv.weight   (768, 256)  = [Q전체; K전체; V전체]

우리 forward가 `cat([h(x) for h in heads], dim=-1)`이므로
헤드 i의 출력은 [32i : 32i+32]에 놓인다. 융합 순서가 이와 같아야 한다.

────────────────────────────────────────────────────────────────
⚠️ 옮길 수 없는 것 — head.bias
────────────────────────────────────────────────────────────────
우리 출력층은 `nn.Linear(C, V)`라 **bias가 있다**(weight만 tok_emb와 묶었다).
GPT-2의 lm_head에는 bias가 없고, llama.cpp에도 넣을 자리가 없다.

-> 변환 시 **버려진다.** 이 스크립트가 그 영향을 측정한다.
   토큰별 logit을 일정하게 밀어주는 항이라, 크면 생성 분포가 달라진다.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_gpt import GPT                                      # noqa: E402


def remap(sd, cfg):
    """우리 state_dict -> llama.cpp gpt2 이름/모양.

    PyTorch Linear의 weight는 (out, in)이고 `x @ W.T`로 계산한다.
    llama.cpp도 (out, in)을 기대하므로 전치는 필요 없다.
    """
    L, H, C = cfg['n_layer'], cfg['n_head'], cfg['n_embd']
    hs = C // H
    out = {}

    out['token_embd.weight'] = sd['tok_emb.weight']
    out['position_embd.weight'] = sd['pos_emb.weight']
    out['output_norm.weight'] = sd['ln_f.weight']
    out['output_norm.bias'] = sd['ln_f.bias']
    out['output.weight'] = sd['tok_emb.weight']            # weight tying

    for i in range(L):
        p = 'blocks.{}.'.format(i)
        b = 'blk.{}.'.format(i)
        out[b + 'attn_norm.weight'] = sd[p + 'ln1.weight']
        out[b + 'attn_norm.bias'] = sd[p + 'ln1.bias']
        out[b + 'ffn_norm.weight'] = sd[p + 'ln2.weight']
        out[b + 'ffn_norm.bias'] = sd[p + 'ln2.bias']

        # 헤드별 Linear -> 융합 QKV. 순서는 [Q전체; K전체; V전체]
        q = torch.cat([sd['{}attn.heads.{}.query.weight'.format(p, h)] for h in range(H)], 0)
        k = torch.cat([sd['{}attn.heads.{}.key.weight'.format(p, h)] for h in range(H)], 0)
        v = torch.cat([sd['{}attn.heads.{}.value.weight'.format(p, h)] for h in range(H)], 0)
        assert q.shape == (H * hs, C), q.shape
        out[b + 'attn_qkv.weight'] = torch.cat([q, k, v], 0)   # (3C, C)
        out[b + 'attn_qkv.bias'] = torch.zeros(3 * C)          # 우리는 bias=False

        out[b + 'attn_output.weight'] = sd[p + 'attn.proj.weight']
        out[b + 'attn_output.bias'] = sd[p + 'attn.proj.bias']
        out[b + 'ffn_up.weight'] = sd[p + 'ffn.net.0.weight']
        out[b + 'ffn_up.bias'] = sd[p + 'ffn.net.0.bias']
        out[b + 'ffn_down.weight'] = sd[p + 'ffn.net.2.weight']
        out[b + 'ffn_down.bias'] = sd[p + 'ffn.net.2.bias']

    dropped = {k: v.shape for k, v in sd.items()
               if 'tril' not in k and k == 'head.bias'}
    return out, dropped


def gpt2_forward(t, cfg, idx):
    """재배치된 가중치만으로 순전파. llama.cpp gpt2 구현과 같은 방식."""
    import torch.nn.functional as F
    L, H, C = cfg['n_layer'], cfg['n_head'], cfg['n_embd']
    hs = C // H
    B, T = idx.shape

    x = t['token_embd.weight'][idx] + t['position_embd.weight'][:T]
    mask = torch.tril(torch.ones(T, T)).view(1, 1, T, T)

    for i in range(L):
        b = 'blk.{}.'.format(i)
        h = F.layer_norm(x, (C,), t[b + 'attn_norm.weight'], t[b + 'attn_norm.bias'])
        qkv = h @ t[b + 'attn_qkv.weight'].T + t[b + 'attn_qkv.bias']
        q, k, v = qkv.split(C, dim=2)
        q = q.view(B, T, H, hs).transpose(1, 2)
        k = k.view(B, T, H, hs).transpose(1, 2)
        v = v.view(B, T, H, hs).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * hs ** -0.5
        att = att.masked_fill(mask[:, :, :T, :T] == 0, float('-inf'))
        y = (F.softmax(att, dim=-1) @ v).transpose(1, 2).reshape(B, T, C)
        x = x + (y @ t[b + 'attn_output.weight'].T + t[b + 'attn_output.bias'])

        h = F.layer_norm(x, (C,), t[b + 'ffn_norm.weight'], t[b + 'ffn_norm.bias'])
        h = F.gelu(h @ t[b + 'ffn_up.weight'].T + t[b + 'ffn_up.bias'])
        x = x + (h @ t[b + 'ffn_down.weight'].T + t[b + 'ffn_down.bias'])

    x = F.layer_norm(x, (C,), t['output_norm.weight'], t['output_norm.bias'])
    return x @ t['output.weight'].T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='runs/04_260901_pre-trained_6.1M/best.pt')
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    cfg, sd = ck['cfg'], ck['model']
    print("{} · {}층 {}차원 {}헤드 · vocab {:,}".format(
        a.ckpt, cfg['n_layer'], cfg['n_embd'], cfg['n_head'], cfg['vocab_size']))

    t, dropped = remap(sd, cfg)
    n_src = sum(v.numel() for k, v in sd.items() if 'tril' not in k)
    n_dst = sum(v.numel() for k, v in t.items()) - t['output.weight'].numel()  # tying 중복 제외
    print("\n텐서 {} -> {} (tril 버퍼 제외)".format(
        len([k for k in sd if 'tril' not in k]), len(t)))
    print("파라미터 {:,} -> {:,}".format(n_src, n_dst))
    if dropped:
        print("버려진 것: {}".format(dropped))

    # ── 검증: 같은 logits가 나오는가
    torch.manual_seed(0)
    model = GPT(cfg, drop=0.0)
    model.load_state_dict(sd)
    model.eval()
    idx = torch.randint(0, cfg['vocab_size'], (2, 64))

    with torch.no_grad():
        ours, _ = model(idx)
        theirs = gpt2_forward(t, cfg, idx)

    has_bias = 'head.bias' in sd
    print("\n=== 검증 ===")
    if has_bias:
        # bias는 GGUF로 못 옮기므로, 그걸 뺀 것과 비교해야 재배치 자체를 검증할 수 있다
        d = (ours - sd['head.bias'] - theirs).abs().max().item()
        print("  head.bias 제외 시 최대 오차 : {:.3e}  {}".format(
            d, "✅ 재배치 정확" if d < 1e-3 else "❌ 불일치"))
        print("  head.bias 포함 시 최대 오차 : {:.3e}  ← 이만큼 손실된다".format(
            (ours - theirs).abs().max().item()))
        hb = sd['head.bias']
        print("\n=== 버려지는 head.bias ===")
        print("  절대값 평균 {:.4f} · 최대 {:.4f} · 표준편차 {:.4f}".format(
            hb.abs().mean(), hb.abs().max(), hb.std()))
        print("  logit 표준편차 대비 : {:.1%}".format((hb.std() / ours.std()).item()))
    else:
        d = (ours - theirs).abs().max().item()
        print("  최대 오차 : {:.3e}  {}".format(
            d, "✅ 일치" if d < 1e-3 else "❌ 불일치"))
        print("  **head_bias=False 모델 — 버려지는 것이 없다. 변환이 무손실이다.**")

    same = (ours.argmax(-1) == theirs.argmax(-1)).float().mean().item()
    print("\n  top-1 예측 일치율 : {:.2%}".format(same))
    ta = ours.topk(10, -1).indices.reshape(-1, 10)
    tb = theirs.topk(10, -1).indices.reshape(-1, 10)
    overlap = sum(len(set(x.tolist()) & set(y.tolist())) for x, y in zip(ta, tb))
    print("  top-10 겹침 : {:.1%}".format(overlap / ta.numel()))


if __name__ == '__main__':
    main()
