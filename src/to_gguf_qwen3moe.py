"""GPTv2MoE 체크포인트 -> GGUF (llama.cpp `qwen3moe` 아키텍처)

    .venv/bin/python -u src/to_gguf_qwen3moe.py \
        --ckpt runs/52_pilot_moe_75m/init_16e_k4_h384.pt \
        --name sj-moe-75m-pilot --quant q8_0 --meta

────────────────────────────────────────────────────────────────
설계 요약
────────────────────────────────────────────────────────────────
- Attention · QK-Norm · NEOX RoPE 재배치 규약은 `src/to_gguf_qwen3.py`와 같다.
- MoE 계층은 `llama.cpp`의 `qwen3moe` 스펙과 1:1 대응한다:
    blk.{i}.ffn_gate_inp.weight   (E, C)       — 라우터 (항상 F32 유지)
    blk.{i}.ffn_gate_exps.weight  (E, h_exp, C)— 3D SwiGLU Gate 전문가 스택
    blk.{i}.ffn_up_exps.weight    (E, h_exp, C)— 3D SwiGLU Up 전문가 스택
    blk.{i}.ffn_down_exps.weight  (E, C, h_exp)— 3D SwiGLU Down 전문가 스택
- 메타데이터: expert_count, expert_used_count, expert_feed_forward_length,
  expert_weights_norm, expert_gating_func=SOFTMAX를 명시한다.
- Aux-Loss-Free `expert_bias`는 GGUF에 저장하지 않으므로, cooldown 감쇠 후
  bias가 0에 수렴한 체크포인트에서 변환하는 것을 권장한다.
"""
import argparse
import json
import os
import sys

import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE                                              # noqa: E402
from model_moe import GPTv2MoE                                   # noqa: E402
from to_gguf_qwen3 import SPECIAL_NAMES, build_tokens, neox_perm # noqa: E402


def remap_qwen3moe(sd, cfg):
    H, C = int(cfg['n_head']), int(cfg['n_embd'])
    KV = int(cfg.get('n_kv_head') or H)
    hd = C // H
    P = neox_perm(hd)

    def rows(w, nh):
        return w.view(nh, hd, -1)[:, P, :].reshape(nh * hd, -1)

    tied = cfg.get('tie_emb', True)
    out = {
        'token_embd.weight': sd['tok_emb.weight'],
        'output_norm.weight': sd['norm_f.weight'],
        'output.weight': sd['tok_emb.weight'] if tied else sd['head.weight'],
    }
    max_bias = 0.0
    for i in range(int(cfg['n_layer'])):
        p, b = f'blocks.{i}.', f'blk.{i}.'
        out[b + 'attn_norm.weight'] = sd[p + 'n1.weight']
        out[b + 'ffn_norm.weight'] = sd[p + 'n2.weight']
        out[b + 'attn_q.weight'] = rows(sd[p + 'attn.wq.weight'], H)
        out[b + 'attn_k.weight'] = rows(sd[p + 'attn.wk.weight'], KV)
        out[b + 'attn_v.weight'] = sd[p + 'attn.wv.weight']
        out[b + 'attn_output.weight'] = sd[p + 'attn.wo.weight']
        if cfg.get('qk_norm'):
            out[b + 'attn_q_norm.weight'] = sd[p + 'attn.q_norm.weight'][P]
            out[b + 'attn_k_norm.weight'] = sd[p + 'attn.k_norm.weight'][P]
        out[b + 'ffn_gate_inp.weight'] = sd[p + 'ffn.router.weight']
        out[b + 'ffn_gate_exps.weight'] = sd[p + 'ffn.w_gate']
        out[b + 'ffn_up_exps.weight'] = sd[p + 'ffn.w_up']
        out[b + 'ffn_down_exps.weight'] = sd[p + 'ffn.w_down']
        if (p + 'ffn.expert_bias') in sd:
            max_bias = max(max_bias, float(sd[p + 'ffn.expert_bias'].abs().max()))
    if max_bias > 1e-4:
        print(f"경고: expert_bias 최댓값 {max_bias:.4f} (>1e-4) — GGUF qwen3moe는 bias를 쓰지 않습니다.")
    return out


def qwen3moe_forward(t, cfg, idx, eps=1e-6):
    """재배치된 GGUF 텐서만으로 qwen3moe 의미대로(NEOX RoPE + softmax-topK) 순전파."""
    L, H, C = int(cfg['n_layer']), int(cfg['n_head']), int(cfg['n_embd'])
    KV = int(cfg.get('n_kv_head') or H)
    K = int(cfg['top_k'])
    norm_w = bool(cfg.get('norm_topk_prob', True))
    theta = float(cfg.get('rope_theta', 10000.0))
    hd = C // H
    B, T = idx.shape

    def rms(x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w

    inv = 1.0 / (theta ** (torch.arange(0, hd, 2).float() / hd))
    ang = torch.outer(torch.arange(T).float(), inv)
    cos = torch.cat([ang.cos(), ang.cos()], -1).view(1, 1, T, hd)
    sin = torch.cat([ang.sin(), ang.sin()], -1).view(1, 1, T, hd)

    def rope(x):
        x1, x2 = x[..., :hd // 2], x[..., hd // 2:]
        return x * cos + torch.cat([-x2, x1], -1) * sin

    x = t['token_embd.weight'][idx]
    for i in range(L):
        b = f'blk.{i}.'
        h = rms(x, t[b + 'attn_norm.weight'])
        q = (h @ t[b + 'attn_q.weight'].T).view(B, T, H, hd).transpose(1, 2)
        k = (h @ t[b + 'attn_k.weight'].T).view(B, T, KV, hd).transpose(1, 2)
        v = (h @ t[b + 'attn_v.weight'].T).view(B, T, KV, hd).transpose(1, 2)
        if (b + 'attn_q_norm.weight') in t:
            q, k = rms(q, t[b + 'attn_q_norm.weight']), rms(k, t[b + 'attn_k_norm.weight'])
        q, k = rope(q), rope(k)
        if H // KV > 1:
            k = k.repeat_interleave(H // KV, dim=1)
            v = v.repeat_interleave(H // KV, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + (y.transpose(1, 2).reshape(B, T, C) @ t[b + 'attn_output.weight'].T)

        h = rms(x, t[b + 'ffn_norm.weight']).view(B * T, C)
        logits = h.float() @ t[b + 'ffn_gate_inp.weight'].float().T
        probs = F.softmax(logits, dim=-1)
        top_w, top_i = probs.topk(K, dim=-1)
        if norm_w:
            top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        wg = t[b + 'ffn_gate_exps.weight']
        wu = t[b + 'ffn_up_exps.weight']
        wd = t[b + 'ffn_down_exps.weight']
        out = torch.zeros_like(h)
        for slot in range(K):
            eids = top_i[:, slot]
            ws = top_w[:, slot].to(h.dtype).unsqueeze(-1)
            ye = (F.silu(torch.bmm(h.unsqueeze(1), wg[eids].transpose(1, 2)).squeeze(1))
                  * torch.bmm(h.unsqueeze(1), wu[eids].transpose(1, 2)).squeeze(1))
            ye = torch.bmm(ye.unsqueeze(1), wd[eids].transpose(1, 2)).squeeze(1)
            out = out + ye * ws
        x = x + out.view(B, T, C)
    return rms(x, t['output_norm.weight']) @ t['output.weight'].T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--out', default=None)
    ap.add_argument('--pre', default='gpt-2')
    ap.add_argument('--quant', default='f32', choices=['f32', 'f16', 'q8_0'])
    ap.add_argument('--meta', action='store_true', help='<이름>.meta.json 저장')
    a = ap.parse_args()
    import gguf

    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    cfg, sd, sp = ck['cfg'], ck['model'], ck.get('special') or {}
    sd = {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
    assert cfg.get('arch') == 'v2_moe' and cfg.get('qk_norm'), 'v2_moe + QK-Norm 체크포인트용'
    m = ck['tokenizer']
    tok = BPE([tuple(x) for x in m['merges']], list(m['vocab']))
    out_path = a.out or os.path.join(os.path.dirname(a.ckpt), a.name + '.gguf')

    L, H, C = int(cfg['n_layer']), int(cfg['n_head']), int(cfg['n_embd'])
    KV = int(cfg.get('n_kv_head') or H)
    E, K, h_exp = int(cfg['n_experts']), int(cfg['top_k']), int(cfg['expert_hidden'])
    print(f"입력 {a.ckpt} · {L}층 {C}차원 {H}헤드 · MoE {E}E top-{K} (h_exp={h_exp}) · vocab {cfg['vocab_size']:,}")

    t = remap_qwen3moe(sd, cfg)
    m_cfg = dict(cfg)
    m_cfg['use_static_capacity'] = False
    model = GPTv2MoE(m_cfg, drop=0.0, init_weights=False).eval()
    model.load_state_dict(sd)
    # GGUF는 expert_bias 없는 상태에서 검증 (cooldown 완료 기준 대조)
    for blk in model.blocks:
        blk.ffn.expert_bias.zero_()

    torch.manual_seed(0)
    idx = torch.randint(0, cfg['vocab_size'], (2, min(32, cfg['block_size'])))
    with torch.no_grad():
        ours, _ = model(idx)
        theirs = qwen3moe_forward(t, cfg, idx)
    d = float((ours - theirs).abs().max())
    same = float((ours.argmax(-1) == theirs.argmax(-1)).float().mean())
    print(f"재배치 검증 (NEOX + MoE): 최대오차 {d:.2e} · top1 {same:.1%} {'✅' if d < 1e-3 else '❌'}")
    if d >= 1e-3:
        raise SystemExit(1)

    tokens, merges = build_tokens(tok)
    n_aux = len(tokens) - len(tok.vocab)
    print(f"토크나이저: {len(tokens):,}개 (우리 {len(tok.vocab):,} + 보조 {n_aux:,}) · 병합 {len(merges):,}")
    if cfg.get('tie_emb', True):
        del t['output.weight']
    if n_aux:
        for k in ('token_embd.weight', 'output.weight'):
            if k in t:
                t[k] = torch.cat([t[k], t[k][0:1].repeat(n_aux, 1)], 0)

    w = gguf.GGUFWriter(out_path, 'qwen3moe')
    w.add_name(a.name)
    w.add_context_length(int(cfg['block_size']))
    w.add_embedding_length(C)
    w.add_block_count(L)
    w.add_feed_forward_length(h_exp)
    w.add_expert_feed_forward_length(h_exp)
    w.add_expert_count(E)
    w.add_expert_used_count(K)
    w.add_expert_weights_norm(bool(cfg.get('norm_topk_prob', True)))
    w.add_expert_gating_func(gguf.ExpertGatingFuncType.SOFTMAX)
    w.add_head_count(H)
    w.add_head_count_kv(KV)
    w.add_key_length(C // H)
    w.add_value_length(C // H)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_freq_base(float(cfg.get('rope_theta', 10000.0)))
    w.add_file_type({
        'f32': gguf.LlamaFileType.ALL_F32,
        'f16': gguf.LlamaFileType.MOSTLY_F16,
        'q8_0': gguf.LlamaFileType.MOSTLY_Q8_0,
    }[a.quant])
    w.add_tokenizer_model('gpt2')
    w.add_tokenizer_pre(a.pre)
    w.add_token_list(tokens)
    types = [gguf.TokenType.NORMAL] * len(tokens)
    for tid in [0, tok.eot_id] + [sp[k] for k in SPECIAL_NAMES if k in sp]:
        types[tid] = gguf.TokenType.CONTROL
    w.add_token_types(types)
    w.add_token_merges([f'{x} {y}' for x, y in merges])
    w.add_bos_token_id(tok.eot_id)
    w.add_eos_token_id(tok.eot_id)
    w.add_eot_token_id(tok.eot_id)
    w.add_add_bos_token(False)
    w.add_add_eos_token(False)

    for name, ten in t.items():
        arr = ten.contiguous().to(torch.float32).numpy()
        # 1D 정규화 가중치와 라우터 게이트(ffn_gate_inp)는 F32 유지
        if a.quant == 'f32' or arr.ndim < 2 or name.endswith('ffn_gate_inp.weight'):
            w.add_tensor(name, arr)
        else:
            qt = {'f16': gguf.GGMLQuantizationType.F16, 'q8_0': gguf.GGMLQuantizationType.Q8_0}[a.quant]
            w.add_tensor(name, gguf.quants.quantize(arr, qt), raw_dtype=qt)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"-> {out_path} ({os.path.getsize(out_path) / 1e6:.1f} MB)")

    if a.meta:
        n_params = sum(v.numel() for v in sd.values())
        with open(os.path.splitext(out_path)[0] + '.meta.json', 'w', encoding='utf-8') as f:
            json.dump({
                'cfg': cfg, 'special': sp, 'iter': ck.get('iter'), 'val': ck.get('val'),
                'tool_mode': ck.get('tool_mode'), 'think_mode': ck.get('think_mode'),
                'n_vocab_gguf': len(tokens), 'n_params': n_params,
                'tokenizer': {'kind': 'bpe', 'merges': [list(x) for x in m['merges']], 'vocab': list(m['vocab'])},
            }, f, ensure_ascii=False)


if __name__ == '__main__':
    main()
