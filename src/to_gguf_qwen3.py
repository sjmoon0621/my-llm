"""v2 + QK-Norm 체크포인트(run25~) -> GGUF (llama.cpp `qwen3` 아키텍처)

    .venv/bin/python -u src/to_gguf_qwen3.py --ckpt runs/26_sft-tool-forced_75M/best.pt --name sj-0.7.1simft

────────────────────────────────────────────────────────────────
왜 to_gguf_v2.py(llama)로는 안 되나
────────────────────────────────────────────────────────────────
run25부터 헤드별 QK-Norm(q·k를 head_dim 위에서 RMSNorm한 뒤 RoPE)을 쓴다. llama 아키텍처에는 그 자리가
없어서 그대로 내보내면 **q_norm·k_norm이 조용히 빠진다.** llama.cpp에서 같은 계산을 하는 게 `qwen3`이다:
attn_q_norm·attn_k_norm을 헤드마다, RoPE 전에 적용한다. bias 없음·SwiGLU·RMSNorm도 같다.

────────────────────────────────────────────────────────────────
RoPE 규약 — 가중치 재배열
────────────────────────────────────────────────────────────────
우리는 인접 쌍 (x0,x1)(x2,x3)… 을 회전시킨다 (NORM). llama.cpp의 qwen3는 절반 나누기 (x_i, x_{i+hd/2}) (NEOX).
그래서 q·k 투영의 **출력 행을 헤드 안에서** [0,2,4,…,hd-2, 1,3,…,hd-1] 순서로 바꾼다. 그러면 쌍 i=(2i,2i+1)이
(i, i+hd/2) 자리로 가서 NEOX 회전이 우리 회전과 같아진다. q·k 내적은 같은 순열이면 불변이고,
q_norm·k_norm 가중치도 같은 순열로 바꾸면 RMSNorm(순열에 불변인 rms × 원소별 가중치)도 그대로다.
v는 건드리지 않는다.

────────────────────────────────────────────────────────────────
토크나이저 — 바이트 폴백 토큰을 진짜 바이트로
────────────────────────────────────────────────────────────────
gguf_tokenizer_check.build_byte_level은 우리 토큰을 GPT-2 바이트 표현으로 옮기는데, v5~의 바이트 폴백 토큰
`<0xEA>`를 **글자 "<0xEA>"로** 옮긴다. 그러면 llama.cpp가 어휘에 없는 글자를 바이트로 쪼갤 때 학습된 바이트 토큰이
아니라 보조 토큰(임베딩 = <unk> 복사)을 쓴다. 여기서는 바이트 폴백 토큰 자리에 **그 바이트의 GPT-2 표현을 그대로**
넣는다. 단 ASCII처럼 같은 표현이 이미 일반 토큰으로 있는 바이트는 일반 토큰이 이긴다(우리 인코더도 어휘에 있는
글자는 바이트로 안 쪼갠다) — 그 바이트 토큰 자리는 도달 불가능한 자리표시로 남긴다.
"""
import argparse
import json
import os
import sys

import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE, BYTE_TOK                                  # noqa: E402
from gguf_tokenizer_check import BE, to_bytes_repr             # noqa: E402

SPECIAL_NAMES = ('user', 'assistant', 'system', 'think', 'tool', 'result', 'end')


def neox_perm(hd):
    return torch.cat([torch.arange(0, hd, 2), torch.arange(1, hd, 2)])


def remap_qwen3(sd, cfg):
    H, C = cfg['n_head'], cfg['n_embd']
    KV = cfg.get('n_kv_head') or H
    hd = C // H
    P = neox_perm(hd)

    def rows(w, nh):                                # (nh*hd, C) → 헤드 안에서 행 순열
        return w.view(nh, hd, -1)[:, P, :].reshape(nh * hd, -1)

    tied = cfg.get('tie_emb', True)
    out = {
        'token_embd.weight': sd['tok_emb.weight'],
        'output_norm.weight': sd['norm_f.weight'],
        'output.weight': sd['tok_emb.weight'] if tied else sd['head.weight'],
    }
    for i in range(cfg['n_layer']):
        p, b = 'blocks.{}.'.format(i), 'blk.{}.'.format(i)
        out[b + 'attn_norm.weight'] = sd[p + 'n1.weight']
        out[b + 'ffn_norm.weight'] = sd[p + 'n2.weight']
        out[b + 'attn_q.weight'] = rows(sd[p + 'attn.wq.weight'], H)
        out[b + 'attn_k.weight'] = rows(sd[p + 'attn.wk.weight'], KV)
        out[b + 'attn_v.weight'] = sd[p + 'attn.wv.weight']
        out[b + 'attn_output.weight'] = sd[p + 'attn.wo.weight']
        out[b + 'attn_q_norm.weight'] = sd[p + 'attn.q_norm.weight'][P]
        out[b + 'attn_k_norm.weight'] = sd[p + 'attn.k_norm.weight'][P]
        out[b + 'ffn_gate.weight'] = sd[p + 'ffn.w_gate.weight']
        out[b + 'ffn_up.weight'] = sd[p + 'ffn.w_up.weight']
        out[b + 'ffn_down.weight'] = sd[p + 'ffn.w_down.weight']
    return out


def qwen3_forward(t, cfg, idx, eps=1e-6, theta=10000.0):
    """재배치된 텐서만으로, llama.cpp qwen3의 의미대로 (QK-Norm → NEOX RoPE) 순전파."""
    L, H, C = cfg['n_layer'], cfg['n_head'], cfg['n_embd']
    KV = cfg.get('n_kv_head') or H
    hd = C // H
    B, T = idx.shape

    def rms(x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w

    inv = 1.0 / (theta ** (torch.arange(0, hd, 2).float() / hd))
    ang = torch.outer(torch.arange(T).float(), inv)            # (T, hd/2)
    cos = torch.cat([ang.cos(), ang.cos()], -1).view(1, 1, T, hd)
    sin = torch.cat([ang.sin(), ang.sin()], -1).view(1, 1, T, hd)

    def rope(x):                                               # NEOX: rotate_half
        x1, x2 = x[..., :hd // 2], x[..., hd // 2:]
        return x * cos + torch.cat([-x2, x1], -1) * sin

    x = t['token_embd.weight'][idx]
    for i in range(L):
        b = 'blk.{}.'.format(i)
        h = rms(x, t[b + 'attn_norm.weight'])
        q = (h @ t[b + 'attn_q.weight'].T).view(B, T, H, hd).transpose(1, 2)
        k = (h @ t[b + 'attn_k.weight'].T).view(B, T, KV, hd).transpose(1, 2)
        v = (h @ t[b + 'attn_v.weight'].T).view(B, T, KV, hd).transpose(1, 2)
        q, k = rms(q, t[b + 'attn_q_norm.weight']), rms(k, t[b + 'attn_k_norm.weight'])
        q, k = rope(q), rope(k)
        if H // KV > 1:
            k = k.repeat_interleave(H // KV, dim=1)
            v = v.repeat_interleave(H // KV, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + (y.transpose(1, 2).reshape(B, T, C) @ t[b + 'attn_output.weight'].T)
        h = rms(x, t[b + 'ffn_norm.weight'])
        g = F.silu(h @ t[b + 'ffn_gate.weight'].T) * (h @ t[b + 'ffn_up.weight'].T)
        x = x + (g @ t[b + 'ffn_down.weight'].T)
    return rms(x, t['output_norm.weight']) @ t['output.weight'].T


def build_tokens(tok):
    """우리 어휘 → GPT-2 바이트 표현 토큰 목록 + 병합. 바이트 폴백 토큰은 진짜 바이트로."""
    byte_val = {t: b for b, t in enumerate(BYTE_TOK)}
    tokens = [to_bytes_repr(t) if t not in byte_val else None for t in tok.vocab]
    taken = {t for t in tokens if t is not None}
    for i, t in enumerate(tok.vocab):
        if t in byte_val:
            r = BE[byte_val[t]]
            tokens[i] = r if r not in taken else '<byte-unused-{:02X}>'.format(byte_val[t])
            taken.add(tokens[i])
    index = {t: i for i, t in enumerate(tokens)}
    aux, merges, seen = [], [], set()

    def ensure(t):
        if t not in index:
            index[t] = len(tokens) + len(aux); aux.append(t)

    def add_merge(a, b):
        if (a, b) not in seen:
            seen.add((a, b)); merges.append((a, b))

    for b in range(256):
        ensure(BE[b])                     # 바이트 폴백 v5~면 이미 전부 있어 보조가 안 생긴다
    for ch in [t for t in tok.vocab if len(t) == 1]:
        parts = [BE[b] for b in ch.encode('utf-8')]
        cur = parts[0]
        for nxt in parts[1:]:
            add_merge(cur, nxt); ensure(cur + nxt); cur = cur + nxt
    for a, b in tok.merges:
        add_merge(to_bytes_repr(a), to_bytes_repr(b))
    return tokens + aux, merges


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--out')
    ap.add_argument('--pre', default='gpt-2')
    ap.add_argument('--quant', default='f32', choices=['f32', 'f16', 'q8_0'])
    ap.add_argument('--meta', action='store_true', help='하네스 GGUF 엔진용 <이름>.meta.json (토크나이저·특수 토큰·cfg)도 쓴다')
    a = ap.parse_args()
    import gguf
    from model_v2 import GPTv2

    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    cfg, sd, sp = ck['cfg'], ck['model'], ck.get('special') or {}
    sd = {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
    assert cfg.get('arch') == 'v2' and cfg.get('qk_norm'), 'QK-Norm v2 체크포인트용 (아니면 to_gguf_v2.py)'
    m = ck['tokenizer']
    tok = BPE([tuple(x) for x in m['merges']], list(m['vocab']))
    out_path = a.out or os.path.join(os.path.dirname(a.ckpt), a.name + '.gguf')
    H, C = cfg['n_head'], cfg['n_embd']
    KV = cfg.get('n_kv_head') or H
    print('입력 {} · {}층 {}차원 {}헤드 · vocab {:,} · block {} · tie {}'.format(
        a.ckpt, cfg['n_layer'], C, H, cfg['vocab_size'], cfg['block_size'], cfg.get('tie_emb', True)))

    t = remap_qwen3(sd, cfg)
    model = GPTv2(cfg, drop=0.0); model.load_state_dict(sd); model.eval()
    torch.manual_seed(0)
    idx = torch.randint(0, cfg['vocab_size'], (2, 64))
    with torch.no_grad():
        ours, _ = model(idx)
        theirs = qwen3_forward(t, cfg, idx)
    d = (ours - theirs).abs().max().item()
    same = (ours.argmax(-1) == theirs.argmax(-1)).float().mean().item()
    print('재배치 검증 (NEOX 순열 포함): 최대오차 {:.2e} · top1 {:.1%} {}'.format(d, same, '✅' if d < 1e-3 else '❌'))
    if d >= 1e-3:
        raise SystemExit(1)

    tokens, merges = build_tokens(tok)
    n_aux = len(tokens) - len(tok.vocab)
    print('토크나이저: {:,}개 (우리 {:,} + 보조 {:,}) · 병합 {:,}'.format(len(tokens), len(tok.vocab), n_aux, len(merges)))
    if cfg.get('tie_emb', True):         # 공유 가중치는 한 벌만 — output이 없으면 llama.cpp qwen3가 token_embd를 쓴다
        del t['output.weight']
    if n_aux:                            # 보조 토큰(바이트 중간 조립물) 임베딩 = <unk> 행
        for k in ('token_embd.weight', 'output.weight'):
            if k in t:
                t[k] = torch.cat([t[k], t[k][0:1].repeat(n_aux, 1)], 0)

    w = gguf.GGUFWriter(out_path, 'qwen3')
    w.add_name(a.name)
    w.add_context_length(cfg['block_size'])
    w.add_embedding_length(C)
    w.add_block_count(cfg['n_layer'])
    w.add_feed_forward_length(t['blk.0.ffn_gate.weight'].shape[0])
    w.add_head_count(H)
    w.add_head_count_kv(KV)
    w.add_key_length(C // H)
    w.add_value_length(C // H)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_freq_base(10000.0)
    w.add_file_type({'f32': gguf.LlamaFileType.ALL_F32, 'f16': gguf.LlamaFileType.MOSTLY_F16,
                     'q8_0': gguf.LlamaFileType.MOSTLY_Q8_0}[a.quant])
    w.add_tokenizer_model('gpt2')
    w.add_tokenizer_pre(a.pre)
    w.add_token_list(tokens)
    types = [gguf.TokenType.NORMAL] * len(tokens)
    for tid in [0, tok.eot_id] + [sp[k] for k in SPECIAL_NAMES if k in sp]:
        types[tid] = gguf.TokenType.CONTROL
    w.add_token_types(types)
    w.add_token_merges(['{} {}'.format(x, y) for x, y in merges])
    w.add_bos_token_id(tok.eot_id)
    w.add_eos_token_id(tok.eot_id)
    w.add_eot_token_id(tok.eot_id)
    w.add_add_bos_token(False)
    w.add_add_eos_token(False)
    for name, ten in t.items():
        arr = ten.contiguous().to(torch.float32).numpy()
        if a.quant == 'f32' or arr.ndim < 2:        # 정규화 가중치(1차원)는 양자화하지 않는다
            w.add_tensor(name, arr)
        else:
            qt = {'f16': gguf.GGMLQuantizationType.F16, 'q8_0': gguf.GGMLQuantizationType.Q8_0}[a.quant]
            w.add_tensor(name, gguf.quants.quantize(arr, qt), raw_dtype=qt)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    print('-> {} ({:.1f} MB)'.format(out_path, os.path.getsize(out_path) / 1e6))

    if a.meta:
        with open(os.path.splitext(out_path)[0] + '.meta.json', 'w', encoding='utf-8') as f:
            json.dump({'cfg': cfg, 'special': sp, 'tool_mode': ck.get('tool_mode'), 'iter': ck.get('iter'), 'val': ck.get('val'),
                       'n_vocab_gguf': len(tokens), 'n_params': sum(v.numel() for v in sd.values()),
                       'tokenizer': {'kind': 'bpe', 'merges': [list(x) for x in m['merges']], 'vocab': list(m['vocab'])}}, f, ensure_ascii=False)
    mf = os.path.join(os.path.dirname(out_path) or '.', 'Modelfile')
    with open(mf, 'w', encoding='utf-8') as f:
        f.write('FROM ./{}\n'.format(os.path.basename(out_path)))
        f.write('TEMPLATE """{{- range .Messages }}'
                '{{- if eq .Role "user" }}<|user|>{{ .Content }}<|assistant|>'
                '{{- else }}{{ .Content }}<|endoftext|>{{- end }}{{- end }}"""\n')
        f.write('PARAMETER stop "<|endoftext|>"\nPARAMETER stop "<|user|>"\n')
        f.write('PARAMETER temperature 0.7\nPARAMETER top_k 50\nPARAMETER repeat_penalty 1.1\n')
        f.write('PARAMETER num_ctx {}\n'.format(cfg['block_size']))
    print('-> {}'.format(mf))


if __name__ == '__main__':
    main()
