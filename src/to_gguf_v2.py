"""v2 체크포인트 -> GGUF (llama 아키텍처)

    .venv/bin/python -u src/to_gguf_v2.py --ckpt runs/11_260903_sft-identity-v2_6.2M/best.pt

src/to_gguf.py는 **v1 전용**이다(gpt2 아키텍처: LayerNorm·학습 위치임베딩·GELU FFN).
v2는 RMSNorm·RoPE·SwiGLU라 llama.cpp의 `llama` 아키텍처로 나가야 한다. 그래서 별도 파일.

────────────────────────────────────────────────────────────────
v1보다 오히려 쉬운 이유
────────────────────────────────────────────────────────────────
v1은 **헤드마다** Linear가 따로라(heads.0.key, heads.1.key, ...) GPT-2의 융합 QKV
하나로 **합쳐야** 했다.
v2는 wq/wk/wv가 각각 하나씩(헤드 전체를 한 번에 처리)이고, llama도 q/k/v를 따로 두므로
-> **이름만 바꾸면 끝.** (셋을 하나로 융합한 형태는 아니다 — 그건 별개의 최적화다)

  tok_emb.weight            -> token_embd.weight
  blocks.N.n1.weight        -> blk.N.attn_norm.weight
  blocks.N.attn.wq.weight   -> blk.N.attn_q.weight
  blocks.N.ffn.w_gate.weight-> blk.N.ffn_gate.weight
  norm_f.weight             -> output_norm.weight
  tok_emb.weight (tying)    -> output.weight

그리고 **버려지는 게 없다.** v2는 bias가 하나도 없어 v1의 head.bias 손실 문제가 없다.

────────────────────────────────────────────────────────────────
⚠️ RoPE 규약 — 이 변환의 유일한 위험
────────────────────────────────────────────────────────────────
우리는 인접 쌍을 회전시킨다: (x0,x1)(x2,x3)...  = 원조 LLaMA 방식
llama.cpp `llama` 아키텍처의 기본 rope type도 NORM(인접 쌍)이다.
HuggingFace LLaMA는 절반 나누기(NEOX)로 저장돼 있어 변환 시 순열이 필요하지만,
**우리는 이미 인접 쌍이므로 순열이 필요 없다.**

문제는 이걸 코드로 증명할 수 없다는 것이다 — 참조 구현을 내가 짜면
내 가정을 그대로 반복할 뿐이다. **실제로 Ollama에 올려 PyTorch와 대조해야 한다.**
(src/verify_gguf_v2.py 가 그 일을 한다.)
"""
import argparse
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE                                            # noqa: E402
from gguf_tokenizer_check import build_byte_level              # noqa: E402


def remap_v2(sd, cfg):
    """우리 v2 state_dict -> llama.cpp `llama` 아키텍처 이름."""
    out = {
        'token_embd.weight': sd['tok_emb.weight'],
        'output_norm.weight': sd['norm_f.weight'],
        'output.weight': sd['tok_emb.weight'],          # weight tying
    }
    for i in range(cfg['n_layer']):
        p, b = 'blocks.{}.'.format(i), 'blk.{}.'.format(i)
        out[b + 'attn_norm.weight'] = sd[p + 'n1.weight']
        out[b + 'ffn_norm.weight'] = sd[p + 'n2.weight']
        out[b + 'attn_q.weight'] = sd[p + 'attn.wq.weight']
        out[b + 'attn_k.weight'] = sd[p + 'attn.wk.weight']
        out[b + 'attn_v.weight'] = sd[p + 'attn.wv.weight']
        out[b + 'attn_output.weight'] = sd[p + 'attn.wo.weight']
        out[b + 'ffn_gate.weight'] = sd[p + 'ffn.w_gate.weight']
        out[b + 'ffn_up.weight'] = sd[p + 'ffn.w_up.weight']
        out[b + 'ffn_down.weight'] = sd[p + 'ffn.w_down.weight']

    dropped = [k for k in sd
               if k not in ('head.weight',) and 'freqs_cis' not in k
               and not any(sd[k] is v for v in out.values())]
    return out, dropped


def llama_forward(t, cfg, idx, eps=1e-6, theta=10000.0):
    """재배치된 텐서만으로 순전파 — llama 아키텍처 의미대로.

    이건 **재배치(이름·모양·tying)가 맞는지**를 검증한다.
    rope type이 llama.cpp와 같은지는 증명하지 못한다 (같은 가정을 반복할 뿐).
    """
    L, H, C = cfg['n_layer'], cfg['n_head'], cfg['n_embd']
    KV = cfg.get('n_kv_head') or H
    hd = C // H
    B, T = idx.shape

    def rms(x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w

    inv = 1.0 / (theta ** (torch.arange(0, hd, 2).float() / hd))
    freqs = torch.polar(torch.ones(T, hd // 2), torch.outer(torch.arange(T).float(), inv))

    def rope(x):                                   # 인접 쌍 회전 (NORM)
        xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        return torch.view_as_real(xc * freqs.view(1, 1, T, -1)).flatten(-2).type_as(x)

    x = t['token_embd.weight'][idx]
    for i in range(L):
        b = 'blk.{}.'.format(i)
        h = rms(x, t[b + 'attn_norm.weight'])
        q = (h @ t[b + 'attn_q.weight'].T).view(B, T, H, hd).transpose(1, 2)
        k = (h @ t[b + 'attn_k.weight'].T).view(B, T, KV, hd).transpose(1, 2)
        v = (h @ t[b + 'attn_v.weight'].T).view(B, T, KV, hd).transpose(1, 2)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', default=None)
    ap.add_argument('--name', default='my-llm-v2')
    ap.add_argument('--pre', default='gpt-2',
                    help="llama.cpp pre-tokenizer. 'default'는 숫자를 쪼갠다 "
                         "(' 100' -> ' ','1','00'). 'gpt-2'는 GPT-2 원본 정규식.")
    a = ap.parse_args()

    import gguf
    from model_v2 import GPTv2

    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    cfg, sd = ck['cfg'], ck['model']
    if cfg.get('arch') != 'v2':
        raise SystemExit("v2 체크포인트가 아니다 (arch={}). v1은 src/to_gguf.py를 써라."
                         .format(cfg.get('arch', 'v1')))
    if 'head.bias' in sd:
        raise SystemExit("head_bias=True는 llama 아키텍처에 자리가 없다.")

    m = ck['tokenizer']
    tok = BPE([tuple(x) for x in m['merges']], list(m['vocab']))
    out_path = a.out or os.path.join(os.path.dirname(a.ckpt), a.name + '.gguf')
    H, C = cfg['n_head'], cfg['n_embd']
    KV = cfg.get('n_kv_head') or H

    print("입력: {}".format(a.ckpt))
    print("  v2 · {}층 {}차원 {}헤드(kv {}) · vocab {:,} · block {}".format(
        cfg['n_layer'], C, H, KV, cfg['vocab_size'], cfg['block_size']))

    # ── 1. 재배치 + 검증
    t, dropped = remap_v2(sd, cfg)
    ffn_len = t['blk.0.ffn_gate.weight'].shape[0]
    print("\n재배치: 텐서 {} · 버려짐 {}".format(len(t), dropped or "없음 (v2는 bias가 없다)"))

    torch.manual_seed(0)
    model = GPTv2(cfg, drop=0.0)
    model.load_state_dict(sd)
    model.eval()
    idx = torch.randint(0, cfg['vocab_size'], (2, min(64, cfg['block_size'])))
    with torch.no_grad():
        ours, _ = model(idx)
        theirs = llama_forward(t, cfg, idx)
    d = (ours - theirs).abs().max().item()
    same = (ours.argmax(-1) == theirs.argmax(-1)).float().mean().item()
    print("  재배치 검증: 최대오차 {:.2e} · top1 {:.1%}  {}".format(
        d, same, "✅" if d < 1e-3 else "❌ 재배치가 틀렸다"))
    if d >= 1e-3:
        raise SystemExit(1)

    # ── 2. 토크나이저
    tokens, merges, _ = build_byte_level(tok)
    n_ours, n_aux = len(tok.vocab), len(tokens) - len(tok.vocab)
    print("\n토크나이저: vocab {:,} (우리 {:,} + 보조 {:,}) · 병합 {:,}".format(
        len(tokens), n_ours, n_aux, len(merges)))

    if n_aux:                       # 보조 바이트 토큰 임베딩은 <unk> 행 복사
        emb = torch.cat([t['token_embd.weight'],
                         t['token_embd.weight'][0:1].repeat(n_aux, 1)], 0)
        t['token_embd.weight'] = t['output.weight'] = emb
        print("  임베딩 {:,} -> {:,}행".format(n_ours, len(emb)))

    # ── 3. GGUF
    w = gguf.GGUFWriter(out_path, "llama")
    w.add_name(a.name)
    w.add_context_length(cfg['block_size'])
    w.add_embedding_length(C)
    w.add_block_count(cfg['n_layer'])
    w.add_feed_forward_length(ffn_len)          # SwiGLU 폭 (4C가 아니다)
    w.add_head_count(H)
    w.add_head_count_kv(KV)
    w.add_layer_norm_rms_eps(1e-6)              # model_v2.RMSNorm의 기본값
    w.add_rope_dimension_count(C // H)
    w.add_rope_freq_base(10000.0)
    w.add_file_type(gguf.LlamaFileType.ALL_F32)

    special = ck.get('special')
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre(a.pre)
    w.add_token_list(tokens)
    types = [gguf.TokenType.NORMAL] * len(tokens)
    for tid in [0, tok.eot_id] + ([special['user'], special['assistant']] if special else []):
        types[tid] = gguf.TokenType.CONTROL     # 안 그러면 '<|user|>'가 글자로 쪼개진다
    w.add_token_types(types)
    w.add_token_merges(["{} {}".format(x, y) for x, y in merges])
    w.add_bos_token_id(tok.eot_id)
    w.add_eos_token_id(tok.eot_id)
    if special:
        w.add_eot_token_id(special['eot'])
    w.add_add_bos_token(False)
    w.add_add_eos_token(False)

    for name, ten in t.items():
        w.add_tensor(name, ten.contiguous().to(torch.float32).numpy())
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print("\n-> {}  ({:.1f} MB)".format(out_path, os.path.getsize(out_path) / 1e6))

    # ── Modelfile
    mf = os.path.join(os.path.dirname(out_path) or '.', 'Modelfile')
    with open(mf, 'w', encoding='utf-8') as f:
        f.write('FROM ./{}\n'.format(os.path.basename(out_path)))
        if special:
            # 다중 턴: .Messages를 순회해 <|user|>q<|assistant|>a<|endoftext|> 로 이어붙인다.
            # {{ .Prompt }}를 쓰면 마지막 질문만 들어가서 run15~ 의 다중 턴 훈련이 죽는다.
            # raw:true로 직접 조립하면 특수 토큰이 문자열로 취급되므로 템플릿이 필수다.
            f.write('TEMPLATE """{{- range .Messages }}'
                    '{{- if eq .Role "user" }}<|user|>{{ .Content }}<|assistant|>'
                    '{{- else }}{{ .Content }}<|endoftext|>{{- end }}{{- end }}"""\n')
            # 이게 없으면 답변이 끝나도 멈추지 않는다.
            f.write('PARAMETER stop "<|endoftext|>"\n')
        f.write('PARAMETER temperature 0.7\nPARAMETER top_k 50\n')
        f.write('PARAMETER repeat_penalty 1.2\n')
        # <unk>는 여기서 못 막는다 — Ollama의 PARAMETER에 특정 토큰을 죽이는
        # 항목이 없다. serve_ollama.py가 스트림에서 글자로 걷어낸다(notes/17).
        f.write('PARAMETER num_ctx {}\n'.format(cfg['block_size']))
    print("-> {}".format(mf))
    print("\n다음:")
    print("  cd {} && ollama create {} -f Modelfile && ollama run {}".format(
        os.path.dirname(out_path) or '.', a.name, a.name))
    print("  검증: .venv/bin/python src/verify_gguf_v2.py --ckpt {} --model {}".format(
        a.ckpt, a.name))


if __name__ == '__main__':
    main()
