"""우리 체크포인트 -> GGUF (llama.cpp / Ollama)

    .venv/bin/python -u src/to_gguf.py --ckpt runs/05_260902_sft_6.3M/best.pt

3단계를 합친다. 앞 두 단계는 각각 따로 검증했다:
  1. **토크나이저** — 글자 단위 BPE를 바이트 단위로 (src/gguf_tokenizer_check.py)
     미등록 문자가 없는 텍스트에서 id 열 100% 일치 확인
  2. **가중치 재배치** — 헤드별 Linear를 GPT-2의 융합 QKV로 (src/gguf_remap.py)
     재배치 후 순전파 최대 오차 1.7e-05 확인
  3. GGUF 바이너리 작성  <- 이 파일

────────────────────────────────────────────────────────────────
⚠️ 무손실이 아니다 — head.bias
────────────────────────────────────────────────────────────────
우리 출력층은 `nn.Linear(C, V)`라 bias가 있는데(기본값을 그냥 썼다),
GPT-2의 lm_head에는 bias가 없어 **버려진다.**

실측(run 05): logit 표준편차 대비 3.4%, **top-1 예측 96.9% 일치**.
품질이 나빠지는 건 아니지만 **똑같은 모델은 아니다.**
-> run 07부터는 `nn.Linear(C, V, bias=False)`로 만들어 이 손실을 없앤다.

────────────────────────────────────────────────────────────────
보조 토큰
────────────────────────────────────────────────────────────────
바이트 단위 BPE는 0~255 바이트와 중간 산물이 vocab에 있어야 한다(우리 것보다 409개 많다).
모델 출력층은 우리 vocab 크기 그대로이므로:
  - 임베딩 행은 <unk>(0번) 것을 복사   -> 입력으로 들어오면 <unk>처럼 취급
  - 출력에서는 생성될 수 없다           -> 행이 <unk>와 같아 확률이 분산될 뿐
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE                                            # noqa: E402
from gguf_remap import remap                                   # noqa: E402
from gguf_tokenizer_check import build_byte_level              # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='runs/05_260902_sft_6.3M/best.pt')
    ap.add_argument('--out', default=None)
    ap.add_argument('--name', default='my-llm')
    a = ap.parse_args()

    import gguf

    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    cfg, sd = ck['cfg'], ck['model']
    meta = ck['tokenizer']
    tok = BPE([tuple(m) for m in meta['merges']], list(meta['vocab']))
    out_path = a.out or os.path.join(os.path.dirname(a.ckpt), a.name + '.gguf')

    print("입력: {}".format(a.ckpt))
    print("  {}층 {}차원 {}헤드 · vocab {:,} · block {}".format(
        cfg['n_layer'], cfg['n_embd'], cfg['n_head'],
        cfg['vocab_size'], cfg['block_size']))

    # ── 1. 토크나이저
    tokens, merges, index = build_byte_level(tok)
    n_ours, n_aux = len(tok.vocab), len(tokens) - len(tok.vocab)
    print("\n토크나이저: vocab {:,} (우리 {:,} + 보조 {:,}) · 병합 {:,}".format(
        len(tokens), n_ours, n_aux, len(merges)))

    # ── 2. 가중치
    t, dropped = remap(sd, cfg)
    print("가중치: 텐서 {} · 버려짐 {}".format(len(t), list(dropped) or "없음"))

    # 보조 토큰용 임베딩 행 추가 (<unk> 복사)
    emb = t['token_embd.weight']
    if n_aux:
        pad = emb[0:1].repeat(n_aux, 1)                # <unk> 행 복사
        emb = torch.cat([emb, pad], 0)
        t['token_embd.weight'] = emb
        t['output.weight'] = emb
        print("  임베딩 {:,} -> {:,}행 (보조 토큰은 <unk> 행 복사)".format(n_ours, len(emb)))

    # ── 3. GGUF 작성
    w = gguf.GGUFWriter(out_path, "gpt2")
    w.add_name(a.name)
    w.add_context_length(cfg['block_size'])
    w.add_embedding_length(cfg['n_embd'])
    w.add_block_count(cfg['n_layer'])
    w.add_feed_forward_length(4 * cfg['n_embd'])
    w.add_head_count(cfg['n_head'])
    w.add_layer_norm_eps(1e-5)
    w.add_file_type(gguf.LlamaFileType.ALL_F32)

    special = ck.get('special')
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("default")
    w.add_token_list(tokens)

    # **특수 토큰은 CONTROL로 표시해야 한다.**
    # NORMAL로 두면 llama.cpp가 템플릿의 '<|user|>' 문자열을
    # 특수 토큰으로 인식하지 못하고 '<','|','u',... 로 쪼갠다.
    # 그 조각은 보조 바이트 토큰(임베딩이 <unk> 복사본)이라 모델에 쓰레기가 들어간다.
    types = [gguf.TokenType.NORMAL] * len(tokens)
    for tid in [0, tok.eot_id] + ([special['user'], special['assistant']] if special else []):
        types[tid] = gguf.TokenType.CONTROL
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

    mb = os.path.getsize(out_path) / 1e6
    print("\n-> {}  ({:.1f} MB)".format(out_path, mb))

    # ── Modelfile
    mf = os.path.join(os.path.dirname(out_path), 'Modelfile')
    tmpl = '{{ .Prompt }}'
    with open(mf, 'w', encoding='utf-8') as f:
        f.write('FROM ./{}\n'.format(os.path.basename(out_path)))
        if special:
            f.write('TEMPLATE """<|user|>{}<|assistant|>"""\n'.format(tmpl))
            f.write('PARAMETER stop "<|endoftext|>"\n')
        f.write('PARAMETER temperature 0.7\n')
        f.write('PARAMETER top_k 50\n')
        f.write('PARAMETER repeat_penalty 1.2\n')
        f.write('PARAMETER num_ctx {}\n'.format(cfg['block_size']))
    print("-> {}".format(mf))
    print("\n다음:")
    print("  cd {} && ollama create {} -f Modelfile".format(
        os.path.dirname(out_path) or '.', a.name))
    print("  ollama run {}".format(a.name))


if __name__ == '__main__':
    main()
