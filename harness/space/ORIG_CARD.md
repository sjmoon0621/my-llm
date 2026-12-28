---
license: cc-by-nc-sa-4.0
language:
- ko
tags:
- pytorch
- from-scratch
- korean
---

# SJ-ko 400M v4 (PyTorch fp32 original)

Original PyTorch checkpoint of the SJ-ko 400M Korean GPT, trained from scratch (own BPE tokenizer, own model code, own training loop; no Hugging Face Transformers).

| item | value |
|---|---|
| parameters | 396.0M |
| layers / width / heads | 26 / 1,024 / 16 |
| vocabulary | 32,768 (`bpe_v6_32k.json`, own byte-level BPE) |
| context | 4,096 |
| architecture | GPTv2: RMSNorm, RoPE, SwiGLU, QK-Norm, z-loss, untied embeddings |
| checkpoint | SFT v4, step 22,500, validation loss 1.4806 |
| precision | fp32 |

Files
- `best.pt`: model weights and config (load with `src/model_v2.py` from the code repository)
- `bpe_v6_32k.json`: tokenizer (load with `src/bpe.py`)

Code and local chat harness (calculator, clock, Korean Wikipedia search): [github.com/sjmoon0621/sj-ko-harness](https://github.com/sjmoon0621/sj-ko-harness)
Quantized GGUF for llama.cpp: [sjmoon21/sj-ko-400m-v4-gguf](https://huggingface.co/sjmoon21/sj-ko-400m-v4-gguf)

Educational project. The model can state false facts and repeat itself.
