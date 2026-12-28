---
language:
  - ko
  - en
license: cc-by-nc-sa-4.0
library_name: gguf
tags:
  - korean
  - gpt
  - from-scratch
  - educational
  - gguf
  - tool-use
pipeline_tag: text-generation
---

# SJ-ko 400M v4 (GGUF, q8_0)

A ~396M-parameter Korean GPT built and trained from scratch: own byte-fallback BPE tokenizer,
model code, training loop and GGUF converter. No Hugging Face Transformers.
This is an educational project, not a production model. It invents facts and can fall into
repetition loops.

Run it on your own computer with its tool-use harness (calculator, clock, Korean Wikipedia search):
[github.com/sjmoon0621/sj-ko-harness](https://github.com/sjmoon0621/sj-ko-harness). The installer downloads this
file and the search assets on first run and serves a chat page on `localhost` only.

Search assets, also trained from scratch on the same GPT code:

- [sj-ko-wiki-bm25-index](https://huggingface.co/datasets/sjmoon21/sj-ko-wiki-bm25-index): BM25 index of Korean Wikipedia
- [sj-ko-embed-400m](https://huggingface.co/sjmoon21/sj-ko-embed-400m) and
  [sj-ko-wiki-e400-vectors](https://huggingface.co/datasets/sjmoon21/sj-ko-wiki-e400-vectors): dense retrieval, mixed with BM25 by RRF
- [sj-ko-rerank-75m](https://huggingface.co/sjmoon21/sj-ko-rerank-75m): cross-encoder that picks the passage given to the model

## Files

| File | Use |
|---|---|
| `sj-400m-v4-q8.gguf` | Weights, q8_0 (423.5 MB), llama.cpp `qwen3` layout |
| `sj-400m-v4-q8.meta.json` | Tokenizer, special tokens and config for the harness GGUF engine |

## Specification

| | |
|---|---|
| Parameters | 396.0M |
| Architecture | 26 layers · 1024 dim · 16 heads · RMSNorm · RoPE · SwiGLU · QK-Norm · untied embeddings |
| Context | 4096 tokens |
| Vocabulary | 32,768 (byte-fallback BPE trained from scratch) |
| Fine-tuning | SFT v4 (replay stream), 22,500 steps, val loss 1.4806 |

## Evaluation (in-house, before conversion)

| Benchmark | Score |
|---|---|
| KoBEST COPA (chat format, n=1000) | 62.9 |
| KoBEST HellaSwag acc_norm (n=500) | 50.0 |
| ARC-Easy acc_norm (n=1000) | 39.8 |
| KoBEST SentiNeg macro-F1, chat / raw prompt | 0.556 / 0.630 |

The q8_0 file was checked against the PyTorch checkpoint with greedy decoding on 10 prompts
(80 tokens each): 8 of 10 outputs matched token for token and all 10 first tokens matched.

## Prompt format

`<|user|>question<|assistant|>` and the model stops at `<|endoftext|>`. Special tokens must be
inserted as token IDs, not typed as text; the harness does this from the meta file.

Author: Sungjin Moon, Seoul National University, Department of Physics & Astronomy.
