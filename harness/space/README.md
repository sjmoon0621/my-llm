---
title: SJ-ko 400M Harness
sdk: docker
app_port: 7860
license: cc-by-nc-sa-4.0
models:
  - sjmoon21/sj-ko-400m-v4-gguf
datasets:
  - sjmoon21/sj-ko-wiki-bm25-index
---

# SJ-ko 400M + harness

A ~400M-parameter Korean GPT built and trained from scratch (own BPE tokenizer, model code
and training loop, no Hugging Face Transformers), served inside its own tool-use harness:
calculator, clock and BM25 search over Korean Wikipedia.

- Model: [sjmoon21/sj-ko-400m-v4-gguf](https://huggingface.co/sjmoon21/sj-ko-400m-v4-gguf) (q8_0 GGUF, run with llama.cpp)
- Search index: [sjmoon21/sj-ko-wiki-bm25-index](https://huggingface.co/datasets/sjmoon21/sj-ko-wiki-bm25-index)

This is an educational project, not a production assistant. The model invents facts and can
fall into repetition loops. It runs on a free CPU, so answers are slow and requests are handled
one at a time. Conversations and settings on this demo are shared by everyone who opens it;
do not type anything private.

Author: Sungjin Moon, Seoul National University, Department of Physics & Astronomy.
