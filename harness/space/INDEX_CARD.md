---
language:
  - ko
license: cc-by-sa-4.0
tags:
  - wikipedia
  - bm25
  - retrieval
---

# Korean Wikipedia BM25 index for the SJ-ko harness

The search index used by the SJ-ko harness ([github.com/sjmoon0621/sj-ko-harness](https://github.com/sjmoon0621/sj-ko-harness)).
Korean Wikipedia articles are split into ~300-character chunks and indexed with a hand-written
BM25 over character 2-grams, stored as CSR postings that are memory-mapped at run time.

Dense vectors for the same 673,097 articles (row i = document i of this index):
[datasets/sjmoon21/sj-ko-wiki-e400-vectors](https://huggingface.co/datasets/sjmoon21/sj-ko-wiki-e400-vectors).

| File | Content |
|---|---|
| `passages.txt`, `passages.npz`, `chunks.npy`, `titles.json` | Passage text, offsets, chunk-to-document map, titles |
| `bm25_terms.json`, `bm25_term_off.npy` | Term vocabulary and posting offsets |
| `bm25_post_doc.npy`, `bm25_post_tf.npy`, `bm25_doc_len.npy` | Postings and document lengths |

The text comes from Korean Wikipedia and is shared under CC BY-SA 4.0, like the source.
