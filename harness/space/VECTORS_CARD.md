---
language:
  - ko
license: cc-by-sa-4.0
tags:
  - wikipedia
  - embeddings
  - retrieval
---

# Korean Wikipedia document vectors (SJ-ko embed 400M)

Dense vectors for the 673,097 Korean Wikipedia articles of the SJ-ko harness search index
([datasets/sjmoon21/sj-ko-wiki-bm25-index](https://huggingface.co/datasets/sjmoon21/sj-ko-wiki-bm25-index)),
made with [sj-ko-embed-400m](https://huggingface.co/sjmoon21/sj-ko-embed-400m).
Used for hybrid retrieval in [github.com/sjmoon0621/sj-ko-harness](https://github.com/sjmoon0621/sj-ko-harness).

| File | Content |
|---|---|
| `vecs.npy` | float16, shape (673097, 1024), L2-normalized. Row i = document i of the BM25 index |
| `ids.npy` | Article IDs in the same row order |
| `meta.json` | Document prefix (`문서: `), document length (256 tokens), dimension |

Each document is encoded from its summary or the first 256 tokens of the article text.
The vectors are derived from Korean Wikipedia and are shared under CC BY-SA 4.0, like the source.
