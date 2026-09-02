"""도서 말뭉치용 BPE 훈련 + vocab 크기 결정 + 전체 인코딩

    .venv/bin/python -u src/bpe_books.py

하는 일:
  1. books.jsonl에서 **구성 비율대로 40M자를 표집**해 BPE 훈련 (vocab 32768까지)
     - 178M자 전량은 메모리가 위험하다. 병합 규칙은 표본으로도 거의 같게 수렴한다.
  2. 병합을 앞에서 k개만 잘라 **vocab 크기별 압축률·연산량 곡선**을 뽑는다
  3. 곡선에서 연산 최소점을 골라 그 vocab으로 저장
  4. 전체 말뭉치를 인코딩해 uint16 .npy로 캐싱 (매 훈련마다 재인코딩 방지)

출력:
  data/tokenizer/bpe_books.json
  data/cleaned/books/tokens_{train,val}.npy   (uint16)
  data/cleaned/books/split.json               (책 단위 분할 기록)
"""
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE                                            # noqa: E402

SRC = "data/cleaned/books/books.jsonl"
TOK_OUT = "data/tokenizer/bpe_books.json"
DST_DIR = "data/cleaned/books"
SAMPLE_CHARS = 40_000_000
MAX_VOCAB = 32768
MIN_CHAR_FREQ = 100          # 178M자 기준. 1,625종 유지, 손실 0.0073%
N_EMBD = 256                 # 연산량 계산용 (6층 기준)
NON_EMBD = 4_718_592
VAL_EVERY = 40               # 분류별로 40권마다 1권을 val로 (2.5%)
SEED = 1337

print("책 로딩...", flush=True)
books = [json.loads(l) for l in open(SRC, encoding='utf-8') if l.strip()]
total_chars = sum(b['n_chars'] for b in books)
print("  {:,}권 / {:,}자".format(len(books), total_chars))

# ── 1. 구성 비율대로 표집
rng = random.Random(SEED)
idx = list(range(len(books)))
rng.shuffle(idx)
sample, got = [], 0
for i in idx:
    sample.append(books[i]['text'])
    got += books[i]['n_chars']
    if got >= SAMPLE_CHARS:
        break
sample_text = "\n\n".join(sample)
print("  BPE 표본 {:,}자 ({:,}권, 전체의 {:.0f}%)\n".format(
    len(sample_text), len(sample), len(sample_text) / total_chars * 100))

t0 = time.time()
tok = BPE.train(sample_text, MAX_VOCAB, MIN_CHAR_FREQ)
print("\nBPE 훈련 {:.1f}분 · vocab {:,}".format((time.time() - t0) / 60, len(tok.vocab)))
n_base = len(tok.vocab) - len(tok.merges) - 2
print("기본 문자 {:,} + 병합 {:,} + 특수 2\n".format(n_base, len(tok.merges)))

# ── 2. vocab 크기별 곡선 (별도 표본으로 측정 — 훈련 표본과 겹치지 않게)
probe = "\n\n".join(books[i]['text'] for i in idx[len(sample):len(sample) + 400])
print("=" * 78)
print("{:>8}{:>10}{:>11}{:>11}{:>10}{:>12}".format(
    "vocab", "자/토큰", "전체토큰", "파라미터", "임베딩%", "1ep 연산"))
print("-" * 78)
best = None
for k in [2000, 4000, 6000, 8000, 12000, 16000, 24000, len(tok.merges)]:
    if k > len(tok.merges):
        continue
    t = BPE(tok.merges[:k], tok.vocab[:2 + n_base + k])
    cpt = len(probe) / len(t.encode(probe))
    V = len(t.vocab)
    D = total_chars / cpt
    N = NON_EMBD + V * N_EMBD
    C = 6 * N * D
    if best is None or C < best[1]:
        best = (k, C, V, cpt)
    print("{:>8,}{:>10.3f}{:>10.1f}M{:>10.2f}M{:>9.1f}%{:>11.2f}P".format(
        V, cpt, D / 1e6, N / 1e6, V * N_EMBD / N * 100, C / 1e15))
print("=" * 78)
k, _, V, cpt = best
print("연산 최소: vocab {:,} ({:.3f}자/토큰, 예상 {:.0f}M 토큰)\n".format(
    V, cpt, total_chars / cpt / 1e6))

tok = BPE(tok.merges[:k], tok.vocab[:2 + n_base + k])
os.makedirs(os.path.dirname(TOK_OUT), exist_ok=True)
tok.save(TOK_OUT)
print("-> {}".format(TOK_OUT))

# ── 3. 전체 인코딩 (분류별 층화로 val 분리)
print("\n전체 인코딩...", flush=True)
by_kdc = {}
for i, b in enumerate(books):
    by_kdc.setdefault(b['kdc_name'], []).append(i)
val_idx = set()
for kdc, ids in by_kdc.items():
    val_idx.update(ids[::VAL_EVERY])

tr, va = [], []
t0 = time.time()
for i, b in enumerate(books):
    ids = tok.encode(b['text']) + [tok.eot_id]
    (va if i in val_idx else tr).extend(ids)
    if (i + 1) % 500 == 0:
        print("  {:,}/{:,}권  train {:,} val {:,}  {:.1f}분".format(
            i + 1, len(books), len(tr), len(va), (time.time() - t0) / 60), flush=True)

assert len(tok.vocab) < 65536, "uint16 초과"
np.save(os.path.join(DST_DIR, "tokens_train.npy"), np.array(tr, dtype=np.uint16))
np.save(os.path.join(DST_DIR, "tokens_val.npy"), np.array(va, dtype=np.uint16))
json.dump({"tokenizer": TOK_OUT, "vocab_size": len(tok.vocab),
           "chars_per_token": cpt, "val_every": VAL_EVERY,
           "n_books": len(books), "n_val_books": len(val_idx),
           "n_train_tokens": len(tr), "n_val_tokens": len(va)},
          open(os.path.join(DST_DIR, "split.json"), "w"), ensure_ascii=False, indent=2)

print("\n" + "=" * 60)
print("train {:,} 토큰 / val {:,} 토큰 (책 {:,}/{:,})".format(
    len(tr), len(va), len(books) - len(val_idx), len(val_idx)))
print("실측 {:.3f}자/토큰".format(total_chars / (len(tr) + len(va))))
print("-> {}/tokens_train.npy ({:.0f} MB)".format(
    DST_DIR, os.path.getsize(os.path.join(DST_DIR, "tokens_train.npy")) / 1e6))

print("\n=== 토크나이징 샘플 ===")
for s in ["빛의 속도는 초속 30만 킬로미터이다.",
          "블랙홀의 사건의 지평선을 넘어가면 다시 나올 수 없다.",
          "양성자는 최고 에너지에 달한다."]:
    print("  {}\n    {}자 -> {}토큰: {}".format(
        s, len(s), len(tok.encode(s)), [tok.vocab[i] for i in tok.encode(s)]))
