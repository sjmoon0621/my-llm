"""
BPE를 전체 말뭉치로 훈련하고, vocab 크기별 압축률 곡선을 뽑는다.

    .venv/bin/python -u src/bpe_report.py

한 번 8000까지 훈련하면 병합 순서가 나오므로, 앞에서 k개만 잘라 쓰면
vocab k+base+2 짜리 토크나이저가 된다. 훈련을 여러 번 할 필요가 없다.

산출: data/tokenizer/bpe.json  (vocab 8000)
"""
import sys
import time

sys.path.insert(0, "src")
from bpe import BPE, UNK, EOT                                  # noqa: E402

DATA = "data/cleaned/webnovel/corpus.txt"
OUT = "data/tokenizer/bpe.json"
VOCAB = 8000
N_EMBD = 256                       # run 02 기준 — 임베딩 파라미터 계산용
NON_EMBD = 4_718_592               # 6층 × 12 × 256²

text = open(DATA, encoding="utf-8").read()
print("말뭉치 {:,}자\n".format(len(text)))

t0 = time.time()
tok = BPE.train(text, VOCAB)
print("\n훈련 {:.1f}분 · vocab {:,}".format((time.time() - t0) / 60, len(tok.vocab)))
tok.save(OUT)
print("-> {}\n".format(OUT))

n_base = len(tok.vocab) - len(tok.merges) - 2
print("기본 문자 {:,} + 병합 {:,} + 특수 2 = {:,}\n".format(
    n_base, len(tok.merges), len(tok.vocab)))

# ── vocab 크기별 압축률
print("=" * 74)
print("{:>7} {:>10} {:>11} {:>10} {:>11} {:>10}".format(
    "vocab", "자/토큰", "총 토큰", "임베딩", "모델 전체", "임베딩%"))
print("-" * 74)
rows = []
for k in [0, 1000, 2000, 3000, 4000, 6000, len(tok.merges)]:
    t = BPE(tok.merges[:k], tok.vocab[:2 + n_base + k])
    ids = t.encode(text)
    ratio = len(text) / len(ids)
    V = len(t.vocab)
    emb = V * N_EMBD
    total = NON_EMBD + emb
    rows.append((V, ratio, len(ids)))
    print("{:>7,} {:>10.3f} {:>11,} {:>9.2f}M {:>10.2f}M {:>9.1f}%".format(
        V, ratio, len(ids), emb / 1e6, total / 1e6, emb / total * 100))
print("=" * 74)
print("vocab 0 행 = char-level (run 02와 동일 조건)\n")

# ── 병합 목록 훑어보기
print("=== 초반 병합 30개 ===")
print("  " + "  ".join(repr(a + b) for a, b in tok.merges[:30]))
print("\n=== 후반 병합 20개 ===")
print("  " + "  ".join(repr(a + b) for a, b in tok.merges[-20:]))

# ── 가장 긴 토큰
longest = sorted(tok.vocab, key=len, reverse=True)[:15]
print("\n=== 가장 긴 토큰 15개 ===")
print("  " + "  ".join(repr(t) for t in longest))

# ── 샘플 토크나이징
print("\n=== 샘플 ===")
for s in ["김독자는 성좌들의 시선을 느꼈다.",
          "[성좌, '심연의 흑염룡'이 경계합니다.]",
          "진우는 조용히 게이트 안으로 걸어 들어갔다.",
          "그럼 어떻게 할 생각이냐?"]:
    ids = tok.encode(s)
    ok = "OK" if tok.decode(ids) == s else "UNK포함"
    print("  {}\n    {}자 -> {}토큰 [{}]  {}".format(
        s, len(s), len(ids), ok, [tok.vocab[i] for i in ids]))

# ── 왕복 검증
keep = set(t for t in tok.vocab if len(t) == 1)
expected = "".join(c if c in keep else UNK for c in text)
print("\n전체 말뭉치 왕복:", "OK" if tok.decode(tok.encode(text)) == expected else "실패")
n_unk = sum(1 for c in text if c not in keep)
print("unk 치환 {:,}개 = {:.4f}%".format(n_unk, n_unk / len(text) * 100))
