"""통합 말뭉치 BPE 훈련 + vocab 결정 + 전체 인코딩  (run 08~)

    .venv/bin/python -u src/bpe_corpus.py

입력: data/cleaned/books/books.jsonl   (AI Hub 도서, --drop-refs 적용)
      data/cleaned/wiki/wiki.jsonl     (한/영 위키백과)

출력: data/tokenizer/bpe_v2.json
      data/cleaned/corpus_v2/tokens_{train,val}.npy   (uint16)
      data/cleaned/corpus_v2/split.json

────────────────────────────────────────────────────────────────
bpe_books.py(run 04)와 달라진 점
────────────────────────────────────────────────────────────────
① **영어가 들어왔다** (통합 296M자 중 20.9%).
   한국어 병합과 영어 병합은 서로 공유되지 않으므로 두 언어가 각자 예산을 요구한다.
   -> vocab이 run 04(5,366)보다 커질 것으로 예상. 곡선으로 확인한다.

② **min_char_freq 100 -> 300.**
   데이터가 178M -> 296M자로 1.66배 늘었으므로 같은 강도를 유지하려면 비례해 올린다.
   실측: 임계 300이면 기본 문자 1,812종, 손실 0.074%.
   한자는 5,296종이나 되지만 출현 비중이 0.074%뿐이라 임계 300에서 151종만 남는다
   (run 01의 "한자가 vocab을 잠식" 문제는 재발하지 않는다).

③ **val 분할을 출처별로 층화**한다 (도서 KDC / 위키 언어).
"""
import collections
import argparse
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE                                            # noqa: E402

SRC = ["data/cleaned/books/books.jsonl", "data/cleaned/wiki/wiki.jsonl"]
TOK_OUT = "data/tokenizer/bpe_v2.json"
DST_DIR = "data/cleaned/corpus_v2"
SAMPLE_CHARS = 50_000_000
MAX_VOCAB = 32768
MIN_CHAR_FREQ = 300
N_EMBD = 256
NON_EMBD = 4_718_592          # 6층 기준 12 x 6 x 256²
VAL_EVERY = 40
SEED = 1337


def group_of(d):
    """층화 추출용 그룹 키."""
    if d.get('src'):                      # 나무위키 등 (run22~)
        return d['src']
    if d.get('lang'):
        return "wiki-" + d['lang']
    return "book-" + str(d.get('kdc_name', '?'))


def main():
    global SRC, TOK_OUT, DST_DIR, MIN_CHAR_FREQ, SAMPLE_CHARS
    global N_EMBD, NON_EMBD

    # 기본값은 기존 상수 그대로 — 인자 없이 부르면 corpus_v2를 그대로 재현한다.
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', nargs='+', default=SRC)
    ap.add_argument('--tok-out', default=TOK_OUT)
    ap.add_argument('--out', default=DST_DIR)
    ap.add_argument('--min-char-freq', type=int, default=MIN_CHAR_FREQ,
                    help='이 횟수 미만 등장하는 문자는 <unk>. ⚠️ 전체 코퍼스가 아니라 '
                         '--sample-chars 표본에 적용된다. 전체 기준 문턱 T를 원하면 '
                         'T x (표본/전체)를 줄 것 — 764M자 코퍼스에 50M 표본이면 6이 '
                         '전체 92에 해당한다 (notes/17)')
    ap.add_argument('--sample-chars', type=int, default=SAMPLE_CHARS,
                    help='BPE 훈련에 쓸 표본 크기')
    ap.add_argument('--n-embd', type=int, default=N_EMBD,
                    help='vocab 곡선용 — 목표 모델의 차원')
    ap.add_argument('--non-embd', type=int, default=NON_EMBD,
                    help='vocab 곡선용 — 목표 모델의 비임베딩 파라미터 수. '
                         '곡선이 연산 6ND를 최소화하는 vocab을 고르므로 '
                         '**목표 구조를 넣어야** 맞는 답이 나온다')
    ap.add_argument('--byte-fallback', action='store_true',
                    help='기본 문자에 없는 글자를 UTF-8 바이트 토큰(256개)으로 쪼갠다. '
                         '<unk>가 사라진다. v5~. 바이트 토큰은 병합에 참여하지 않는다')
    ap.add_argument('--no-digit-merge', action='store_true',
                    help='숫자가 든 쌍을 병합하지 않는다. 산술 데이터를 섞을 때 필수 — '
                         '끄면 123이 [12,3]이 되어 자릿수가 대응되지 않는다 '
                         '(src/make_arith.py 주석 참조)')
    a = ap.parse_args()
    SRC, TOK_OUT, DST_DIR = a.src, a.tok_out, a.out
    MIN_CHAR_FREQ, SAMPLE_CHARS = a.min_char_freq, a.sample_chars
    N_EMBD, NON_EMBD = a.n_embd, a.non_embd

    # --src 는 "경로" 또는 "경로:반복수". 반복수 k면 train 스트림에 k번 쓴다 (val은 1번).
    # 고품질 소스를 2~3회, 잡음 소스를 1회 보게 하는 출처별 epoch 가중 (notes/22 §5).
    # 셔플 순회(train_gpt.py)가 창 단위로 섞고 epoch마다 오프셋을 밀어 반복이 분산된다.
    # 본문을 한 번에 메모리에 올리지 않는다 — v5는 jsonl 4.7GB라 문자열로 8GB가 넘는다.
    # pass 1: 메타데이터(길이·그룹·반복)만. pass 2: BPE 표본 본문만. pass 3: 인코딩하며 즉시 기록.
    def iter_docs(paths):
        """(전역 인덱스, 경로, dict) 순서대로. 세 pass가 같은 순서를 밟는다."""
        i = 0
        for path in paths:
            for line in open(path, encoding='utf-8'):
                if line.strip():
                    yield i, path, json.loads(line)
                    i += 1

    print("문서 로딩 (pass 1 · 메타데이터)...", flush=True)
    docs = []
    src_paths, rep_of = [], {}
    for spec in SRC:
        path, _, rep = spec.partition(':')
        src_paths.append(path); rep_of[path] = int(rep) if rep else 1
    per_src = collections.Counter(); per_chars = collections.Counter()
    for i, path, d in iter_docs(src_paths):
        docs.append({"n": d["n_chars"], "g": group_of(d), "rep": rep_of[path]})
        per_src[path] += 1; per_chars[path] += d["n_chars"]
    for path in src_paths:
        print("  {:<40} {:>7,}편 {:>7.1f}M자  x{}".format(path, per_src[path], per_chars[path] / 1e6, rep_of[path]))
    SRC = src_paths
    total_chars = sum(d["n"] * d["rep"] for d in docs)          # 반복 포함 (연산량 기준)
    uniq_chars = sum(d["n"] for d in docs)
    print("  합계 {:,}편 / 유니크 {:,}자 / 반복 포함 {:,}자\n".format(len(docs), uniq_chars, total_chars))

    # ── 1. 표집해서 BPE 훈련
    rng = random.Random(SEED)
    idx = list(range(len(docs)))
    rng.shuffle(idx)
    sample_ids, got = [], 0
    for i in idx:
        sample_ids.append(i)
        got += docs[i]["n"]
        if got >= SAMPLE_CHARS:
            break
    probe_ids = idx[len(sample_ids):len(sample_ids) + 300] or idx[:300]
    want = set(sample_ids) | set(probe_ids)
    print("pass 2 · 표본 본문 읽기 ({:,}편)...".format(len(want)), flush=True)
    texts = {}
    for i, _, d in iter_docs(src_paths):
        if i in want:
            texts[i] = d["text"]
    sample_text = "\n\n".join(texts[i] for i in sample_ids)
    probe = "\n\n".join(texts[i] for i in probe_ids)
    del texts
    print("BPE 표본 {:,}자 ({:,}편, 유니크의 {:.1f}%)".format(
        len(sample_text), len(sample_ids), len(sample_text) / uniq_chars * 100))

    t0 = time.time()
    tok = BPE.train(sample_text, MAX_VOCAB, MIN_CHAR_FREQ,
                    no_digit_merge=a.no_digit_merge, byte_fallback=a.byte_fallback)
    print("\nBPE 훈련 {:.1f}분 · vocab {:,}".format((time.time() - t0) / 60, len(tok.vocab)))
    n_base = len(tok.vocab) - len(tok.merges) - 2       # 폴백이면 바이트 256을 포함한 값
    print("기본 문자 {:,} + 병합 {:,} + 특수 2\n".format(n_base, len(tok.merges)))

    # ── 2. vocab 곡선 (훈련에 안 쓴 문서로 측정)

    print("=" * 78)
    print("{:>8}{:>10}{:>11}{:>11}{:>10}{:>12}".format(
        "vocab", "자/토큰", "전체토큰", "파라미터", "임베딩%", "1ep 연산"))
    print("-" * 78)
    best = None
    for k in [2000, 4000, 6000, 8000, 10000, 12000, 16000, 24000, len(tok.merges)]:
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

    # ── 3. 인코딩 (출처별 층화 val)
    print("\n전체 인코딩...", flush=True)
    by_g = collections.defaultdict(list)
    for i, d in enumerate(docs):
        by_g[d["g"]].append(i)
    val_idx = set()
    for g, ids in by_g.items():
        val_idx.update(ids[::VAL_EVERY])

    # ⚠️ 파이썬 리스트로 모으면 안 된다. 토큰 하나가 int 객체(28B)+포인터(8B)라
    #    400M 토큰이면 14GB다(16GB 머신에서 죽는다). 문서마다 uint16 배열로
    #    바꿔 담고 마지막에 이어붙이면 806MB로 끝난다.
    #    인코딩한 문서의 본문은 즉시 버려 원문 1.5GB도 회수한다.
    # 2.1B 토큰(4.2GB)은 메모리에 못 올린다. 인코딩 즉시 .bin에 이어 쓰고, 끝나면
    # 크기를 아는 상태에서 .npy memmap으로 청크 복사한다 — 피크 메모리는 청크 하나.
    # train_gpt.py는 np.load(mmap_mode='r')로 읽는다.
    assert len(tok.vocab) < 65536, "uint16 초과"
    os.makedirs(DST_DIR, exist_ok=True)
    tr_bin = os.path.join(DST_DIR, "tokens_train.bin")
    va_bin = os.path.join(DST_DIR, "tokens_val.bin")
    ftr, fva = open(tr_bin, 'wb'), open(va_bin, 'wb')
    n_tr = n_va = n_tr_uniq = 0
    t0 = time.time()
    print("pass 3 · 인코딩...", flush=True)
    for i, _, d in iter_docs(src_paths):
        rep = docs[i]["rep"]
        ids = np.fromiter(tok.encode(d["text"]), dtype=np.uint16)
        ids = np.append(ids, np.uint16(tok.eot_id))
        if i in val_idx:
            ids.tofile(fva); n_va += len(ids)
        else:
            for _ in range(rep):
                ids.tofile(ftr)
            n_tr += len(ids) * rep; n_tr_uniq += len(ids)
        if (i + 1) % 2000 == 0:
            print("  {:,}/{:,}편  train {:,}  {:.1f}분".format(
                i + 1, len(docs), n_tr, (time.time() - t0) / 60), flush=True)
    ftr.close(); fva.close()

    def bin_to_npy(src, dst, n):
        out = np.lib.format.open_memmap(dst, mode='w+', dtype=np.uint16, shape=(n,))
        with open(src, 'rb') as f:
            pos, chunk = 0, 50_000_000
            while pos < n:
                k = min(chunk, n - pos)
                out[pos:pos + k] = np.frombuffer(f.read(k * 2), dtype=np.uint16)
                pos += k
        out.flush(); del out
        os.remove(src)
    bin_to_npy(tr_bin, os.path.join(DST_DIR, "tokens_train.npy"), n_tr)
    bin_to_npy(va_bin, os.path.join(DST_DIR, "tokens_val.npy"), n_va)
    tr = np.load(os.path.join(DST_DIR, "tokens_train.npy"), mmap_mode='r')
    va = np.load(os.path.join(DST_DIR, "tokens_val.npy"), mmap_mode='r')
    json.dump({"tokenizer": TOK_OUT, "vocab_size": len(tok.vocab),
               "chars_per_token": uniq_chars / (n_tr_uniq + n_va),
               "n_train_tokens_unique": n_tr_uniq,
               "repeats": {p: int(spec.partition(':')[2] or 1) for spec, p in zip(a.src, src_paths)},
               "val_every": VAL_EVERY, "n_docs": len(docs),
               "n_val_docs": len(val_idx), "sources": SRC,
               "n_train_tokens": len(tr), "n_val_tokens": len(va),
               "min_char_freq": MIN_CHAR_FREQ,
               "no_digit_merge": a.no_digit_merge,
               "byte_fallback": a.byte_fallback},
              open(os.path.join(DST_DIR, "split.json"), "w"),
              ensure_ascii=False, indent=2)

    print("\n" + "=" * 62)
    print("train {:,} / val {:,} 토큰 (문서 {:,}/{:,})".format(
        len(tr), len(va), len(docs) - len(val_idx), len(val_idx)))
    print("실측 {:.3f}자/토큰".format(total_chars / (len(tr) + len(va))))
    print("-> {}/tokens_train.npy ({:.0f} MB)".format(
        DST_DIR, os.path.getsize(os.path.join(DST_DIR, "tokens_train.npy")) / 1e6))

    print("\n=== 토크나이징 샘플 ===")
    for s in ["빛의 속도는 초속 30만 킬로미터이다.",
              "2 + 3 = 5 이다.",
              "DNA는 deoxyribonucleic acid의 약자이다.",
              "The speed of light is 299,792,458 m/s.",
              "1. 에너지 보존: 에너지는 생성되거나 소멸되지 않는다."]:
        ids = tok.encode(s)
        ok = "OK" if tok.decode(ids) == s else "unk포함"
        print("  {}\n    {}자 -> {}토큰 [{}]: {}".format(
            s, len(s), len(ids), ok, [tok.vocab[i] for i in ids][:22]))


if __name__ == '__main__':
    main()
