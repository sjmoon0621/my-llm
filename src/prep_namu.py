"""나무위키 정제 -> data/cleaned/namu/namu.jsonl   (run22~)

    .venv/bin/python -u src/prep_namu.py --budget 216000000

입력: data/raw/namuwiki/namuwiki_20210301_v3.parquet
      (heegyu/namuwiki-extracted · 2021-03-01 덤프 · CC-BY-NC-SA 2.0)

────────────────────────────────────────────────────────────────
실측 (2026-09-09)
────────────────────────────────────────────────────────────────
  문서 565,293편 · 26.1억자 · 16.0억 토큰(bpe_v3 기준)
  문서 길이 중앙값 2,562 · 평균 5,567 · 최대 385,113
  자/토큰 1.630 (가진 소스 중 최악) · unk 0.526% (현 코퍼스의 4.4배)

자/토큰과 unk가 나쁜 이유는 일본어·고유명사·외래어가 많아서다.
표본 첫 문서가 `！！ああっと！！`로 시작한다. **토크나이저를 새로 학습할 때
반드시 이 데이터를 포함**해야 한다(notes/17).

────────────────────────────────────────────────────────────────
정제를 거의 안 하는 이유
────────────────────────────────────────────────────────────────
heegyu가 이미 헤더·표·틀을 걷어냈다. 실측한 잔재는 1,000자당 0.0회 수준:

    각주 [1]  0회 · 표 구분자 ||  0회 · 틀 [[  0.004회 · 분류:  0.004회

그래서 여기서는 **위키백과와 같은 최소 정제만** 한다. 과하게 손대면
정상 문장을 깎는다.

────────────────────────────────────────────────────────────────
budget — 왜 전량을 안 쓰나
────────────────────────────────────────────────────────────────
전량 16.0억 토큰은 코퍼스의 88%가 되어 문체가 한쪽으로 쏠린다
(run19에서 사실 QnA 88%가 나머지를 무너뜨린 것과 같은 구조).
run22 목표 조합에서 나무위키 몫은 132.6M 토큰 = 약 216M자다.

문서는 **셔플해서** 담는다. parquet 순서가 가나다순이라 앞에서 자르면
'ㄱ'으로 시작하는 문서만 들어간다.
"""
import argparse
import json
import os
import random
import re
import time
import unicodedata

SRC = "data/raw/namuwiki/namuwiki_20210301_v3.parquet"
DST = "data/cleaned/namu/namu.jsonl"

MULTI_SP = re.compile(r"[ \t]{2,}")
MULTI_NL = re.compile(r"\n{3,}")
# 목록 줄 — 문장이 아니라 나열이다 (prep_wiki.py와 같은 기준)
LIST_LINE = re.compile(r"^\s*([-*·•]|\d+[.)]|[가-힣][.)])\s")
# 남아 있을 수 있는 잔재. 실측상 거의 없지만 싸니까 걸어둔다.
LEFTOVER = re.compile(r"(\[\[|\]\]|\|\||~~|\{\{|\}\})")


CTRL = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200b-\u200f\u2028\u2029\ufeff]')


def clean(text):
    text = unicodedata.normalize("NFC", text)
    text = CTRL.sub('', text)                    # 감사: 제어 문자가 있는 유일한 소스였다 (300편에 73개)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = LEFTOVER.sub("", text)
    lines = [MULTI_SP.sub(" ", l.rstrip()) for l in text.split("\n")]
    return MULTI_NL.sub("\n\n", "\n".join(lines)).strip()


def is_prose(text):
    """목록·표 위주 문서 걸러내기."""
    lines = [l for l in text.split("\n") if l.strip()]
    if not lines:
        return False
    if sum(1 for l in lines if LIST_LINE.match(l)) / len(lines) > 0.3:
        return False
    return sum(len(l) for l in lines) / len(lines) >= 40


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--out", default=DST)
    ap.add_argument("--budget", type=int, default=216_000_000,
                    help="목표 글자수. 0이면 전량")
    ap.add_argument("--min-chars", type=int, default=1_000,
                    help="이보다 짧은 문서는 제외 (토막글)")
    ap.add_argument("--seed", type=int, default=1337)
    a = ap.parse_args()

    import pyarrow.parquet as pq
    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    # ── 1. 통과 문서의 (행 위치)만 먼저 모은다. 본문을 메모리에 안 들고 있기 위해서.
    print("1/2 문서 훑는 중 (본문은 아직 안 담는다)...", flush=True)
    pf = pq.ParquetFile(a.src)
    t0 = time.time()
    keep = []                       # (batch_idx, row_idx, n_chars)
    seen = dropped = 0
    for bi, batch in enumerate(pf.iter_batches(batch_size=2000, columns=["text"])):
        for ri, raw in enumerate(batch.column("text").to_pylist()):
            seen += 1
            if not raw or len(raw) < a.min_chars:
                dropped += 1
                continue
            keep.append((bi, ri, len(raw)))
    print("    {:,}편 중 {:,}편 통과 ({:.1f}분)".format(
        seen, len(keep), (time.time() - t0) / 60), flush=True)

    # ── 2. 셔플해서 예산만큼 고른다. parquet 순서가 가나다순이라 앞에서 자르면 편향된다.
    rng = random.Random(a.seed)
    rng.shuffle(keep)
    want, got = {}, 0
    for bi, ri, n in keep:
        if a.budget and got >= a.budget * 1.15:      # 정제 후 줄어드는 몫을 감안
            break
        want.setdefault(bi, set()).add(ri)
        got += n
    print("2/2 선택 {:,}편 / 원문 {:,}자 -> 본문 추출·정제".format(
        sum(len(v) for v in want.values()), got), flush=True)

    n = chars = skipped = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for bi, batch in enumerate(pf.iter_batches(batch_size=2000,
                                                   columns=["title", "text"])):
            if bi not in want:
                continue
            titles = batch.column("title").to_pylist()
            texts = batch.column("text").to_pylist()
            for ri in sorted(want[bi]):
                text = clean(texts[ri])
                if len(text) < a.min_chars or not is_prose(text):
                    skipped += 1
                    continue
                f.write(json.dumps({"src": "namu", "title": titles[ri],
                                    "text": text, "n_chars": len(text)},
                                   ensure_ascii=False) + "\n")
                n += 1
                chars += len(text)
            if a.budget and chars >= a.budget:
                break

    print("\n" + "=" * 52)
    print("나무위키 {:,}편 / {:,}자 (정제 탈락 {:,}편) · {:.1f}분".format(
        n, chars, skipped, (time.time() - t0) / 60))
    print("평균 길이 {:,}자".format(chars // max(1, n)))
    print("-> {}".format(a.out))


if __name__ == "__main__":
    main()
