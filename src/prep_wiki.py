"""위키백과 -> 문서 단위 JSONL (한국어 + 영어)

    .venv/bin/python -u src/prep_wiki.py

출력: data/cleaned/wiki/wiki.jsonl   (한 줄 = 기사 한 편)

────────────────────────────────────────────────────────────────
왜 위키백과인가
────────────────────────────────────────────────────────────────
① **문서가 온전하다.** 지금 말뭉치의 최대 약점이 이것으로 해결된다:

   AI Hub 도서(029)는 저작권 보호로 **문단이 무작위로 섞여 있다.**
   실측: 동일 저자 연속 구간의 중앙값이 1문단. -> 논리 전개를 배울 수 없다.

   위키백과 기사는 문단 순서가 살아 있는 **진짜 문서**다.
   웹소설 회차(6,000자)보다도 구조가 온전하다.

② **문체가 맞는다.** 우리 한국어 말뭉치가 교양서·역사·과학이라 설명문 위주다.
   FineWeb/C4의 웹 텍스트나 Gutenberg의 1928년 이전 영어보다 위키가 가깝다.

③ **영어와 한국어를 같은 소스에서** 받으므로 문체가 자동 정렬된다.

④ 라틴 문자·기호·수식 표기가 들어온다. 현재 모델은 `DNA`도 `km/s`도 쓸 수 없다.

────────────────────────────────────────────────────────────────
받는 방법 — parquet shard 직접 내려받기
────────────────────────────────────────────────────────────────
`datasets`의 streaming=True는 행을 내주기 전에 큰 shard를 통째로 받아
8분이 지나도 첫 행이 안 나왔다. **shard를 직접 받아 pyarrow로 읽는다.**
진행 상황이 보이고, 몇 개를 받을지 통제된다.

    20231101.ko : 3개 shard  x 400 MB
    20231101.en : 41개 shard x 420 MB

목표가 ko 40M자 / en 70M자이므로 **각 1개면 충분하다.**
"""
import argparse
import json
import os
import re
import time
import unicodedata

DST = "data/cleaned/wiki/wiki.jsonl"
DATASET = "wikimedia/wikipedia"

# 문서 끝의 부록 절 — 본문이 아니라 나열이다
TAIL_KO = re.compile(r"\n\s*(같이 보기|각주|참고 문헌|참고 자료|외부 링크|출처)\s*\n")
TAIL_EN = re.compile(r"\n\s*(See also|References|Further reading|External links|"
                     r"Notes|Bibliography|Citations)\s*\n")
MULTI_NL = re.compile(r"\n{3,}")
MULTI_SP = re.compile(r"[ \t]{2,}")
# 목록·표가 대부분인 기사 (연도별 목록 등)는 산문이 아니다
LIST_LINE = re.compile(r"^\s*[-*•·]|^\s*\d+\s*[.)]\s")


# 줄이 문장으로 끝나는가 — 제목·표 셀·목록 항목은 안 끝난다
ENDS_KO = re.compile(r'(다|요|죠|네|까|지|음|함|임|[.?!]|["\'\u201d\u2019)\]])\s*$')
ENDS_EN = re.compile(r'[.?!"\')\]]\s*$')


def clean(text, lang, line_filter=True):
    """꼬리 절 제거 + 정규화 + (v5~) 줄 단위 정제.

    감사(2026-09-16)에서 위키 ko가 짧은 줄 35%·문장 종결 62%였다. 절 제목(`역사`,
    `개요`)과 표·인포박스 잔재다. 문서 단위로 거르면 67%가 날아가므로 **줄 단위**로
    제목·목록 줄만 뺀다. 실측: 글자 97% 유지, 짧은 줄 6.5%, 문장 종결 90%.
    """
    tail = TAIL_KO if lang == 'ko' else TAIL_EN
    m = tail.search(text)
    if m:
        text = text[:m.start()]
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    ends, short = (ENDS_KO, 20) if lang == 'ko' else (ENDS_EN, 25)
    lines = []
    for l in text.split("\n"):
        l = MULTI_SP.sub(" ", l.strip())
        if line_filter and l:
            if LIST_LINE.match(l):
                continue
            if len(l) < short and not ends.search(l):
                continue
        lines.append(l)
    text = MULTI_NL.sub("\n\n", "\n".join(lines)).strip()
    return text


def is_prose(text):
    """목록·표 위주 기사 걸러내기."""
    lines = [l for l in text.split("\n") if l.strip()]
    if not lines:
        return False
    listy = sum(1 for l in lines if LIST_LINE.match(l))
    if listy / len(lines) > 0.3:
        return False
    # 평균 줄 길이가 너무 짧으면 나열이다
    return sum(len(l) for l in lines) / len(lines) >= 40


HF = "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/"
# shard 총 개수. 예산이 부족하면 뒤 shard를 이어서 받는다(run22~).
NSHARD = {"ko": 3, "en": 41}
SHARD_FMT = "20231101.{lang}/train-{i:05d}-of-{n:05d}.parquet"
CACHE = "data/raw/wiki"


def fetch_shard(lang, i=0):
    """parquet shard를 받는다 (이미 있으면 재사용).

    i=0은 run08~14가 쓴 파일명({lang}.parquet)을 그대로 유지한다 —
    이미 받아둔 캐시를 다시 받지 않기 위해서다.
    """
    import requests
    os.makedirs(CACHE, exist_ok=True)
    name = "{}.parquet".format(lang) if i == 0 else "{}-{:05d}.parquet".format(lang, i)
    path = os.path.join(CACHE, name)
    if os.path.exists(path) and os.path.getsize(path) > 1e8:
        print("    캐시 사용: {} ({:.0f} MB)".format(path, os.path.getsize(path) / 1e6))
        return path
    url = HF + SHARD_FMT.format(lang=lang, i=i, n=NSHARD[lang])
    print("    내려받는 중: {}".format(SHARD_FMT.format(lang=lang, i=i, n=NSHARD[lang])), flush=True)
    t0 = time.time()
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(path, "wb") as f:
            for chunk in r.iter_content(1 << 22):        # 4MB
                f.write(chunk)
                done += len(chunk)
                if done % (1 << 26) < (1 << 22):         # 64MB마다
                    print("      {:.0f}/{:.0f} MB  {:.1f}분".format(
                        done / 1e6, total / 1e6, (time.time() - t0) / 60), flush=True)
    print("    완료 {:.0f} MB · {:.1f}분".format(done / 1e6, (time.time() - t0) / 60))
    return path


def collect(lang, budget, min_chars, out, verbose_every=20_000_000):
    got = n = skipped = 0
    t0 = time.time()
    for si in range(NSHARD[lang]):
        if got >= budget:
            break
        n_, got_, sk_ = _one_shard(lang, si, budget - got, min_chars, out, t0,
                                   verbose_every, got, n)
        n += n_; got += got_; skipped += sk_
    return n, got, skipped


def _one_shard(lang, si, budget, min_chars, out, t0, verbose_every, base_got, base_n):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(fetch_shard(lang, si))
    got = n = skipped = 0
    for batch in pf.iter_batches(batch_size=2000, columns=["title", "text"]):
        titles = batch.column("title").to_pylist()
        texts = batch.column("text").to_pylist()
        for title, raw in zip(titles, texts):
            text = clean(raw, lang)
            if len(text) < min_chars or not is_prose(text):
                skipped += 1
                continue
            out.write(json.dumps({"lang": lang, "title": title,
                                  "text": text, "n_chars": len(text)},
                                 ensure_ascii=False) + "\n")
            got += len(text)
            n += 1
            tot = base_got + got
            if tot // verbose_every != (tot - len(text)) // verbose_every:
                print("    {} shard{} {:>6.1f}M자 · {:,}편 · {:.1f}분".format(
                    lang, si, tot / 1e6, base_n + n, (time.time() - t0) / 60), flush=True)
        if got >= budget:
            break
    return n, got, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ko", type=int, default=40_000_000, help="한국어 목표 글자수")
    ap.add_argument("--en", type=int, default=70_000_000, help="영어 목표 글자수")
    ap.add_argument("--min-chars", type=int, default=1_500,
                    help="이보다 짧은 기사는 제외 (토막글)")
    ap.add_argument("--out", default=DST, help="출력 jsonl (기존 파일을 덮지 않으려면 지정)")
    a = ap.parse_args()

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    report = []
    with open(a.out, "w", encoding="utf-8") as f:
        for lang, budget in [("ko", a.ko), ("en", a.en)]:
            print("[{}] 목표 {:,}자 수집 시작...".format(lang, budget), flush=True)
            n, got, skipped = collect(lang, budget, a.min_chars, f)
            report.append((lang, n, got, skipped))
            print("[{}] {:,}편 / {:,}자 (제외 {:,}편)\n".format(lang, n, got, skipped),
                  flush=True)

    print("=" * 56)
    print("{:<8}{:>10}{:>14}{:>12}".format("언어", "기사", "글자", "평균 길이"))
    print("-" * 56)
    tot = sum(r[2] for r in report)
    for lang, n, got, _ in report:
        print("{:<8}{:>10,}{:>13,.1f}M{:>11,}자".format(lang, n, got / 1e6, got // max(1, n)))
    print("-" * 56)
    print("{:<8}{:>10,}{:>13,.1f}M".format(
        "합계", sum(r[1] for r in report), tot / 1e6))
    print("\n-> {}  ({:.0f} MB)".format(a.out, os.path.getsize(a.out) / 1e6))


if __name__ == "__main__":
    main()
