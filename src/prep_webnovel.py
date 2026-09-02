"""웹소설 원문(data/corpus/raw/*.txt) → 회차 단위 JSONL로 정제.

    .venv/bin/python src/prep_webnovel.py

하는 일:
  1. 인코딩 자동 판별 (파일마다 cp949 / utf-8 이 섞여 있다)
  2. **회차 경계 검출** — 소설마다 표기 방식이 다르므로 3종을 시도해 가장 많이 걸리는 걸 쓴다
  3. 회차별로 쪼갠 뒤 각각 정제 (BOM·CRLF·자모분리·과도한 빈 줄)
  4. 회차 단위 JSONL로 출력

출력:
  data/cleaned/webnovel/episodes.jsonl   ← 회차 단위 (run 03~)
  data/cleaned/webnovel/corpus.txt       ← 이어붙인 단일 파일 (run 02 호환)

────────────────────────────────────────────────────────────────
왜 회차를 살리나 — v1에서는 노이즈로 지웠다
────────────────────────────────────────────────────────────────
v1의 NOISE_PATTERNS가 '123화', '====' 를 반복 노이즈로 제거했다.
노이즈 제거 목적으로는 맞았지만, **다른 목적에 필요한 정보를 파괴했다.**

회차 경계가 있어야:
  - val split을 **화 단위**로 세 소설에서 고르게 뽑을 수 있다
    (v1의 순차 분할은 val이 "전지적 독자 시점" 후반부 한 편에 갇혔다 → runs/CHANGELOG.md)
  - 문서 사이에 `<|endoftext|>`를 넣어 **잘못된 연결 학습을 막는다**
    지금은 "어떤 화의 마지막 문장 다음엔 다른 화의 첫 문장"을 학습하고 있다
  - sequence packing의 단위가 생긴다 (notes/11-훈련-효율-기법)
"""
import glob
import json
import os
import re
import collections
import unicodedata

SRC = "data/corpus/raw/*.txt"
DST_DIR = "data/cleaned/webnovel"
ENCODINGS = ["utf-8-sig", "utf-8", "cp949", "euc-kr", "utf-16"]


def read_auto(path):
    """인코딩을 자동 판별해 읽는다. 한글이 가장 많이 나오는 인코딩을 고른다."""
    raw = open(path, "rb").read()
    best, best_score, best_enc = None, -1, None
    for enc in ENCODINGS:
        try:
            s = raw.decode(enc)
        except Exception:
            continue
        sample = s[:5000]
        score = sum(1 for c in sample if "가" <= c <= "힣")
        score -= sum(1 for c in sample if c == "�") * 5     # 깨진 문자 감점
        if score > best_score:
            best, best_score, best_enc = s, score, enc
    return best, best_enc


# ───────────────────────────────── 회차 경계 검출기
# 소설마다 표기가 다르다. 실측:
#   나 혼자만 레벨업  '123화'                     242회
#   재벌집 막내아들   '====' + '[003] 제목'       326회
#   전지적 독자 시점  'Episode 1. 제목 (1)'      1070회
BOUNDARIES = {
    "N화":      re.compile(r"^\s*(\d+)\s*화\s*[.:]?\s*$"),
    # 전독시는 두 형식을 섞어 쓴다: 'Episode 1. 제목 (1)' 과 '< Episode 8. 제목 (1) >'
    # 회차 끝에 '< ... > 끝' 줄이 따로 있으므로 '>' 뒤 내용이 있으면 매치 안 되게 한다
    "Episode":  re.compile(
        r"^\s*<?\s*(?:Episode|EP)\s*\.?\s*(\d+)\s*\.?\s*([^>]*?)\s*>?\s*$", re.I),
    "구분선":    re.compile(r"^\s*[=]{5,}\s*$"),
}
TITLE_AFTER_SEP = re.compile(r"^\s*\[(\d+)\]\s*(.*)$")    # 재벌집: 구분선 다음 줄
MIN_HITS = 20            # 이보다 적게 걸리면 그 방식이 아님
MIN_EP = 200             # 이보다 짧으면 목차·판권지로 보고 버린다
MAX_EP = 15_000          # 이보다 길면 문단 경계에서 쪼갠다 (아래 참조)
TARGET_EP = 6_000        # 쪼갤 때 목표 길이 (실측 중앙값 5,681자)


def cap_length(text):
    """지나치게 긴 덩어리를 문단 경계에서 쪼갠다.

    실측 문제 두 가지:
      - 나 혼자만 레벨업: 마커가 243화에서 끊기고 이후 18만 자가 번호 없이 이어진다
      - 전지적 독자 시점: 형식 변경 구간을 놓치면 97만 자짜리 '회차'가 나온다
    ①로 후자는 고쳤지만, 원본이 번호를 안 붙인 구간은 원리적으로 알 수 없다.
    val split 단위로 쓰려면 크기가 고르게 유지되어야 하므로 상한을 둔다.
    """
    if len(text) <= MAX_EP:
        return [text]
    out, buf = [], []
    for para in text.split("\n\n"):
        buf.append(para)
        if sum(len(x) + 2 for x in buf) >= TARGET_EP:
            out.append("\n\n".join(buf))
            buf = []
    if buf:
        tail = "\n\n".join(buf)
        if len(tail) < MIN_EP and out:      # 자투리는 앞에 붙인다
            out[-1] += "\n\n" + tail
        else:
            out.append(tail)
    return out


def detect_boundary(lines):
    """어떤 표기 방식인지 판별. (이름, 걸린 줄번호 리스트) 반환."""
    counts = {k: [i for i, l in enumerate(lines) if p.match(l)]
              for k, p in BOUNDARIES.items()}
    name, hits = max(counts.items(), key=lambda kv: len(kv[1]))
    return (name, hits) if len(hits) >= MIN_HITS else (None, [])


def split_episodes(lines, kind, hits):
    """경계 줄번호로 회차를 나눈다. [(번호, 제목, 본문줄들), ...]"""
    eps = []
    if hits and hits[0] > 0:                  # 첫 경계 앞 본문 (1화 등)
        eps.append(("0", "", lines[:hits[0]]))
    for n, start in enumerate(hits):
        end = hits[n + 1] if n + 1 < len(hits) else len(lines)
        head, body = lines[start], lines[start + 1:end]

        if kind == "N화":
            num, title = BOUNDARIES["N화"].match(head).group(1), ""
        elif kind == "Episode":
            m = BOUNDARIES["Episode"].match(head)
            num, title = m.group(1), m.group(2).strip()
        else:                                     # 구분선 — 다음 비어있지 않은 줄이 제목
            num, title = str(n + 1), ""
            for j, l in enumerate(body):
                if l.strip():
                    m = TITLE_AFTER_SEP.match(l)
                    if m:
                        num, title = m.group(1), m.group(2).strip()
                        body = body[j + 1:]
                    break
        eps.append((num, title, body))
    return eps


# ───────────────────────────────── 본문 정제
NOISE = [
    re.compile(r"^\s*[-=~_]{3,}\s*$"),                  # 구분선 (*** 는 장면전환이라 남김)
    re.compile(r"^\s*<\s*/?\s*br\s*/?\s*>\s*$", re.I),  # <br>
]
MULTI_NL = re.compile(r"\n{3,}")
MULTI_SP = re.compile(r"[ \t]{2,}")
ZW = re.compile(r"[​‌‍﻿]")


def clean(text):
    """v1과 동일 — 단, 회차 제목 패턴은 이미 분리 단계에서 떼어냈으므로 여기선 안 지운다."""
    text = ZW.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFC", text)           # 자모분리형(NFD) → 완성형
    kept = [MULTI_SP.sub(" ", l.rstrip())
            for l in text.split("\n")
            if not any(p.match(l) for p in NOISE)]
    return MULTI_NL.sub("\n\n", "\n".join(kept)).strip()


if __name__ == "__main__":
    os.makedirs(DST_DIR, exist_ok=True)
    records, report = [], []

    for path in sorted(glob.glob(SRC)):
        raw, enc = read_auto(path)
        if raw is None:
            print("읽기 실패: {}".format(path))
            continue
        # macOS 파일명은 NFD(자모 분리형)다. 본문만 NFC로 맞추면
        # novel 필드로 필터링할 때 조용히 실패한다 — 여기서 같이 정규화한다.
        novel = unicodedata.normalize("NFC", os.path.basename(path)[:-4])
        lines = raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")

        kind, hits = detect_boundary(lines)
        if kind is None:
            print("  경계 검출 실패 — 파일 전체를 1화로: {}".format(novel))
            kind, hits = "없음", [0]

        n_kept = 0
        for num, title, body in split_episodes(lines, kind, hits):
            whole = clean("\n".join(body))
            if len(whole) < MIN_EP:                      # 목차·판권지 같은 껍데기 제외
                continue
            pieces = cap_length(whole)
            for k, text in enumerate(pieces):
                records.append({
                    "novel": novel, "ep": num, "title": title,
                    "part": k if len(pieces) > 1 else None,
                    "text": text, "n_chars": len(text)})
                n_kept += 1
        report.append((novel, enc, kind, len(hits), n_kept,
                       sum(r["n_chars"] for r in records if r["novel"] == novel)))

    # ── 출력
    with open(os.path.join(DST_DIR, "episodes.jsonl"), "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    corpus = "\n\n".join(r["text"] for r in records)
    open(os.path.join(DST_DIR, "corpus.txt"), "w", encoding="utf-8").write(corpus)

    # ── 보고
    print("{:<18}{:>9}{:>10}{:>7}{:>7}{:>11}".format(
        "소설", "인코딩", "경계방식", "검출", "채택", "글자수"))
    print("-" * 62)
    for novel, enc, kind, n_hit, n_kept, n_ch in report:
        print("{:<18}{:>9}{:>10}{:>7}{:>7}{:>11,}".format(
            novel[:16], enc, kind, n_hit, n_kept, n_ch))
    print("-" * 62)
    print("{:<18}{:>26}{:>7}{:>11,}".format(
        "합계", "", len(records), len(corpus)))

    lens = sorted(r["n_chars"] for r in records)
    print("\n회차 길이: 중앙값 {:,}자 / 최소 {:,} / 최대 {:,}".format(
        lens[len(lens) // 2], lens[0], lens[-1]))

    c = collections.Counter(corpus)
    hangul = sum(1 for ch in c if "가" <= ch <= "힣")
    print("고유 문자 {:,}종 (한글 음절 {:,})".format(len(c), hangul))
    print("\n-> {}/episodes.jsonl".format(DST_DIR))
    print("-> {}/corpus.txt".format(DST_DIR))
    print("\n=== 첫 회차 미리보기 ===")
    r = records[0]
    print("[{}] {}화 {}".format(r["novel"], r["ep"], r["title"]))
    print(r["text"][:200])
