import argparse
import html
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "dcinside"
CLEAN_DIR = ROOT / "data" / "cleaned" / "dcinside"
# ※ --src/--dst로 clien 등 다른 소스도 처리한다 (파일명이 clean_dcinside였던 이유 없음)
URL_RE = re.compile(r"https?://\S+|www\.\S+")
ZW_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
MULTI_NL_RE = re.compile(r"\n{3,}")
MULTI_SP_RE = re.compile(r"[ \t]{2,}")

NOTICE_RE = re.compile(
    r"(필독|꼭\s*읽|이용\s*안내|규칙|공지|문의\s*[&과와]|신고글|"
    r"올려주시(기|면)|삭제(?:될수|하겠)|차단(?:될수|하겠)|간증|가입인사)"
)
AD_STRONG_RE = re.compile(r"(카톡[:\s]*[a-z0-9]|텔레그램\s*(?:채널|방)|@?[a-z0-9]+\.(?:com|net|kr|io)\s*(?:접속|클릭))", re.I)
AD_SOFT_RE = re.compile(r"(할인|쿠폰|초대\s*코드|프로모션|무료\s*체험|구매\s*링크|후원|광고\s*문의)", re.I)

HANGUL_RE = re.compile(r"[가-힣]")

PROFANITY_LEXICON = ("씨발", "시발", "병신", "새끼", "개저씨", "좆", "ㅈ같", "fuck", "shit")

MIN_BODY_CHARS = 300
MIN_HANGUL_RATIO = 0.30
# 코드가 섞이는 게시판은 영문 비중이 높아 일괄 0.30을 적용하면 대량 탈락한다.
# (실측: programming 갤러리 8건 → 3건)
HANGUL_RATIO_BY_BOARD = {"programming": 0.15, "science": 0.20}
MAX_AD_SOFT_HITS = 2

# ─────────────────────────────── 근사 중복 제거 (SimHash)
# 완전 중복은 크롤러가 post_no로 막지만, 펌글·교차게시·템플릿 글은 통과한다.
# pre-training에서 중복 문서는 모델을 암기 쪽으로 기울여 성능을 해친다.
SIMHASH_BITS = 64
SIMHASH_MAX_DIST = 3      # 해밍거리 3 이하면 같은 글로 본다
SHINGLE = 4               # 문자 4-gram


def simhash(text: str) -> int:
    grams = [text[i:i + SHINGLE] for i in range(max(1, len(text) - SHINGLE + 1))]
    if not grams:
        return 0
    v = [0] * SIMHASH_BITS
    for g in grams:
        h = hash(g) & ((1 << SIMHASH_BITS) - 1)
        for b in range(SIMHASH_BITS):
            v[b] += 1 if (h >> b) & 1 else -1
    out = 0
    for b in range(SIMHASH_BITS):
        if v[b] > 0:
            out |= 1 << b
    return out


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def normalize(text: str) -> str:
    text = html.unescape(text)
    text = ZW_RE.sub("", text)
    text = URL_RE.sub("[링크]", text)
    text = MULTI_SP_RE.sub(" ", text)
    text = MULTI_NL_RE.sub("\n\n", text)
    return text.strip()


def hangul_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if HANGUL_RE.match(c)) / len(letters)


def repeated_line_ratio(text: str) -> float:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if len(lines) < 3:
        return 0.0
    return 1 - len(set(lines)) / len(lines)


def profanity_hits(text: str) -> int:
    low = text.lower()
    return sum(low.count(w.lower()) for w in PROFANITY_LEXICON)


def clean_record(rec: dict):
    reasons = []
    body = normalize(rec["body"])
    title = normalize(rec["title"])

    if NOTICE_RE.search(title):
        reasons.append("notice")
    if len(body) < MIN_BODY_CHARS:
        reasons.append("too_short")
    thr = HANGUL_RATIO_BY_BOARD.get(rec.get("board", ""), MIN_HANGUL_RATIO)
    if hangul_ratio(body + title) < thr:
        reasons.append("low_korean")
    if AD_STRONG_RE.search(body) or len(AD_SOFT_RE.findall(body)) >= MAX_AD_SOFT_HITS:
        reasons.append("ad_spam")
    if repeated_line_ratio(body) > 0.5:
        reasons.append("flood")

    if reasons:
        return None, reasons, body

    out = dict(rec)
    out["title"] = title
    out["body"] = body
    out["profanity_hits"] = profanity_hits(body)
    out["n_chars"] = len(body)
    return out, [], body


def main():
    global RAW_DIR, CLEAN_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-chars", type=int, default=MIN_BODY_CHARS)
    ap.add_argument("--src", default=None, help="raw dir (default: data/raw/dcinside)")
    ap.add_argument("--dst", default=None, help="cleaned dir (default: data/cleaned/dcinside)")
    args = ap.parse_args()
    if args.src:
        RAW_DIR = Path(args.src)
    if args.dst:
        CLEAN_DIR = Path(args.dst)

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    grand = Counter()
    survivors = []
    seen_hashes: list[int] = []   # 파일 경계를 넘어 전역으로 중복 검사

    for raw_path in sorted(RAW_DIR.glob("*.jsonl")):
        drop_reasons = Counter()
        kept = []
        total = 0
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            total += 1
            cleaned, reasons, _ = clean_record(rec)
            if cleaned:
                h = simhash(cleaned["body"])
                if any(hamming(h, prev) <= SIMHASH_MAX_DIST for prev in seen_hashes):
                    reasons.append("near_dup")
                    cleaned = None
                else:
                    seen_hashes.append(h)
            for r in reasons:
                drop_reasons[r] += 1
            if cleaned:
                kept.append(cleaned)

        out_path = CLEAN_DIR / raw_path.name
        with out_path.open("w", encoding="utf-8") as f:
            for rec in kept:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        chars = [r["n_chars"] for r in kept]
        prof = sum(r["profanity_hits"] for r in kept)
        print(f"{raw_path.stem:12s} {total}건 -> {len(kept)}건 생존 "
              f"({sum(drop_reasons.values())} drop: {dict(drop_reasons)}) | "
              f"평균 {sum(chars)//len(chars) if chars else 0}자 | 욕설 토큰 {prof}회")
        grand.update(drop_reasons)
        survivors.extend([(r["source"], r["board"], r["n_chars"], r["profanity_hits"]) for r in kept])

    print(f"\n합계: drop={dict(grand)} / 생존={len(survivors)}건, "
          f"총 {sum(s[2] for s in survivors):,}자")


if __name__ == "__main__":
    main()
