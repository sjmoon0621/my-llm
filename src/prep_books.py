"""AI Hub 029 대규모 구매도서 말뭉치 -> 책 단위 JSONL

    .venv/bin/python -u src/prep_books.py

출력: data/cleaned/books/books.jsonl   (한 줄 = 책 한 권)

────────────────────────────────────────────────────────────────
이 말뭉치의 두 가지 성질
────────────────────────────────────────────────────────────────
1) **문단이 무작위로 섞여 있다** (저작권 보호). 연속한 문단이 서로 다른 책·저자다.
   실측: 동일 저자 연속 구간의 중앙값이 1문단.

2) **문단이 짧다.** 물리학 중앙값 125자, 한국문학 37자(한 문장).
   문맥 231자보다 작아서 문단을 문서 단위로 쓰면 <|endoftext|>가 무의미해진다.

-> **`info`(kdc + class + 저자 생년·직업 + 출판연도)로 묶으면 책이 복원된다.**
   물리학 기준 문단 120,594개 -> 그룹 110개, 그룹 중앙값 136,376자 (문맥의 590배).

   단, 그룹 **안에서도 문단 순서는 뒤섞인 채**다. 주제 일관성은 살지만
   논리 전개는 배울 수 없다. 데이터의 성질이라 고칠 수 없다.
   (역으로, 책의 문단 일부만 가져와도 손실이 없다 — 어차피 순서가 없으므로.
    분량 목표를 채우면 청크 읽기를 중단하는 이유가 이것이다.)
"""
import argparse
import collections
import glob
import json
import os
import random
import re
import unicodedata
import zipfile

DST = "data/cleaned/books/books.jsonl"
SEED = 1337

KDC_NAME = {
    '400': '자연과학 일반', '410': '수학', '420': '물리학', '430': '화학',
    '440': '천문학', '450': '지학', '470': '생명과학', '480': '식물학', '490': '동물학',
    '500': '기술과학 일반', '510': '의학', '520': '농업', '530': '공학 일반',
    '540': '건축공학', '550': '기계공학', '560': '전기·전자', '570': '화학공학',
    '580': '제조업', '590': '생활과학',
    '800': '문학 일반', '810': '한국문학', '820': '중국문학', '830': '일본문학',
    '840': '영미문학', '850': '독일문학', '860': '프랑스문학', '890': '기타 문학',
    '900': '역사 일반', '910': '아시아사', '920': '유럽사', '930': '아프리카사',
    '940': '북아메리카사', '950': '남아메리카사', '960': '오세아니아사',
    '980': '지리', '990': '전기',
    '320': '경제학', '360': '법학', '370': '교육학', '380': '풍속·민속', '390': '국방',
    '600': '예술 일반', '610': '건축', '620': '조각', '630': '공예', '640': '서예',
    '650': '회화', '660': '판화', '670': '사진', '680': '음악', '690': '연극·영화',
    '700': '언어 일반', '710': '한국어', '730': '일본어', '740': '영어',
    '870': '스페인문학', '880': '이탈리아문학',
}

# (그룹명, [KDC...], 목표 글자수). None = 전량
PLAN = [
    ("자연과학", ['400', '410', '420', '430', '440', '450', '470', '480', '490'], None),
    ("문학",     ['810', '800', '840', '830', '850', '860', '820', '890'], 18_000_000),
    ("역사",     ['910', '900', '980', '990', '920', '940'],               18_000_000),
    ("기술과학", ['510', '590', '530', '550', '570', '520', '560', '540', '500', '580'],
                                                                           18_000_000),
]

# ── 코퍼스 v5 (run25~, 71M Colab): 도서 7.7억자 목표 · 문학 45%
# 근거: 감사에서 문학이 글자당 loss 최악(2.18) + 대화체에 가장 가까움. v4는 과학이 69%였다.
# 과학은 1.24억자가 전량이라 상한 없이 다 넣는다. 사회과학·예술·언어는 v4에 없던 분야.
# 문학 KDC는 810이 90%라 KDC별 균등 상한(x4)으로도 810이 대부분을 차지한다.
PLAN_V5 = [
    ("문학",     ['810', '800', '840', '830', '850', '860', '820', '890', '870', '880'], 350_000_000),
    ("자연과학", ['400', '410', '420', '430', '440', '450', '470', '480', '490'], None),
    ("역사",     ['910', '900', '980', '990', '920', '940', '930', '950', '960'], 120_000_000),
    ("기술과학", ['510', '590', '530', '550', '570', '520', '560', '540', '500', '580'], 90_000_000),
    ("사회과학", ['320', '360', '370', '380', '390'], 50_000_000),
    ("예술·언어", ['690', '600', '650', '680', '610', '670', '700', '710', '740', '730'], 40_000_000),
]

ZW = re.compile(r"[​‌‍﻿]")
MULTI_SP = re.compile(r"[ \t]{2,}")

# ── 참고문헌·주석 구간 (--drop-refs)
# AI Hub가 라틴 문자를 제거하면서 참고문헌을 **한글 음차**로 남겼다.
#   "디 쩜 , 떠블유 쩜"  = "D. W."
#   "피피 쩜 96101"      = "pp. 96-101"
#   "씨알오 대쉬"        = "CRO-"
# 문장이 아니라 나열이라 모델에게 나쁜 데이터다.
# 실측(run 04 말뭉치): 4,217권 중 1,281권(30.4%)에 등장, 오염 문단 1.688%.
#
# **run 04에서는 끄고 돌렸다.** 12층 비교 실험이 6층과 같은 데이터를 써야 하므로,
# 그 비교가 끝난 뒤(run 06~)에 켠다.
_LETTERS = ("에이|비|씨|디|이|에프|지|에이치|아이|제이|케이|엘|엠|엔|오|"
            "피|큐|알|에스|티|유|브이|떠블유|엑스|와이|지드|피피")
REF_NOISE = re.compile(r"(?:" + _LETTERS + r")\s*쩜")
REF_MIN_HITS = 2                     # 한 문단에 2회 이상이면 참고문헌으로 본다


def is_reference(text):
    """참고문헌·주석 나열인가. 한 문단에 음차가 REF_MIN_HITS회 이상."""
    return len(REF_NOISE.findall(text)) >= REF_MIN_HITS


def clean(t):
    t = ZW.sub("", t).replace("\r\n", "\n").replace("\r", "\n")
    return MULTI_SP.sub(" ", unicodedata.normalize("NFC", t)).strip()


def find_zip(kdc):
    z = glob.glob("data/ai hub/029.*/**/TL_{}.zip".format(kdc), recursive=True)
    return z[0] if z else None


def read_kdc(kdc, budget=None, drop_refs=False):
    """한 KDC를 읽어 {info키: [문단...]}. budget(글자) 채우면 중단."""
    zp = find_zip(kdc)
    if not zp:
        return {}, 0
    groups = collections.defaultdict(list)
    total = 0
    with zipfile.ZipFile(zp) as z:
        chunks = sorted(x for x in z.namelist()
                        if 'TEXT' in x.upper() and x.endswith('.json'))
        for name in chunks:
            for p in json.loads(z.read(name).decode('utf-8-sig'))['paragraphs']:
                txt = clean("\n".join(s['text'] for s in p['sentences']))
                if len(txt) < 20:
                    continue
                if drop_refs and is_reference(txt):
                    read_kdc.dropped += 1
                    continue
                key = json.dumps(p['info'], sort_keys=True, ensure_ascii=False)
                groups[key].append(txt)
                total += len(txt) + 2
            if budget and total >= budget:
                break
    return groups, total


def full_dump(out_path, drop_refs):
    """코퍼스 v6 (400M, notes/25): 029 전량 — TL·VL 모든 zip, 상한 없음.

    v5처럼 그룹 전체를 메모리에 모으면 54억자라 버겁다. zip 하나씩 읽어 책(info 그룹)으로 묶고 바로 쓴다.
    한 책이 TL과 VL에 나뉘어 있으면 두 줄이 된다 — 문단 순서가 원래 섞여 있어 손해가 없다.
    """
    read_kdc.dropped = 0
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    zs = sorted(glob.glob("data/ai hub/029.*/**/*.zip", recursive=True))
    tot = n_books = 0
    by_kdc = collections.Counter()
    with open(out_path, 'w', encoding='utf-8') as out:
        for zp in zs:
            groups = collections.defaultdict(list)
            with zipfile.ZipFile(zp) as z:
                for name in sorted(x for x in z.namelist() if 'TEXT' in x.upper() and x.endswith('.json')):
                    for p in json.loads(z.read(name).decode('utf-8-sig'))['paragraphs']:
                        txt = clean("\n".join(s['text'] for s in p['sentences']))
                        if len(txt) < 20:
                            continue
                        if drop_refs and is_reference(txt):
                            read_kdc.dropped += 1
                            continue
                        groups[json.dumps(p['info'], sort_keys=True, ensure_ascii=False)].append(txt)
            if not groups:
                continue
            for key, paras in groups.items():
                text = "\n\n".join(paras)
                if len(text) < 2000:
                    continue
                info = json.loads(key)
                kdc = str(info.get('kdc', ''))
                out.write(json.dumps({"kdc": kdc, "kdc_name": KDC_NAME.get(kdc, kdc),
                                      "published_year": info.get('published_year'),
                                      "author": info.get('author') or None, "n_paragraphs": len(paras),
                                      "text": text, "n_chars": len(text)}, ensure_ascii=False) + "\n")
                n_books += 1; tot += len(text); by_kdc[KDC_NAME.get(kdc, kdc)] += len(text)
            print("  {} · 누적 {:,}권 · {:.1f}억자".format(os.path.basename(zp), n_books, tot / 1e8), flush=True)
    print("\n029 전량 → {} · {:,}권 · {:,}자 · 참고문헌 문단 제거 {:,}".format(out_path, n_books, tot, read_kdc.dropped))
    for k, c in by_kdc.most_common(12):
        print("  {:<10} {:6.2f}억자 {:5.1f}%".format(k, c / 1e8, c / tot * 100))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drop-refs", action="store_true",
                    help="참고문헌 음차 문단 제거 (run 06~에서 사용, run 04는 끄고 돌렸다)")
    ap.add_argument("--plan", default="v4", choices=["v4", "v5", "v6"],
                    help="v4: 과학 전량+문학·역사·기술 각 1,800만자 (run08~24). v5: 문학 우선 7.7억자")
    ap.add_argument("--out", default=DST)
    ap.add_argument("--per-mult", type=int, default=2,
                    help="KDC별 상한 = 그룹 예산/KDC수 x 이 값. 한 KDC가 지배적이면 키운다")
    args = ap.parse_args()
    if args.plan == "v6":
        return full_dump(args.out, args.drop_refs)
    plan = PLAN_V5 if args.plan == "v5" else PLAN
    read_kdc.dropped = 0
    rng = random.Random(SEED)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out = open(args.out, 'w', encoding='utf-8')
    report = []
    n_books = 0

    for gname, kdcs, budget in plan:
        got = 0
        # 목표가 있으면 KDC별로 고르게 나눠 담는다 (한 분류에 쏠리지 않게)
        per = (budget // len(kdcs) * args.per_mult) if budget else None
        picked = []
        for kdc in kdcs:
            if budget and got >= budget:
                break
            groups, _ = read_kdc(kdc, per, args.drop_refs)
            books = list(groups.items())
            rng.shuffle(books)                      # 책 단위 무작위 추출
            for key, paras in books:
                text = "\n\n".join(paras)
                if len(text) < 2000:                # 너무 짧은 그룹은 버린다
                    continue
                info = json.loads(key)
                picked.append({
                    "group": gname, "kdc": str(info.get('kdc', kdc)),
                    "kdc_name": KDC_NAME.get(kdc, kdc),
                    "published_year": info.get('published_year'),
                    "author": info.get('author') or None,
                    "n_paragraphs": len(paras),
                    "text": text, "n_chars": len(text),
                })
                got += len(text)
                if budget and got >= budget:
                    break
            print("  {} / KDC {} {:<12} 누적 {:>6.1f}M자".format(
                gname, kdc, KDC_NAME.get(kdc, ''), got / 1e6), flush=True)

        for r in picked:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
        n_books += len(picked)
        report.append((gname, len(picked), got))
        print("[{}] 책 {:,}권 · {:,}자\n".format(gname, len(picked), got), flush=True)

    out.close()

    print("=" * 58)
    print("{:<12}{:>8}{:>14}{:>8}".format("구성", "책", "글자", "비중"))
    print("-" * 58)
    tot = sum(r[2] for r in report)
    for g, nb, c in report:
        print("{:<12}{:>8,}{:>13,.1f}M{:>7.1f}%".format(g, nb, c / 1e6, c / tot * 100))
    print("-" * 58)
    print("{:<12}{:>8,}{:>13,.1f}M".format("합계", n_books, tot / 1e6))
    print("\n-> {}  ({:.0f} MB)".format(args.out, os.path.getsize(args.out) / 1e6))
    print("예상 토큰: 약 {:.0f}M (1.8자/토큰 가정, BPE 훈련 후 실측)".format(tot / 1.8 / 1e6))
    if args.drop_refs:
        print("참고문헌 문단 제거: {:,}개".format(read_kdc.dropped))


if __name__ == '__main__':
    main()
