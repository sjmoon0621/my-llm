"""산술·논리 합성 데이터 — 사전학습 코퍼스에 섞을 것

    .venv/bin/python src/make_arith.py --chars 8000000

────────────────────────────────────────────────────────────────
왜 사전학습에 넣는가 (SFT가 아니라)
────────────────────────────────────────────────────────────────
추론 증류(R1-Distill 방식)는 **베이스 모델이 이미 그 능력을 갖고 있어야** 작동한다.
RL이든 증류든 분포 안에 있는 것을 증폭할 뿐, 없는 것을 만들지 못한다.
우리 모델은 "1 더하기 1은?"에 정체성 답변을 한다 — 증폭할 게 없다.

그래서 순서가 이렇다:
  1. **사전학습**에 산술을 섞어 베이스가 실제로 덧셈을 할 수 있게 만든다  <- 이 파일
  2. 그 다음에 단계별 풀이를 SFT로 얹는다 (사고 과정)

────────────────────────────────────────────────────────────────
⚠️ 토크나이저를 먼저 고쳐야 한다
────────────────────────────────────────────────────────────────
bpe_v2는 숫자를 이렇게 쪼갠다:  123 -> '12','3'  /  456 -> '4','5','6'
자릿수가 대응되지 않아 **받아올림을 배울 수 없다.**
`BPE.train(..., no_digit_merge=True)`로 다시 만들어야 이 데이터가 의미를 갖는다.
그렇게 하면 vocab이 바뀌므로 **모델도 처음부터 다시 훈련**해야 한다.

────────────────────────────────────────────────────────────────
두 가지 형식을 모두 넣는 이유
────────────────────────────────────────────────────────────────
  직접형  "37 + 45 = 82"                 -> 답의 분포를 익힌다
  풀이형  "일의 자리: 7 + 5 = 12..."      -> **절차**를 익힌다. 나중 CoT의 씨앗

풀이형만 넣으면 짧은 답을 못 하고, 직접형만 넣으면 표를 외운다. 섞어야 한다.
표현도 여러 갈래로 둔다 — 정체성 SFT에서 문장 하나만 반복했을 때
암기는 되고 일반화가 안 됐던 것과 같은 이유다(run 06 -> 07).
"""
import argparse
import json
import random

# 한국어 수사의 받침 유무 — 조사를 고르는 데 쓴다.
#   1 일(ㄹ) 3 삼(ㅁ) 6 육(ㄱ) 7 칠(ㄹ) 8 팔(ㄹ)  -> 받침 있음
#   2 이  4 사  5 오  9 구                        -> 받침 없음
#   0으로 끝나면 읽을 때 십/백/천/만으로 끝나므로 받침 있음 (20=이십, 100=백)
BATCHIM = {0, 1, 3, 6, 7, 8}


def J(n, with_b, without_b):
    """수 n 뒤에 붙일 조사를 고른다. J(7,'을','를') -> '을'"""
    return with_b if int(str(n)[-1]) in BATCHIM else without_b


def EUL(n):
    return "{}{}".format(n, J(n, "을", "를"))


def EUN(n):
    return "{}{}".format(n, J(n, "은", "는"))


def GWA(n):
    return "{}{}".format(n, J(n, "과", "와"))


def _digits(n):
    return [int(c) for c in str(n)]


# ─────────────────────────────────────────────── 덧셈
def add_worked(a, b):
    """자리별 받아올림을 그대로 풀어쓴다. 일의 자리부터 — 실제 계산 순서."""
    da, db = _digits(a)[::-1], _digits(b)[::-1]
    names = ["일", "십", "백", "천", "만"]
    lines = ["{} + {} 계산한다.".format(a, EUL(b))]
    carry = 0
    for i in range(max(len(da), len(db))):
        x = da[i] if i < len(da) else 0
        y = db[i] if i < len(db) else 0
        s = x + y
        if carry:
            lines.append("{}의 자리: {} + {} = {}. 올림 {} 더하면 {}.{}".format(
                names[i], x, y, s, EUL(carry), s + carry,
                " {} 쓰고 {} 올린다.".format(EUL((s + carry) % 10), EUL((s + carry) // 10))
                if s + carry >= 10 else ""))
        else:
            lines.append("{}의 자리: {} + {} = {}.{}".format(
                names[i], x, y, s,
                " {} 쓰고 1을 올린다.".format(EUL(s % 10)) if s >= 10 else ""))
        carry = (s + carry) // 10
    if carry:
        lines.append("마지막 올림 {} 앞에 쓴다.".format(EUL(carry)))
    lines.append("따라서 {} + {} = {}이다.".format(a, b, a + b))
    return "\n".join(lines)


def sub_worked(a, b):
    """a >= b 전제. 받아내림."""
    da, db = _digits(a)[::-1], _digits(b)[::-1]
    names = ["일", "십", "백", "천", "만"]
    lines = ["{} - {} 계산한다.".format(a, EUL(b))]
    borrow = 0
    for i in range(len(da)):
        x = da[i] - borrow
        y = db[i] if i < len(db) else 0
        if x < y:
            lines.append("{}의 자리: {}에서 {}를 뺄 수 없으므로 윗자리에서 하나 빌린다. "
                         "{} - {} = {}.".format(names[i], x, y, x + 10, y, x + 10 - y))
            borrow = 1
        else:
            lines.append("{}의 자리: {} - {} = {}.".format(names[i], x, y, x - y))
            borrow = 0
    lines.append("따라서 {} - {} = {}이다.".format(a, b, a - b))
    return "\n".join(lines)


def mul_worked(a, b):
    """두 자리 x 한 자리."""
    da = _digits(a)[::-1]
    names = ["일", "십", "백", "천", "만"]
    lines = ["{} × {} 계산한다.".format(a, EUL(b))]
    carry = 0
    for i, x in enumerate(da):
        s = x * b + carry
        lines.append("{}의 자리: {} × {} = {}.{}{}".format(
            names[i], x, b, x * b,
            " 올림 {} 더하면 {}.".format(EUL(carry), s) if carry else "",
            " {} 쓰고 {} 올린다.".format(EUL(s % 10), EUL(s // 10)) if s >= 10 else ""))
        carry = s // 10
    if carry:
        lines.append("마지막 올림 {} 앞에 쓴다.".format(EUL(carry)))
    lines.append("따라서 {} × {} = {}이다.".format(a, b, a * b))
    return "\n".join(lines)


# ─────────────────────────────────────────────── 직접형 (표현 변주)
def add_direct(r, a, b):
    c = a + b
    return r.choice([
        "{} + {} = {}".format(a, b, c),
        "{}에 {} 더하면 {}이다.".format(a, EUL(b), c),
        "{} {}의 합은 {}이다.".format(GWA(a), b, c),
        "{} 더하기 {} {}이다.".format(a, EUN(b), c),
    ])


def sub_direct(r, a, b):
    c = a - b
    return r.choice([
        "{} - {} = {}".format(a, b, c),
        "{}에서 {} 빼면 {}이다.".format(a, EUL(b), c),
        "{} {}의 차는 {}이다.".format(GWA(a), b, c),
        "{} 빼기 {} {}이다.".format(a, EUN(b), c),
    ])


def mul_direct(r, a, b):
    c = a * b
    return r.choice([
        "{} × {} = {}".format(a, b, c),
        "{}에 {} 곱하면 {}이다.".format(a, EUL(b), c),
        "{} {}의 곱은 {}이다.".format(GWA(a), b, c),
        "{} 곱하기 {} {}이다.".format(a, EUN(b), c),
    ])


def compare(r):
    a, b = r.randint(1, 9999), r.randint(1, 9999)
    if a == b:
        return "{} {} 같다.".format(GWA(a), EUN(b))
    hi, lo = max(a, b), min(a, b)
    return r.choice([
        "{} > {}".format(hi, lo),
        "{} {}보다 크다.".format(EUN(hi), lo),
        "{} {}보다 작다.".format(EUN(lo), hi),
        "{} {} 중 더 큰 수는 {}이다.".format(GWA(a), b, hi),
    ])


def order(r):
    n = r.randint(3, 5)
    xs = [r.randint(1, 9999) for _ in range(n)]
    up = sorted(xs)
    if r.random() < 0.5:
        return "{} 작은 수부터 늘어놓으면 {}이다.".format(
            EUL(", ".join(map(str, xs))), ", ".join(map(str, up)))
    return "{} 큰 수부터 늘어놓으면 {}이다.".format(
        EUL(", ".join(map(str, xs))), ", ".join(map(str, up[::-1])))


# ─────────────────────────────────────────────── 논리
SETS = [("새", "날개가 있는 동물"), ("고래", "포유류"), ("금속", "전기가 통하는 물질"),
        ("정사각형", "직사각형"), ("소수", "1보다 큰 자연수"), ("별", "빛을 내는 천체"),
        ("얼음", "물의 상태"), ("전자", "전하를 띤 입자")]
NAMES = ["가", "나", "다", "라", "마"]


def logic(r):
    kind = r.randint(0, 2)
    if kind == 0:                                   # 삼단논법
        a, b = r.choice(SETS)
        x = r.choice(NAMES)
        return ("모든 {}은 {}이다.\n{}는 {}이다.\n따라서 {}는 {}이다."
                .format(a, b, x, a, x, b))
    if kind == 1:                                   # 대우
        a, b = r.choice(SETS)
        return ("{}이면 {}이다.\n{}이 아니면 {}이 아니다."
                .format(a, b, b, a))
    x, y, z = r.sample(NAMES, 3)                    # 이행성
    return ("{}는 {}보다 크다.\n{}는 {}보다 크다.\n따라서 {}는 {}보다 크다."
            .format(x, y, y, z, x, z))


def one(r, p_worked):
    """문제 하나. 풀이형 확률 p_worked."""
    k = r.random()
    if k < 0.30:                                    # 덧셈
        a, b = r.randint(10, 9999), r.randint(10, 9999)
        return add_worked(a, b) if r.random() < p_worked else add_direct(r, a, b)
    if k < 0.55:                                    # 뺄셈 (a >= b)
        a, b = r.randint(10, 9999), r.randint(10, 9999)
        a, b = max(a, b), min(a, b)
        return sub_worked(a, b) if r.random() < p_worked else sub_direct(r, a, b)
    if k < 0.75:                                    # 곱셈
        a, b = r.randint(11, 99), r.randint(2, 9)
        return mul_worked(a, b) if r.random() < p_worked else mul_direct(r, a, b)
    if k < 0.85:
        return compare(r)
    if k < 0.93:
        return order(r)
    return logic(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--chars', type=int, default=8_000_000,
                    help='목표 글자 수. corpus_v2가 약 295M자이므로 8M이면 약 2.7%%')
    ap.add_argument('--out', default='data/cleaned/arith/arith.jsonl')
    ap.add_argument('--doc-chars', type=int, default=3000,
                    help='문서 하나의 크기. books/wiki와 비슷하게 두어야 '
                         'val 층화 추출이 왜곡되지 않는다')
    ap.add_argument('--p-worked', type=float, default=0.45,
                    help='풀이형 비율. 나머지는 직접형')
    ap.add_argument('--seed', type=int, default=1337)
    a = ap.parse_args()

    import os
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    r = random.Random(a.seed)

    total, ndoc, nprob = 0, 0, 0
    with open(a.out, 'w', encoding='utf-8') as f:
        while total < a.chars:
            buf, n = [], 0
            while n < a.doc_chars:
                s = one(r, a.p_worked)
                buf.append(s)
                n += len(s) + 2
                nprob += 1
            text = "\n\n".join(buf)
            # group_of()가 kdc_name을 보고 층화 그룹을 만든다 (bpe_corpus.py:51)
            f.write(json.dumps({"kdc_name": "합성-산술", "title": "산술 {}".format(ndoc),
                                "text": text, "n_chars": len(text)},
                               ensure_ascii=False) + "\n")
            total += len(text)
            ndoc += 1

    print("-> {}".format(a.out))
    print("   {:,}문서 · {:,}문제 · {:,}자 ({:.1f}M)".format(
        ndoc, nprob, total, total / 1e6))
    print("   풀이형 비율 {:.0%} · 문서당 약 {:,}자".format(a.p_worked, a.doc_chars))


if __name__ == '__main__':
    main()
