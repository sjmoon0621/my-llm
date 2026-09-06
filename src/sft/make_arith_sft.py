"""산술 문답 SFT 데이터 — 사전학습에서 배운 계산을 질문·답변 형식으로 꺼내 쓰게

    .venv/bin/python src/sft/make_arith_sft.py --n 2000

────────────────────────────────────────────────────────────────
왜 필요한가
────────────────────────────────────────────────────────────────
run14는 4자리 덧셈을 받아올림까지 완주한다(100%). 그런데 그건 **문서 형식**
(`5475 + 7090을 계산한다.\\n일의 자리: ...`)에서만이고, SFT 데이터에는
산술이 하나도 없다. `<|user|>5475 + 7090은?<|assistant|>` 형식은 본 적이 없다.

SFT를 돌리면 그 형식으로 답하는 법을 배우는데, 산술이 빠져 있으면
"계산할 줄은 아는데 물어보면 못 하는" 상태가 된다.

────────────────────────────────────────────────────────────────
사전학습 데이터의 결함을 여기서 고친다
────────────────────────────────────────────────────────────────
make_arith.py는 `randint(10, 9999)`로 **값을** 균등하게 뽑아서
81%가 4자리+4자리가 됐다. 2자리는 0.9%뿐이라 모델이 2자리를 못 한다.

여기서는 **자릿수를 먼저 균등하게 고르고** 그 안에서 값을 뽑는다.
그러면 1~4자리가 고루 나온다.

────────────────────────────────────────────────────────────────
답변은 풀이형으로
────────────────────────────────────────────────────────────────
직접 답만 주면 "계산 없이 답을 외우는" 쪽으로 학습된다.
풀이를 쓰게 하면 토큰 열에 계산을 펼치게 되고, 이게 나중 CoT의 씨앗이 된다.
(짧은 한 자리 문제는 풀이가 과하므로 직접형으로 둔다)
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from make_arith import EUL, EUN, GWA, add_worked, sub_worked, mul_worked   # noqa: E402


def pick(r, d):
    """자릿수 d짜리 수 하나."""
    return r.randint(10 ** (d - 1), 10 ** d - 1) if d > 1 else r.randint(0, 9)


def q_add(r, a, b):
    return r.choice([
        "{} + {}{} 얼마야?".format(a, b, J(b, "은", "는")),
        "{} 더하기 {}{}?".format(a, b, J(b, "은", "는")),
        "{} {}{} 더하면 얼마인가요?".format(GWA(a), b, J(b, "을", "를")),
        "{} + {} 계산해줘.".format(a, b),
        "{}에 {} 더한 값은?".format(a, EUL(b)),
        "{} {}의 합을 알려줘.".format(GWA(a), b),
    ])


def q_sub(r, a, b):
    return r.choice([
        "{} - {}{} 얼마야?".format(a, b, J(b, "은", "는")),
        "{} 빼기 {}{}?".format(a, b, J(b, "은", "는")),
        "{}에서 {} 빼면?".format(a, EUL(b)),
        "{} - {} 계산해줘.".format(a, b),
        "{} {}의 차를 알려줘.".format(GWA(a), b),
    ])


def q_mul(r, a, b):
    return r.choice([
        "{} × {}{} 얼마야?".format(a, b, J(b, "은", "는")),
        "{} 곱하기 {}{}?".format(a, b, J(b, "은", "는")),
        "{}에 {} 곱하면?".format(a, EUL(b)),
        "{} × {} 계산해줘.".format(a, b),
    ])


def J(n, w, wo):
    from make_arith import J as _J
    return _J(n, w, wo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--out', default='data/sft/arith_sft.jsonl')
    ap.add_argument('--seed', type=int, default=20260905)
    a = ap.parse_args()

    r = random.Random(a.seed)
    out = []
    for _ in range(a.n):
        k = r.random()
        # 자릿수를 **균등하게** 고른다 (사전학습 데이터의 4자리 편중을 여기서 보정)
        d1, d2 = r.randint(1, 4), r.randint(1, 4)
        if k < 0.45:                                   # 덧셈
            x, y = pick(r, d1), pick(r, d2)
            q = q_add(r, x, y)
            ans = (add_worked(x, y) if max(d1, d2) > 1
                   else "{} + {} = {}입니다.".format(x, y, x + y))
        elif k < 0.75:                                 # 뺄셈 (음수 방지)
            x, y = pick(r, d1), pick(r, d2)
            x, y = max(x, y), min(x, y)
            q = q_sub(r, x, y)
            ans = (sub_worked(x, y) if len(str(x)) > 1
                   else "{} - {} = {}입니다.".format(x, y, x - y))
        else:
            # 곱셈은 **두 자리 × 한 자리**만. 사전학습이 그 범위만 다뤘다
            # (make_arith.py: randint(11,99) × randint(2,9)).
            # 안 배운 범위를 SFT로 물어보면 틀린 답을 자신 있게 말하는 법을 가르치게 된다.
            x, y = r.randint(11, 99), r.randint(2, 9)
            q = q_mul(r, x, y)
            ans = mul_worked(x, y)
        out.append({"source": "arith", "question": q, "answer": ans})

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        for d in out:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print("-> {}  ({:,}쌍)".format(a.out, len(out)))


if __name__ == '__main__':
    main()
