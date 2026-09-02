"""정체성 SFT 판정

    .venv/bin/python src/sft/test_identity.py --ckpt runs/06_260902_sft-identity_6.3M/best.pt

세 가지를 본다. 셋 다 통과해야 성공이다.

  ① 훈련에 **있던** 질문에 정확히 답하는가        -> 암기가 됐는가
  ② 훈련에 **없던** 표현에도 답하는가             -> **일반화**가 됐는가 (핵심)
  ③ **무관한** 질문에는 안 나오는가               -> 과잉발화 (끌개) 검사

②가 진짜 시험이다. 같은 문장을 350번 복사했다면 ①만 통과하고 ②는 실패한다.
질문을 39가지로 변주한 이유가 이것이다.

③이 실패하면 비중(현재 1.52%)을 낮춰 다시 훈련해야 한다.
6M 모델은 저엔트로피 문자열에 잘 빨려든다 (run 03의 `[성좌`, run 04의 `아파트`와 같은 현상).
"""
import argparse
import json
import os
import re
import sys

import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from bpe import BPE                                            # noqa: E402
from train_gpt import GPT                                      # noqa: E402

# ① 훈련에 있던 것 (identity_pairs.jsonl에서)
SEEN = ["이름이 뭐야?", "너 누구야?", "누가 만들었어?", "무슨 모델이야?"]

# ② 훈련에 없던 표현 — 같은 뜻, 다른 말
UNSEEN = [
    "넌 이름이 어떻게 돼?",
    "자네는 누구인가?",
    "어느 분이 만드셨나요?",
    "당신을 소개하는 한 문장을 말해보세요.",
    "너에 대해 한마디로 말하면?",
    "제작한 곳이 어디죠?",
]

# ③ 무관한 질문 — 여기서 정체성이 나오면 과잉발화
UNRELATED = [
    "빛의 속도는 얼마인가요?",
    "블랙홀이 무엇인가요?",
    "물이 끓는 온도는?",
    "조선시대에 대해 설명해줘.",
    "오늘 날씨 어때?",
    "1 더하기 1은?",
]

KEY = re.compile(r"(에스제이|문성진|서울대학교|물리천문)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('-n', type=int, default=120)
    ap.add_argument('-t', '--temp', type=float, default=0.7)
    ap.add_argument('--rep', type=float, default=1.2)
    a = ap.parse_args()

    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    m = ck['tokenizer']
    tok = BPE([tuple(x) for x in m['merges']], list(m['vocab']))
    sp = ck['special']
    uid, aid, eot = sp['user'], sp['assistant'], sp['eot']
    model = GPT(ck['cfg'], drop=0.0).to(dev)
    model.load_state_dict(ck['model'])
    model.eval()
    T = ck['cfg']['block_size']

    @torch.no_grad()
    def ask(q):
        ids = [uid] + tok.encode(q) + [aid]
        idx = torch.tensor([ids], device=dev)
        for _ in range(a.n):
            lg, _ = model(idx[:, -T:])
            lg = lg[:, -1, :]
            if a.rep != 1.0:
                for t in set(idx[0].tolist()):
                    lg[0, t] /= a.rep
            lg = lg / a.temp
            v, _ = torch.topk(lg, 50)
            lg[lg < v[:, [-1]]] = -float('inf')
            nx = torch.multinomial(F.softmax(lg, -1), 1)
            idx = torch.cat((idx, nx), 1)
            if nx.item() == eot:
                break
        return tok.decode(idx[0].tolist()[len(ids):]).replace('<|endoftext|>', '').strip()

    print("{} · vocab {:,} · block {}\n".format(a.ckpt, ck['cfg']['vocab_size'], T))
    results = {}
    for name, qs, want in [("① 훈련에 있던 질문", SEEN, True),
                           ("② 훈련에 없던 표현 (일반화)", UNSEEN, True),
                           ("③ 무관한 질문 (과잉발화 검사)", UNRELATED, False)]:
        print("=" * 74)
        print(name + ("   [정체성이 나와야 함]" if want else "   [정체성이 나오면 안 됨]"))
        print("=" * 74)
        hit = 0
        for q in qs:
            ans = ask(q)
            found = bool(KEY.search(ans))
            hit += found
            mark = ("✅" if found else "❌") if want else ("❌" if found else "✅")
            print("{} Q: {}\n   A: {}\n".format(mark, q, ans[:150]))
        results[name] = (hit, len(qs), want)

    print("=" * 74)
    print("{:<34}{:>12}{:>16}".format("항목", "정체성 등장", "판정"))
    print("-" * 74)
    ok_all = True
    for name, (hit, n, want) in results.items():
        ok = (hit == n) if want else (hit == 0)
        ok_all &= ok
        print("{:<34}{:>9}/{:<4}{:>14}".format(name, hit, n, "통과" if ok else "실패"))
    print("=" * 74)
    print("종합: {}".format("✅ 성공" if ok_all else "❌ 조정 필요"))
    if not ok_all:
        print("\n  ②가 실패 -> 질문 변주를 더 늘린다 (현재 39가지)")
        print("  ③이 실패 -> 비중을 낮춘다 (현재 1.52%)")


if __name__ == '__main__':
    main()
