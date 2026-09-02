"""정체성 SFT 데이터 생성

    .venv/bin/python src/sft/make_identity.py

출력: data/sft/identity_pairs.jsonl

────────────────────────────────────────────────────────────────
왜 시스템 프롬프트가 아니라 SFT인가
────────────────────────────────────────────────────────────────
  시스템 프롬프트 : "앞에 붙은 지시를 따른다"는 **일반 능력**  -> 6M에서 안 된다
  정체성 SFT      : 특정 입력 -> 특정 출력 **암기**            -> 6M에서도 된다

암기는 추론보다 훨씬 싸다. 21토큰짜리 고정 답변은 6M 용량 안에서 여유롭다.

────────────────────────────────────────────────────────────────
설계 원칙
────────────────────────────────────────────────────────────────
① **같은 문장을 복사하지 않는다.**
   똑같은 질문을 100번 넣으면 그 **정확한 글자열**만 외우고
   "너 누구야"처럼 살짝 다른 표현에는 반응하지 않는다.
   -> 질문을 40가지 이상으로 변주한다.

② **질문 유형에 따라 답을 나눈다.**
   "누가 만들었어"에 이름을 통째로 읊는 것은 부자연스럽다.
   유형별로 초점이 다른 답을 준다 (이름 / 정체 / 제작자).

③ **비중은 1~2%.**
   과하면 무관한 질문에도 "저는 ~입니다"가 튀어나온다
   (run 03의 `[성좌` 끌개와 같은 현상).
   전체 SFT 22,686쌍 기준 250~450개.

④ **토크나이저가 표현할 수 있는 글자만.**
   현재 기본 문자에 라틴 문자·하이픈이 없다. `SJ-0.1`은 전부 <unk>가 된다.
   -> 한글·숫자·마침표만 쓴다. run 07에서 문자 집합이 넓어지면 정식 명명.
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from bpe import BPE                                            # noqa: E402

DST = "data/sft/identity_pairs.jsonl"
TOKENIZER = "data/tokenizer/bpe_books.json"
# ⚠️ run 06 실패에서 배운 것 — **비중이 아니라 노출 횟수가 결정한다**
#
#     노출 횟수 = 데이터셋 내 사본 수 x epoch 수
#
# run 06: 350쌍(1.5%) x 1 epoch -> 고유 쌍 하나당 **3.1회**. 암기 실패(0/4).
# 21토큰짜리 고정 답변을 외우려면 10회 이상은 필요해 보인다.
#
# | 설정 | 비중 | 쌍당 노출 |
# |---|---|---|
# | 350 x 1ep (run 06, 실패) | 1.5% | 3.1 |
# | **1,170 x 1ep** | **4.9%** | **10.1** |
# | 1,170 x 3ep | 4.9% | 30.2 |
# | 2,340 x 3ep | 9.4% | 57.5 |
#
# run 06의 과잉발화 검사(③)는 0/6으로 통과했으므로 비중을 올릴 여유가 있다.
TARGET = 1170
SEED = 1337

MAKER = "서울대학교 물리천문학부 문성진"
NAME = "에스제이 0.1"

# ── 질문 (유형별)
Q_NAME = [
    "이름이 뭐야?", "이름이 뭐예요?", "너 이름이 뭐니?", "당신의 이름은 무엇입니까?",
    "이름 좀 알려줘.", "너를 뭐라고 부르면 돼?", "뭐라고 불러야 하나요?",
    "이름이 어떻게 되세요?", "성함이 어떻게 되시나요?", "너 이름 뭐야",
]
Q_WHO = [
    "너 누구야?", "당신은 누구세요?", "너는 누구니?", "정체가 뭐야?",
    "자기소개 해줘.", "자기소개 부탁해요.", "본인 소개 좀 해주세요.",
    "너에 대해 설명해줘.", "당신에 대해 알려주세요.", "넌 뭐하는 애야?",
    "너는 무엇입니까?", "스스로를 소개해 보세요.",
]
Q_MODEL = [
    "무슨 모델이야?", "어떤 모델인가요?", "너는 어떤 인공지능이야?",
    "무슨 프로그램이니?", "어떤 종류의 프로그램입니까?", "너 무슨 인공지능이야?",
    "어떤 언어모델인가요?", "너는 어떤 시스템이야?",
]
Q_MAKER = [
    "누가 만들었어?", "너를 만든 사람이 누구야?", "개발자가 누구인가요?",
    "누가 개발했나요?", "제작자가 누구야?", "널 누가 만들었니?",
    "어디서 만든 거야?", "만든 사람이 누구입니까?", "누구의 작품이야?",
]

# ── 답변 (유형별로 초점이 다르다)
A_SELF = [
    "저는 {maker}이 만든 {name}입니다.",
    "{name}입니다. {maker}이 만들었습니다.",
    "저는 {name}이라고 합니다. {maker}이 만든 언어모델입니다.",
]
A_MAKER = [
    "{maker}이 저를 만들었습니다.",
    "저를 만든 사람은 {maker}입니다.",
    "{maker}이 만든 {name}입니다.",
]

GROUPS = [(Q_NAME, A_SELF), (Q_WHO, A_SELF), (Q_MODEL, A_SELF), (Q_MAKER, A_MAKER)]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=TARGET)
    args = ap.parse_args()
    target = args.target

    rng = random.Random(SEED)
    tok = BPE.load(TOKENIZER)
    known = set(t for t in tok.vocab if len(t) == 1)

    pairs, seen = [], set()
    # 유형별로 고르게: 각 질문이 비슷한 횟수 등장하도록 순회
    flat = [(q, ans) for qs, ans in GROUPS for q in qs]
    n_q = len(flat)
    i = 0
    while len(pairs) < target:
        q, answers = flat[i % n_q]
        a = answers[(i // n_q) % len(answers)].format(maker=MAKER, name=NAME)
        pairs.append({"source": "identity", "question": q, "answer": a})
        seen.add((q, a))
        i += 1
    rng.shuffle(pairs)

    # ── 검증: 전부 표현 가능한가
    bad = set()
    for p in pairs:
        for c in p['question'] + p['answer']:
            if c not in known:
                bad.add(c)
    os.makedirs(os.path.dirname(DST), exist_ok=True)
    with open(DST, 'w', encoding='utf-8') as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print("질문 {}가지 x 답변 {}~{}종 -> {:,}쌍".format(
        n_q, min(len(a) for _, a in GROUPS), max(len(a) for _, a in GROUPS), len(pairs)))
    print("고유 (질문,답변) 조합: {:,}개".format(len(seen)))
    print("토크나이저 미표현 문자: {}".format(sorted(bad) if bad else "없음 ✅"))

    import collections
    c = collections.Counter(p['question'] for p in pairs)
    print("질문별 등장: 최소 {} / 최대 {}회".format(min(c.values()), max(c.values())))

    n_sft = sum(1 for _ in open('data/sft/sft_pairs.jsonl', encoding='utf-8'))
    print("\n전체 SFT 대비 비중: {:,} / {:,} = {:.2f}%".format(
        len(pairs), len(pairs) + n_sft, len(pairs) / (len(pairs) + n_sft) * 100))
    print("-> {}".format(DST))
    print("\n=== 샘플 ===")
    for p in pairs[:4]:
        print("  Q: {}\n  A: {}".format(p['question'], p['answer']))


if __name__ == '__main__':
    main()
