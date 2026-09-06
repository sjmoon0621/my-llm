"""다중 턴 SFT 데이터 — `<|user|>`를 위치 0 밖에서 보게 한다

    .venv/bin/python src/sft/make_multiturn.py --switch 4000

────────────────────────────────────────────────────────────────
왜 필요한가
────────────────────────────────────────────────────────────────
train_sft.py가 시퀀스를 `[uid] + q + [aid] + a + [eot]` 로만 만들어서,
33,741개 예시 **전부**에서 `<|user|>`가 위치 0에만 나타났다. 다른 위치 0건.

그 결과 모델은 `<|user|>`를 "새 질문의 시작"이 아니라 "글의 시작"으로 배웠고,
`<|endoftext|>`도 "대화 종료"가 아니라 "답변의 끝"으로만 안다.
Ollama에서 2턴째 질문을 하면 앞 답변을 계속 이어쓰는 이유가 이것이다.
(실측: "블랙홀이 뭐야?" 뒤에 "물이 끓는 온도는?" -> 블랙홀 답변이 계속됨)

────────────────────────────────────────────────────────────────
두 유형 — 비용이 다르다
────────────────────────────────────────────────────────────────
  switch    2턴이 서로 무관. 앞 턴을 **무시**하는 법을 배운다.
            기존 쌍을 무작위로 이어붙이면 끝. **비용 0.**
            `<|user|>`를 위치 0 밖에서 보게 하는 목적은 이것만으로 달성된다.

  followup  2턴째가 "그건", "거기서" 같은 지시어로 앞 턴을 가리킨다.
            앞 턴을 **읽어야** 답할 수 있다. LLM으로 생성해야 한다.
            (deepseek-v4-flash 실측: 50개당 약 $0.006)

switch만 있으면 "앞 턴은 무시하라"만 배운다. 진짜 후속 질문을 하려면 둘 다 필요하다.
"""
import argparse
import json
import os
import random


def load(path):
    return [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sft', default='data/sft/sft_pairs.jsonl')
    ap.add_argument('--followup', default=None,
                    help="LLM이 만든 후속 턴 jsonl. 'i'는 seeds에 대한 "
                         "**0-기반 전역 인덱스**여야 한다 (배치별 1~50이 아니라)")
    ap.add_argument('--seeds', default=None, help='followup의 1턴 원본 json')
    ap.add_argument('--switch', type=int, default=4000, help='무관한 2턴 대화 수')
    ap.add_argument('--max-turns', type=int, default=3)
    ap.add_argument('--out', default='data/sft/multiturn.jsonl')
    ap.add_argument('--seed', type=int, default=20260905)
    a = ap.parse_args()

    r = random.Random(a.seed)
    pairs = load(a.sft)
    print("단일 턴 원본 {:,}쌍".format(len(pairs)))

    out = []

    # ── switch: 무관한 쌍을 이어붙인다 (비용 0)
    for _ in range(a.switch):
        k = r.choice([2, 2, 2, 3][:max(2, a.max_turns) - 1 + 1])
        picks = r.sample(pairs, k)
        out.append({"kind": "switch",
                    "turns": [{"q": p['question'], "a": p['answer']} for p in picks]})

    # ── followup: LLM 생성물 (있으면)
    n_fu = 0
    if a.followup and a.seeds:
        seeds = json.load(open(a.seeds, encoding='utf-8'))
        for line in open(a.followup, encoding='utf-8'):
            line = line.strip()
            if not line.startswith('{'):
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue                      # LLM 출력은 깨진 줄이 섞일 수 있다
            i = d.get('i', 0)          # 0-기반 전역 인덱스 (배치별 1~50이 아님)
            if not (0 <= i < len(seeds)) or not d.get('q2') or not d.get('a2'):
                continue
            out.append({"kind": "followup",
                        "turns": [{"q": seeds[i]['question'], "a": seeds[i]['answer']},
                                  {"q": d['q2'], "a": d['a2']}]})
            n_fu += 1

    r.shuffle(out)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        for d in out:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    nt = sum(len(d['turns']) for d in out)
    print("-> {}".format(a.out))
    print("   switch {:,} · followup {:,} · 합계 {:,}대화 {:,}턴".format(
        a.switch, n_fu, len(out), nt))
    if not n_fu:
        print("\n   ⚠️ followup이 0개다. switch만으로는 '앞 턴 무시'만 배운다.")
        print("      지시어 참조를 배우려면 --followup/--seeds 를 줘야 한다.")


if __name__ == '__main__':
    main()
