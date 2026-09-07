"""사실 QnA를 훈련/평가로 나눈다

    .venv/bin/python src/sft/split_facts.py

질문 10가지 중 **8개는 훈련, 2개는 평가**로 남긴다.
훈련에 쓴 질문으로 평가하면 "외웠나"만 알 수 있고, 처음 보는 표현에도
답하는지(일반화)는 못 본다. 정체성 판정에서 ①(암기)과 ②(일반화)를
나눠 봤던 것과 같은 구조다.

노출 계산: 질문 8가지 × 3 epoch = **24회**.
정체성이 24회로 성공했고 일반 SFT는 3회로 실패했다.
"""
import argparse
import json
import os
import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--facts', default='data/sft/facts_raw.jsonl')
    ap.add_argument('--n-train-q', type=int, default=8)
    ap.add_argument('--train-out', default='data/sft/facts_train.jsonl')
    ap.add_argument('--eval-out', default='data/sft/facts_eval.jsonl')
    ap.add_argument('--seed', type=int, default=20260908)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.facts, encoding='utf-8')]
    r = random.Random(a.seed)
    tr, ev = [], []
    for fid, d in enumerate(rows):
        qs = list(dict.fromkeys(d['questions']))       # 중복 질문 제거
        r.shuffle(qs)
        for q in qs[:a.n_train_q]:
            tr.append({"source": "fact", "fact_id": fid,
                       "question": q, "answer": d['answer']})
        for q in qs[a.n_train_q:]:
            ev.append({"fact_id": fid, "topic": d['topic'],
                       "question": q, "answer": d['answer']})

    for path, rec in ((a.train_out, tr), (a.eval_out, ev)):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            for x in rec:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")

    print("사실 {:,}개".format(len(rows)))
    print("  훈련 {:,}쌍  -> {}".format(len(tr), a.train_out))
    print("  평가 {:,}쌍  -> {}  (훈련에 안 쓴 표현)".format(len(ev), a.eval_out))
    print("  노출: 질문 {}가지 × 3 epoch = {}회 (정체성이 24회로 성공)".format(
        a.n_train_q, a.n_train_q * 3))


if __name__ == '__main__':
    main()
