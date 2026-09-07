"""심판 점수 → DPO 쌍 (chosen / rejected)

    .venv/bin/python src/sft/make_dpo_pairs.py \
        --answers data/sft/answers/15_260905_sft-multiturn-arith_11M.jsonl \
        --eval    data/sft/answers/15_eval.jsonl \
        --filter "rep <= 1" --tag rep

────────────────────────────────────────────────────────────────
왜 심판 점수가 필요한가
────────────────────────────────────────────────────────────────
규칙(make_dpo_onpolicy.py의 flaws)은 **기계적 결함만** 본다. 실측 결과
질문과 완전히 무관한 답변도 반복만 없으면 규칙을 통과했다(87%가 통과).

gpt-5.6-luna 심판 실측(10,000건, 20분, $0.23):
    topic  0점 56% · 1점 36% · 2점  8%     ← 제대로 답한 것이 8%
    fact   0점 64% · 1점 36% · 2점  0%     ← 사실이 맞는 답이 하나도 없다
    rep    0점 11% · 1점 13% · 2점 76%
    end    0점  3% · 1점  1% · 2점 96%

규칙 대 심판: 정밀도 100% · 재현율 46%. 규칙이 잡은 것은 다 맞았지만 절반을 놓쳤다.

────────────────────────────────────────────────────────────────
어떤 축을 목표로 할 것인가
────────────────────────────────────────────────────────────────
DPO는 **선호를 바꾸는 것**이지 능력을 만들지 않는다.

  rep    행동이다. "반복하는 경로 대신 안 하는 경로"를 고르게 할 수 있다  -> 가능
  topic  질문에 답하려면 그 내용을 알아야 한다. 능력 문제              -> 어렵다
  fact   2점이 0개다. 없는 것을 고를 수 없다                          -> 불가

11M 파라미터의 기억 용량은 약 2.7MB(파라미터당 2비트)인데 코퍼스는 우리 압축률로
100MB다. 36배를 손실 압축하므로 개별 사실은 살아남지 못한다.
실측: "대한민국의 수도는?" -> "1995년 10월 15일부터 1995년 10월 15일까지입니다."

────────────────────────────────────────────────────────────────
⚠️ 길이 편향
────────────────────────────────────────────────────────────────
반복하는 답변이 정답보다 길다(712자 vs 601자). DPO가 "짧은 쪽이 좋다"를 배우면
반복은 줄지만 **답변이 통째로 짧아지는** 방식으로 준다. 결함을 고친 게 아니라
회피한 것이다. 전후 비교에 길이를 반드시 함께 잰다.
"""
import argparse
import json
import os
import statistics as st

AXES = ('topic', 'fact', 'rep', 'end')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--answers', required=True, help='question/chosen/answer jsonl')
    ap.add_argument('--eval', required=True, help='심판 점수 jsonl (i + 네 축)')
    ap.add_argument('--filter', required=True,
                    help='파이썬 식. topic/fact/rep/end 를 쓸 수 있다. '
                         '예: "rep <= 1" · "topic == 0" · "topic==0 and fact==0"')
    ap.add_argument('--tag', required=True, help='출력 파일명에 붙일 이름')
    ap.add_argument('--out-dir', default='data/sft/dpo')
    a = ap.parse_args()

    ans = [json.loads(l) for l in open(a.answers, encoding='utf-8')]
    ev = {}
    for l in open(a.eval, encoding='utf-8'):
        l = l.strip()
        if l.startswith('{'):
            d = json.loads(l)
            ev[d['i']] = d

    code = compile(a.filter, '<filter>', 'eval')
    out, skipped = [], 0
    for i, d in enumerate(ans):
        s = ev.get(i)
        if s is None:
            skipped += 1
            continue
        if not eval(code, {'__builtins__': {}}, {k: s[k] for k in AXES}):
            continue
        if not d['answer'].strip() or d['answer'].strip() == d['chosen'].strip():
            continue                       # 빈 답이나 정답과 같은 것은 대비가 없다
        out.append({"model": d.get('model'), "question": d['question'],
                    "chosen": d['chosen'], "rejected": d['answer'],
                    "scores": {k: s[k] for k in AXES}})

    run = os.path.splitext(os.path.basename(a.answers))[0]
    path = os.path.join(a.out_dir, '{}_{}.jsonl'.format(run, a.tag))
    os.makedirs(a.out_dir, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for d in out:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print("-> {}  ({:,}쌍 / {:,}개 중, 평가 없음 {:,})".format(
        path, len(out), len(ans), skipped))
    if out:
        lc = st.mean(len(d['chosen']) for d in out)
        lr = st.mean(len(d['rejected']) for d in out)
        print("   길이  chosen {:.0f}자 · rejected {:.0f}자  ({:+.0f}%)".format(
            lc, lr, (lr / lc - 1) * 100))
        if lr > lc * 1.1:
            print("   ⚠️ rejected가 더 길다 — DPO가 '짧은 쪽'을 배울 수 있다. "
                  "전후로 길이를 재서 회피인지 확인할 것")
        for ax in AXES:
            m = st.mean(d['scores'][ax] for d in out)
            print("   {:<7}평균 {:.2f}".format(ax, m))


if __name__ == '__main__':
    main()
