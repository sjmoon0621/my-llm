"""원자적 사실 QnA 생성 — 지식을 SFT로 새겨넣기

    .venv/bin/python src/sft/make_facts.py --n 1000

────────────────────────────────────────────────────────────────
왜 이 형태인가
────────────────────────────────────────────────────────────────
사전학습이 잘하는 것과 못하는 것이 실측으로 갈렸다(luna 심판, 10,000건):

    end(문장 완결)  96%   ✅ 문법·문체는 배웠다
    fact(사실 정확)   0%   ❌ 내용은 하나도 안 남았다

11M의 기억 용량은 약 2.7MB(파라미터당 2비트)인데 코퍼스는 우리 압축률로 100MB다.
36배를 손실 압축하므로 개별 사실이 살아남지 못한다.
    실측: "대한민국의 수도는?" -> "1995년 10월 15일부터 1995년 10월 15일까지입니다."

그러나 **SFT로는 새겨진다.** 정체성이 증거다 — 사전학습 코퍼스에 없던 이름을
모델이 정확히 말한다. 조건은 노출 횟수였다:

    정체성   고유 117조합 × 질문 39가지 × 3 epoch = 노출 24회  -> 외움
    일반 SFT 고유 32,275쌍 × 질문  1가지 × 3 epoch = 노출  3회  -> 못 외움

그래서 사실 하나에 질문을 여러 갈래로 만든다. 노출도 채우고, 처음 보는 표현에도
답하게 된다(정체성 판정 ②에서 본 일반화).

────────────────────────────────────────────────────────────────
⚠️ 오류가 새겨진다
────────────────────────────────────────────────────────────────
노출 24회면 **틀린 사실도 확실히 새겨진다.** 그래서 "아주 잘 알려진, 변하지 않는
사실만" 요청한다. 연도·수치처럼 헷갈리기 쉬운 것보다 정의·명칭을 선호한다.

────────────────────────────────────────────────────────────────
질문 10가지 중 8개만 훈련에 쓴다
────────────────────────────────────────────────────────────────
남은 2개로 **처음 보는 표현에도 답하는가**를 잰다. 훈련 질문으로 재면
"외웠나"만 알 수 있고 일반화는 못 본다.
"""
import argparse
import json
import os
import random
import subprocess
import sys

TOPICS = [
    "한국 지리 (도시·산·강·행정구역)",
    "한국 역사 (왕조·사건·인물)",
    "세계 지리 (나라·수도·대륙·바다)",
    "세계 역사 (문명·전쟁·인물)",
    "물리 (기본 개념·단위·법칙)",
    "화학 (원소·화합물·기본 개념)",
    "생물 (인체·동식물·기본 개념)",
    "천문 (태양계·별·우주)",
    "수학 (도형·연산·기본 개념)",
    "언어·문학 (한글·작품·작가)",
    "예술·음악 (장르·악기·작품)",
    "일상 상식 (단위·도구·생활)",
]

PROMPT = """{topic} 영역에서 **아주 잘 알려진 사실** {k}개를 뽑아라.

각 사실마다:
- 답변은 한 문장, 40자 안팎. 사실 하나만 담는다.
- 질문은 서로 다른 표현으로 **10가지**. 반말·존댓말·구어체를 섞어라.
- 교과서에 실릴 만큼 확실한 것만. 연도나 수치가 헷갈리는 것은 피하고
  정의·명칭·관계처럼 변하지 않는 것을 골라라.

출력은 JSONL {k}줄만. 설명·코드블록 금지.
각 줄: {{"fact":"짧은 요약","answer":"답변 한 문장","questions":["질문1",...,"질문10"]}}

예:
{{"fact":"대한민국 수도=서울","answer":"대한민국의 수도는 서울입니다.","questions":["대한민국의 수도는 어디야?","한국 수도가 어디지?","우리나라 수도 알려줘","대한민국 수도는?","한국의 수도는 어디인가요?","서울이 어느 나라 수도야?","우리나라의 수도를 말해줘","한국 수도 뭐야?","대한민국의 행정 중심 도시는?","한국에서 수도 역할을 하는 도시는?"]}}"""


def call(prompt, model):
    r = subprocess.run(
        ['claude-ds', '--model', model, '--bare',
         '--system-prompt', '너는 한국어 데이터 생성기다. 요청된 형식으로만 출력한다.',
         '--output-format', 'json', '-p', prompt],
        capture_output=True, text=True, timeout=900)
    try:
        d = json.loads(r.stdout)
        return d.get('result', ''), d.get('usage', {})
    except (ValueError, KeyError):
        return '', {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=1000, help='목표 사실 수')
    ap.add_argument('--per-call', type=int, default=20)
    ap.add_argument('--model', default='deepseek-v4-flash')
    ap.add_argument('--out', default='data/sft/facts_raw.jsonl')
    ap.add_argument('--seed', type=int, default=20260908)
    a = ap.parse_args()

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    seen, kept, tok = set(), 0, 0
    r = random.Random(a.seed)
    fp = open(a.out, 'w', encoding='utf-8')      # 배치마다 저장 — 중간에 죽어도 남는다
    calls = -(-a.n // a.per_call)
    for i in range(calls):
        topic = TOPICS[i % len(TOPICS)]
        out, usage = call(PROMPT.format(topic=topic, k=a.per_call), a.model)
        tok += usage.get('input_tokens', 0) + usage.get('output_tokens', 0)
        n_new = 0
        for line in out.splitlines():
            line = line.strip()
            if not line.startswith('{'):
                continue
            try:
                d = json.loads(line)
            except ValueError:
                continue
            q = d.get('questions') or []
            if not d.get('answer') or len(q) < 6:
                continue
            key = d['answer'].strip()
            if key in seen:
                continue
            seen.add(key)
            d['topic'] = topic
            fp.write(json.dumps(d, ensure_ascii=False) + "\n")
            kept += 1
            n_new += 1
        fp.flush()
        print("  [{:>3}/{}] {:<28} +{:<3} 누적 {:,} · {:,}토큰".format(
            i + 1, calls, topic[:26], n_new, kept, tok), flush=True)
        if kept >= a.n:
            break
    fp.close()
    print("\n-> {}  ({:,}개 사실 · {:,}토큰)".format(a.out, kept, tok))


if __name__ == '__main__':
    main()
