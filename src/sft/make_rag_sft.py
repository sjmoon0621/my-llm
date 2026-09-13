"""RAG-SFT 데이터 — 위키 문단을 읽고 그 안에서 답을 찾는 훈련 쌍  (run24~)

    .venv/bin/python -u src/sft/make_rag_sft.py --n 5000

출력: data/sft/rag_sft.jsonl   (train_sft.py가 그대로 읽는 question/answer 형식)

────────────────────────────────────────────────────────────────
왜 필요한가 (src/test_rag_oracle.py 실측, run23)
────────────────────────────────────────────────────────────────
  지문이 사실 한 문장일 때        10/20 맞힘   ← 읽는다
  같은 사실을 위키 400토큰에 묻으면  1/20 맞힘   ← 못 찾는다

run22 복사 테스트는 거리 512까지 통째로 베끼기가 됐지만, RAG는 **질문에
맞는 한 문장을 긴 지문에서 골라내는** 일이다. SFT 47,319쌍에 그 형식이
한 건도 없다. 용량이 아니라 데이터 문제.

────────────────────────────────────────────────────────────────
형식
────────────────────────────────────────────────────────────────
  question = "<위키 문단 600~1000자>\\n\\n질문: <질문>"
  answer   = "<문단에서 뽑은 한 문장>"

지문을 question 자리에 넣는다. train_sft.py는 question에 loss를 안 걸고
answer만 학습하므로, 모델은 "지문+질문을 보고 답을 쓰는 법"을 배운다.
`passage`·`q`·`a`를 따로도 저장한다 — 나중에 방해 문단을 섞은 변형(③)을
같은 재료로 만들기 위해서다.

────────────────────────────────────────────────────────────────
근거 검증
────────────────────────────────────────────────────────────────
deepseek이 문단에 없는 내용을 답으로 쓰면 "지문에서 찾는 법"이 아니라
"지어내는 법"을 가르치게 된다. 답의 핵심어(2글자+ 어절)가 **절반 이상
문단에 있어야** 통과시킨다.
"""
import argparse
import json
import os
import random
import re
import subprocess
import sys
import time

SRC = "data/cleaned/wiki_v2/wiki.jsonl"
DST = "data/sft/rag_sft.jsonl"

PROMPT = """아래 한국어 문단 {k}개를 읽고, 문단마다 **그 문단을 읽어야만 답할 수 있는** 질문 하나와 답 하나를 만들어라.

규칙:
- 질문은 문단에 나오는 구체적 사실(이름·숫자·연도·장소·이유)을 묻는다. 반말·존댓말·구어체를 섞어라.
- 답은 한 문장, 문단의 표현을 살려서 쓴다. **문단에 없는 내용은 절대 넣지 않는다.**
- 문단 제목이나 주제어를 질문에 명시해서, 문단 없이는 무엇을 묻는지도 알 수 없게 하지 마라.

출력은 JSONL {k}줄만. 설명·코드블록 금지.
각 줄: {{"id": 문단번호, "question": "...", "answer": "..."}}

{passages}"""


def call(prompt, model):
    r = subprocess.run(
        ['claude-ds', '--model', model, '--bare',
         '--system-prompt', '너는 한국어 데이터 생성기다. 요청된 형식으로만 출력한다.',
         '--output-format', 'json', '-p', prompt],
        capture_output=True, text=True, timeout=900)
    try:
        d = json.loads(r.stdout)
        return d.get('result', ''), d.get('usage', {})
    except ValueError:
        return '', {}


def paragraphs(lo, hi, seed):
    """한국어 위키 문서를 문단으로 잘라 길이 조건에 맞는 것만 (셔플)."""
    out = []
    for l in open(SRC, encoding='utf-8'):
        d = json.loads(l)
        if d.get('lang') != 'ko':
            continue
        for p in d['text'].split('\n\n'):
            p = p.strip()
            if lo <= len(p) <= hi and p.count('\n') <= 6:
                out.append((d['title'], p))
    random.Random(seed).shuffle(out)
    return out


def grounded(answer, passage):
    keys = re.findall(r'[가-힣A-Za-z0-9]{2,}', answer)
    if not keys:
        return False
    return sum(k in passage for k in keys) / len(keys) >= 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=5000)
    ap.add_argument('--per-call', type=int, default=8)
    ap.add_argument('--min-chars', type=int, default=600)
    ap.add_argument('--max-chars', type=int, default=1000)
    ap.add_argument('--model', default='deepseek-v4-flash')
    ap.add_argument('--out', default=DST)
    ap.add_argument('--seed', type=int, default=1337)
    a = ap.parse_args()

    print("문단 수집...", flush=True)
    pool = paragraphs(a.min_chars, a.max_chars, a.seed)
    print("  {:,}자~{:,}자 문단 {:,}개".format(a.min_chars, a.max_chars, len(pool)), flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    done = 0
    if os.path.exists(a.out):                     # 이어서 — 중간에 죽어도 재개
        done = sum(1 for _ in open(a.out, encoding='utf-8'))
        print("  기존 {:,}개 있음 → 이어서".format(done))
    fp = open(a.out, 'a', encoding='utf-8')

    kept, rejected, tok, t0 = done, 0, 0, time.time()
    cursor = done * 2                              # 대략 절반이 통과한다고 보고 앞으로 건너뜀
    calls = 0
    while kept < a.n and cursor + a.per_call <= len(pool):
        batch = pool[cursor:cursor + a.per_call]
        cursor += a.per_call
        ptxt = "\n\n".join("[{}] {}".format(i + 1, p) for i, (_, p) in enumerate(batch))
        out, usage = call(PROMPT.format(k=len(batch), passages=ptxt), a.model)
        calls += 1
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
            i = d.get('id')
            q, ans = (d.get('question') or '').strip(), (d.get('answer') or '').strip()
            if not (isinstance(i, int) and 1 <= i <= len(batch) and q and ans):
                continue
            title, passage = batch[i - 1]
            if not grounded(ans, passage):
                rejected += 1
                continue
            fp.write(json.dumps({
                "source": "rag", "title": title, "passage": passage, "q": q, "a": ans,
                "question": "{}\n\n질문: {}".format(passage, q),
                "answer": ans,
            }, ensure_ascii=False) + "\n")
            kept += 1; n_new += 1
        fp.flush()
        el = time.time() - t0
        print("  [{:>4}] +{:<2} 누적 {:,} · 탈락 {:,} · {:,}토큰 · {:.1f}분 · 남은 예상 {:.0f}분".format(
            calls, n_new, kept, rejected, tok, el / 60,
            (a.n - kept) / max(1, kept - done) * el / 60), flush=True)
    fp.close()
    print("\n완료 · {:,}개 · 근거 미달 탈락 {:,} · {:,}토큰 · {:.1f}분".format(
        kept, rejected, tok, (time.time() - t0) / 60))
    print("-> {}".format(a.out))


if __name__ == '__main__':
    main()
