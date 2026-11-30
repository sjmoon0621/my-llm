"""sft_pairs 비정상 판정분 손보기 (11-11, luna) — 유지 / 다시 씀 / 버림

    .venv/bin/python -u src/sft/fix_flagged_sft.py --n 100       # 무작위 시범
    .venv/bin/python -u src/sft/fix_flagged_sft.py               # 전부 (끊기면 같은 명령으로 이어감)

입력: data/sft/audit/sft_pairs.flagged.jsonl (Gemini가 비정상으로 본 줄 번호) + data/sft/sft_pairs.jsonl
출력: data/sft/audit/sft_pairs_fixed.jsonl — {line, verdict, question, answer, answer0}
      verdict keep(오판, 원답 그대로) · rewrite(답을 처음부터 새로) · drop(질문부터 깨짐)

원답을 "고치게" 하지 않고 질문만 보고 새로 쓰게 한다 — 원답의 지어낸 내용이 남지 않도록.
없는 것을 전제한 질문("페르마 반도")은 전제를 바로잡는 답으로 다시 쓴다 — 지어내지 않는 법을 가르치는 데이터.
답은 3~6문장으로 짧게: 긴 나열형 답에 지어낸 내용이 숨는다.
교사: omo -p --model chatgpt-subscription/gpt-6-luna (ChatGPT 구독, 도구 끔). --no-session 금지:
  tokentracker는 ~/.omo/agent/sessions/**/*.jsonl을 읽어 사용량을 센다 (11-11 시범 100건은 안 잡혔다). 재검증은 하지 않는다(주인님 결정).
"""
import argparse
import glob
import json
import os
import random
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, 'data/sft/sft_pairs.jsonl')
FLAG = os.path.join(ROOT, 'data/sft/audit/sft_pairs.flagged.jsonl')
OUT = os.path.join(ROOT, 'data/sft/audit/sft_pairs_fixed.jsonl')
MODEL = 'chatgpt-subscription/gpt-6-luna'
CWD = '/tmp/agy_empty'
OBJ = re.compile(r'\{[^{}]*\}')

SYSTEM = '너는 한국어 학습 데이터 편집자다. 도구를 쓰지 않고, 요청한 JSONL만 출력한다.'

PROMPT = """아래는 한국어 챗봇 학습용 질문-답 {k}건이다. 다른 검사기가 "문제 있음"으로 표시했지만 오판도 섞여 있다.
건마다 하나를 고르라.

- keep: 원래 답이 사실상 정확하고 질문에 맞으며 문장도 자연스럽다 (오판).
- rewrite: 질문은 쓸 만한데 답에 사실 오류·지어낸 내용·어색한 문장·잘림·질문과 안 맞는 부분이 있다.
  → 원래 답을 고치지 말고 질문만 보고 **처음부터 새로** 쓴다.
  → 질문이 없는 것(가짜 지명·약 이름 등)이나 틀린 사실을 전제하면, 전제가 틀렸다고 바로잡는 답을 쓴다.
- drop: 질문 자체가 뜻이 안 통하거나, 개인정보 자리표시(<NAME> 등)에 기대거나, 답할 가치가 없다.

새 답 규칙: 질문의 말투(반말/존댓말)에 맞춘 한국어, {length}, 확실히 아는 사실만. 불확실하면 단정하지 말고 그렇다고 말한다.
"AI 언어 모델로서" 같은 자기소개는 넣지 않는다. 목록이 꼭 필요하면 짧게.

출력은 JSONL {k}줄만. 설명·코드블록 금지.
각 줄: {{"id": 번호, "verdict": "keep|rewrite|drop", "answer": "rewrite일 때만 새 답, 아니면 빈 문자열"}}

{items}"""


TOOL_PROMPT = """아래는 도구를 쓰는 한국어 챗봇 학습 데이터 {k}건이다. 모델은 도구 결과(검색 문단·계산·시각)를 읽고 답한다.
다른 검사기가 "문제 있음"으로 표시했지만 오판도 섞여 있다. 건마다 하나를 고르라.

- keep: 원래 답이 도구 결과에 맞게 질문에 정확히 답했고, 문장도 자연스러운 한국어다 (오판).
  결과 문장을 그대로 옮긴 답이라도 번역투·어색한 문장·묻지 않은 내용이 섞였거나, 질문에 바로 답하지 않으면 rewrite.
- rewrite: 답을 새로 쓴다. **도구 결과에 있는 내용만** 쓴다.
  → 결과에 답이 있으면 그걸로 1~3문장.
  → 결과에 답이 없으면 "검색 결과에는 그 내용이 없다"는 취지로 짧게 (아는 지식으로 채우지 않는다).
- drop: 질문이 앞 맥락 없이는 뜻이 안 통한다("그가", "이 사람" 등) · 질문 자체가 깨졌다.

새 답은 질문의 말투(반말/존댓말)에 맞춘다. 도구 호출 형식은 바꾸지 않는다.

출력은 JSONL {k}줄만. 설명·코드블록 금지.
각 줄: {{"id": 번호, "verdict": "keep|rewrite|drop", "answer": "rewrite일 때만 새 답, 아니면 빈 문자열"}}

{items}"""


def call(prompt):
    try:
        r = subprocess.run(['omo', '-p', '--model', MODEL, '--no-tools', '--system-prompt', SYSTEM, prompt],   # 세션 기록을 남겨야 tokentracker가 사용량을 셈다
                           capture_output=True, text=True, timeout=900, cwd=CWD, stdin=subprocess.DEVNULL)
        return r.stdout
    except subprocess.TimeoutExpired:
        return ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=0, help='0이면 전부, 아니면 무작위 n건(시범)')
    ap.add_argument('--batch', type=int, default=12)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--limit', type=int, default=0, help='이번 실행에서 처리할 최대 건수 (사용량 재기용)')
    ap.add_argument('--name', default='sft_pairs', help='data/sft/<name>.jsonl (facts_train은 짧은 답 규칙)')
    ap.add_argument('--reverse', action='store_true', help='뒤에서부터 처리 — 앞에서부터 도는 실행과 겹치지 않게 하나 더 띄울 때')
    a = ap.parse_args()
    os.makedirs(CWD, exist_ok=True)
    src = SRC.replace('sft_pairs', a.name)
    local = os.path.join(ROOT, 'data/local_src/sft', a.name + '.jsonl')   # 맥 사본 우선 — T9를 뽑아도 돌게 (11-12)
    if os.path.exists(local):
        src = local
    out = OUT.replace('sft_pairs', a.name)
    length = ('1~2문장, 질문이 묻는 것(이름·예/아니오·숫자)을 첫 문장에 바로'   # 사실 문답은 짧게
              if a.name == 'facts_train' else '3~6문장')

    lines = open(src, encoding='utf-8').read().splitlines()
    flagged = sorted(json.loads(l)['line'] for l in open(FLAG.replace('sft_pairs', a.name)) if l.strip())
    if a.n:
        flagged = sorted(random.Random(20261111).sample(flagged, a.n))
    out_path = out.replace('.jsonl', '.rev.jsonl') if a.reverse else out   # 두 실행이 한 파일에 동시에 쓰지 않게
    done = set()
    for p in glob.glob(out.replace('.jsonl', '*.jsonl')):
        done |= {json.loads(l)['line'] for l in open(p, encoding='utf-8') if l.strip()}
    todo = [i for i in flagged if i not in done]
    if a.reverse:
        todo = todo[::-1]
    if a.limit:
        todo = todo[:a.limit]
    print('대상 {:,} · 이미 처리 {:,} · {}'.format(len(todo), len(done), MODEL), flush=True)
    batches = [todo[i:i + a.batch] for i in range(0, len(todo), a.batch)]
    st = {'keep': 0, 'rewrite': 0, 'drop': 0, 'noreply': 0, 'done': 0}
    t0 = time.time()
    fo = open(out_path, 'a', encoding='utf-8')

    def qa(r):                                    # tool_sft는 q·a, 나머지는 question·answer
        return r.get('question', r.get('q', '')), r.get('answer', r.get('a', ''))

    def work(batch):
        rows = [json.loads(lines[i]) for i in batch]
        if a.name == 'tool_sft':
            items = '\n\n'.join('[{}]\n질문: {}\n도구: {}\n도구 결과: {}\n원래 답: {}'.format(
                j + 1, qa(r)[0], r.get('call', '(없음)'), r.get('result', '(없음)'), qa(r)[1]) for j, r in enumerate(rows))
            prompt = TOOL_PROMPT.format(k=len(batch), items=items)
        else:
            items = '\n\n'.join('[{}]\n질문: {}\n원래 답: {}'.format(j + 1, *qa(r)) for j, r in enumerate(rows))
            prompt = PROMPT.format(k=len(batch), items=items, length=length)
        got = {}
        out = call(prompt)
        # 줄 단위로 먼저 읽는다 — 수식 답에 중괄호({})가 들면 OBJ 정규식이 못 잡는다 (11-12 수학·역학 19건)
        cands = [l.strip() for l in out.splitlines() if l.strip().startswith('{')] + [m.group(0) for m in OBJ.finditer(out)]
        for c in cands:
            try:
                g = json.loads(c)
                got.setdefault(int(g['id']), g)
            except (ValueError, KeyError, TypeError):
                pass
        for j, (ln, r) in enumerate(zip(batch, rows)):
            g = got.get(j + 1)
            v = g and g.get('verdict')
            new = (g or {}).get('answer', '').strip() if v == 'rewrite' else ''
            if v not in ('keep', 'rewrite', 'drop') or (v == 'rewrite' and len(new) < 10):
                st['noreply'] += 1            # 기록하지 않는다 → 다음 실행에서 다시 보낸다
                continue
            q0, a0 = qa(r)
            fo.write(json.dumps({'line': ln, 'verdict': v, 'question': q0,
                                 'answer': new if v == 'rewrite' else a0,
                                 'answer0': a0, 'fixer': MODEL}, ensure_ascii=False) + '\n')
            st[v] += 1
        fo.flush()
        st['done'] += 1
        print('FIX {}/{} · 유지 {} · 다시 씀 {} · 버림 {} · 응답 없음 {} · {:.0f}분'.format(
            st['done'], len(batches), st['keep'], st['rewrite'], st['drop'], st['noreply'], (time.time() - t0) / 60),
            flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, batches))
    print('FIX_DONE 유지 {} · 다시 씀 {} · 버림 {} · 응답 없음 {}'.format(
        st['keep'], st['rewrite'], st['drop'], st['noreply']), flush=True)


if __name__ == '__main__':
    sys.exit(main())
