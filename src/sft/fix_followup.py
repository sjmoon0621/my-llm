"""multiturn followup 고치기 (11-14, luna) — 비정상 판정 224 + 1턴 답이 새로 쓰인 65

    .venv/bin/python -u src/sft/fix_followup.py           # 끊기면 같은 명령으로 이어감

입력: data/sft/multiturn_followup_full.jsonl (1턴 포함 908 대화), audit/multiturn_followup_full.ok.jsonl,
      clean_v1/sft_pairs.jsonl (1턴 답의 정제본)
출력: data/sft/audit/followup_fixed.jsonl — {line, verdict, turns}
      verdict keep(2턴 그대로) · rewrite(2턴 답 새로) · drop(1턴이 버려졌거나 2턴 질문이 새 1턴 답과 안 맞음)

1턴은 정제된 sft_pairs의 답으로 바꿔 끼운다. 2턴 질문이 "방금 말한 ~"처럼 1턴 답을 가리키므로,
새 1턴 답에 그 내용이 없으면 2턴을 살릴 수 없다 → drop.
"""
import json
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, 'data/sft')
OUT = os.path.join(D, 'audit/followup_fixed.jsonl')
MODEL = 'chatgpt-subscription/gpt-6-luna'
SYSTEM = '너는 한국어 학습 데이터 편집자다. 도구를 쓰지 않고, 요청한 JSONL만 출력한다. 출처·링크는 쓰지 않는다.'
OBJ = re.compile(r'\{[^{}]*\}')

PROMPT = """아래는 2턴짜리 한국어 대화 학습 데이터 {k}건이다. 2턴 질문은 1턴 답을 가리키는 후속 질문이다.
1턴은 이미 고쳐졌다. 건마다 2턴만 판정하라.

- keep: 원래 2턴 답이 새 1턴 답과 맞고, 사실이 정확하며, 문장이 자연스럽다.
- rewrite: 2턴 질문은 새 1턴 답으로도 성립하는데 2턴 답에 문제가 있다 → 2턴 답을 2~4문장으로 새로 쓴다.
  새 1턴 답과 어긋나지 않게, 확실한 사실만. 질문의 말투에 맞춘다. 출처·링크 금지.
- drop: 2턴 질문이 가리키는 내용(숫자·이름·주장)이 새 1턴 답에 없어서 대화가 성립하지 않는다.

출력은 JSONL {k}줄만. 설명·코드블록 금지.
각 줄: {{"id": 번호, "verdict": "keep|rewrite|drop", "answer": "rewrite일 때만 새 2턴 답, 아니면 빈 문자열"}}

{items}"""


def call(prompt):
    try:
        r = subprocess.run(['omo', '-p', '--model', MODEL, '--no-tools', '--no-extensions', '--system-prompt', SYSTEM, prompt],
                           capture_output=True, text=True, timeout=900, cwd='/tmp/agy_empty', stdin=subprocess.DEVNULL)
        return r.stdout
    except subprocess.TimeoutExpired:
        return ''


def main():
    os.makedirs('/tmp/agy_empty', exist_ok=True)
    conv = [json.loads(l) for l in open(os.path.join(D, 'multiturn_followup_full.jsonl'), encoding='utf-8')]
    ok = {json.loads(l)['line'] for l in open(os.path.join(D, 'audit/multiturn_followup_full.ok.jsonl'))}
    clean = {}
    for l in open(os.path.join(D, 'clean_v1/sft_pairs.jsonl'), encoding='utf-8'):
        d = json.loads(l)
        clean[d['question'].strip()] = d
    done = {json.loads(l)['line'] for l in open(OUT, encoding='utf-8')} if os.path.exists(OUT) else set()
    fo = open(OUT, 'a', encoding='utf-8')
    todo, st = [], {'keep': 0, 'rewrite': 0, 'drop': 0, 'noreply': 0, 'done': 0}
    for i, c in enumerate(conv):
        q1 = c['turns'][0]['q'].strip()
        new1 = clean.get(q1)
        changed = new1 is None or 'answer0' in new1
        if i in done or (i in ok and not changed):
            continue
        if new1 is None:                                  # 1턴이 정제에서 빠졌다 → 대화도 뺀다
            fo.write(json.dumps({'line': i, 'verdict': 'drop', 'why': '1턴 제외됨', 'turns': c['turns']}, ensure_ascii=False) + '\n')
            st['drop'] += 1
            continue
        todo.append((i, [{'q': q1, 'a': new1['answer']}, c['turns'][1]]))
    fo.flush()
    batches = [todo[j:j + 8] for j in range(0, len(todo), 8)]
    print('대상 {:,} (1턴 제외로 바로 뺀 것 {}) · 묶음 {:,}'.format(len(todo), st['drop'], len(batches)), flush=True)
    t0 = time.time()

    def work(batch):
        items = '\n\n'.join('[{}]\n1턴 질문: {}\n1턴 답(새로 고침): {}\n2턴 질문: {}\n원래 2턴 답: {}'.format(
            j + 1, t[0]['q'], t[0]['a'], t[1]['q'], t[1]['a']) for j, (_, t) in enumerate(batch))
        out = call(PROMPT.format(k=len(batch), items=items))
        got = {}
        for cand in [l.strip() for l in out.splitlines() if l.strip().startswith('{')] + [m.group(0) for m in OBJ.finditer(out)]:
            try:
                g = json.loads(cand)
                got.setdefault(int(g['id']), g)
            except (ValueError, KeyError, TypeError):
                pass
        for j, (i, t) in enumerate(batch):
            g = got.get(j + 1)
            v = g and g.get('verdict')
            new = (g or {}).get('answer', '').strip()
            if v not in ('keep', 'rewrite', 'drop') or (v == 'rewrite' and len(new) < 10):
                st['noreply'] += 1                        # 기록하지 않는다 → 다음 실행에서 다시 보낸다
                continue
            turns = [t[0], {'q': t[1]['q'], 'a': new if v == 'rewrite' else t[1]['a']}]
            fo.write(json.dumps({'line': i, 'verdict': v, 'turns': turns, 'a2_0': t[1]['a']}, ensure_ascii=False) + '\n')
            st[v] += 1
        fo.flush()
        st['done'] += 1
        print('FU {}/{} · 유지 {} · 다시 씀 {} · 버림 {} · 응답 없음 {} · {:.0f}분'.format(
            st['done'], len(batches), st['keep'], st['rewrite'], st['drop'], st['noreply'], (time.time() - t0) / 60), flush=True)

    with ThreadPoolExecutor(3) as ex:
        list(ex.map(work, batches))
    print('FU_DONE 유지 {} · 다시 씀 {} · 버림 {} · 응답 없음 {}'.format(st['keep'], st['rewrite'], st['drop'], st['noreply']), flush=True)


if __name__ == '__main__':
    main()
