"""기존 SFT 데이터 전수검사 (Gemini 판정만, 11-10) — 정상/비정상만 기록, 고치거나 빼는 건 나중에 한꺼번에

    .venv/bin/python -u src/sft/audit_old_sft.py            # 끊기면 같은 명령으로 이어감

출력: data/sft/audit/<파일>.ok.jsonl · <파일>.flagged.jsonl  — {"key","line"}만 (원본을 복사하지 않는다)
대상: sft_pairs → multiturn → multiturn_followup → rag_sft → tool_sft → facts_train
제외: arith_sft(계산기로 코드 검사), identity_pairs(11월 새로 만듦)

글자 수 기준으로 묶는다(호출당 약 2만 자) — agy 고정 입력 ~9천 토큰의 건당 몫을 줄이려고.
빈 응답이 3묶음 연속이면 사용 한도로 보고 30분 쉰다 (QUOTA_WAIT).
"""
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import re  # noqa: E402
from make_read_sft import ROOT  # noqa: E402
from verify_read_sft import call  # noqa: E402

FILES = ['sft_pairs', 'multiturn', 'multiturn_followup', 'rag_sft', 'tool_sft', 'facts_train']
META = {'source', 'kind', 'tool', 'fact_id', 'topic', 'title', 'data_id', 'model', 'style', 'domain', 'passage', 'i'}
# 'i'를 빼는 이유: Gemini가 묶음 안 번호 대신 이 값을 id로 돌려줘 판정이 엉뚱한 건에 붙는다 (11-11 followup)
OUT = os.path.join(ROOT, 'data/sft/audit')
CHARS = 20000
MAX_ITEMS = 40                                  # 짧은 건은 2만 자에 100건 넘게 들어가 답이 통째로 비는다 (followup 11-11)
OBJ = re.compile(r'\{[^{}]*\}')
MODEL, EFFORT = 'gemini-3.8-flash-medium', 'medium'

PROMPT = """아래는 한국어 챗봇 학습 데이터 {k}건이다(JSON). 건마다 정상인지 비정상인지만 판정하라.

비정상:
- 답에 사실 오류가 있음 · 질문과 답이 맞지 않음 · 답이 중간에 잘림 · 문장이 깨지거나 뜻이 안 통함
- 한국어가 아닌 답, 심한 번역투 · 정체성 충돌("저는 OpenAI/구글이 만든…") · 해로운 내용
도구 호출(call/result) 형식은 판단하지 말고 질문과 답의 내용만 본다.

출력은 JSONL {k}줄만. 설명·코드블록 금지. 각 줄: {{"id": 번호, "ok": true 또는 false}}

{items}"""


def render(d):
    body = {k: v for k, v in d.items() if k not in META}
    return json.dumps(body, ensure_ascii=False)[:2500]


def main():
    files = sys.argv[1:] or FILES                   # 예: audit_old_sft.py sft_pairs  (주간 한도 맞춰 파일 단위로 끊기)
    os.makedirs(OUT, exist_ok=True)
    jobs = []
    for name in files:
        ok_p, fl_p = os.path.join(OUT, name + '.ok.jsonl'), os.path.join(OUT, name + '.flagged.jsonl')
        seen = set()
        for p in (ok_p, fl_p):
            if os.path.exists(p):
                seen |= {json.loads(l)['key'] for l in open(p, encoding='utf-8') if l.strip()}
        lines = open(os.path.join(ROOT, 'data/sft', name + '.jsonl'), encoding='utf-8').read().splitlines()
        todo = []
        for i, l in enumerate(lines):
            if not l.strip():
                continue
            key = hashlib.sha1(l.encode('utf-8')).hexdigest()[:16]
            if key not in seen:
                todo.append((key, i, render(json.loads(l))))
        batch, size = [], 0
        for t in todo:
            if batch and (size + len(t[2]) > CHARS or len(batch) >= MAX_ITEMS):
                jobs.append((name, batch)); batch, size = [], 0
            batch.append(t); size += len(t[2])
        if batch:
            jobs.append((name, batch))
        print('{} : 전체 {:,} · 남음 {:,}'.format(name, len(lines), len(todo)), flush=True)
    print('묶음 {:,}개'.format(len(jobs)), flush=True)

    st = {'ok': 0, 'flag': 0, 'noreply': 0, 'empty_streak': 0, 'done': 0}
    t0 = time.time()

    def work(job):
        name, batch = job
        if st['empty_streak'] >= 3:
            print('QUOTA_WAIT 30분 {}'.format(time.strftime('%H:%M')), flush=True)
            time.sleep(1800); st['empty_streak'] = 0
        items = '\n'.join('[{}] {}'.format(i + 1, t[2]) for i, t in enumerate(batch))
        out, usage = call(PROMPT.format(k=len(batch), items=items), MODEL, EFFORT)
        with open('/tmp/read_verify_usage.jsonl', 'a') as fu:
            fu.write(json.dumps({'n': len(batch), 'tag': 'audit', 'model': MODEL, **usage}) + '\n')
        got = {}
        for m in OBJ.finditer(out or ''):                  # 한 줄 배열·코드블록·줄바꿈 없는 출력도 읽는다
            try:
                g = json.loads(m.group(0))
                got[int(g.get('id'))] = g
            except (ValueError, TypeError):
                pass
        if not got and out:
            with open('/tmp/audit_unparsed.txt', 'a', encoding='utf-8') as fr:
                fr.write('=== {} {}\n{}\n'.format(name, time.strftime('%H:%M'), out[:2000]))
        st['empty_streak'] = st['empty_streak'] + 1 if not out else 0
        with open(os.path.join(OUT, name + '.ok.jsonl'), 'a', encoding='utf-8') as fo, \
                open(os.path.join(OUT, name + '.flagged.jsonl'), 'a', encoding='utf-8') as ff:
            for i, (key, line, _) in enumerate(batch):
                g = got.get(i + 1)
                if g is None or not isinstance(g.get('ok'), bool):
                    st['noreply'] += 1            # 기록하지 않는다 → 다음 실행에서 다시 보낸다
                    continue
                (fo if g['ok'] else ff).write(json.dumps({'key': key, 'line': line}) + '\n')
                st['ok' if g['ok'] else 'flag'] += 1
        st['done'] += 1
        print('AUDIT {}/{} {} · 정상 {} · 비정상 {} · 응답 없음 {} · {:.0f}분'.format(
            st['done'], len(jobs), name, st['ok'], st['flag'], st['noreply'], (time.time() - t0) / 60), flush=True)

    with ThreadPoolExecutor(2) as ex:
        list(ex.map(work, jobs))
    print('AUDIT_DONE 정상 {} · 비정상 {} · 응답 없음 {}'.format(st['ok'], st['flag'], st['noreply']), flush=True)


if __name__ == '__main__':
    main()
