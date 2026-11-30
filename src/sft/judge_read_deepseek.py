"""지문 읽기 SFT 검사 — DeepSeek(omo 경유) 판정 (11-14 주인님: Gemini 대신, 꼼꼼하게)

    .venv/bin/python -u src/sft/judge_read_deepseek.py              # 끊기면 같은 명령으로 이어감

입력: data/sft/read_sft_v6.jsonl + read_sft_v6_redo.jsonl (통과분 19,816)
출력: data/sft/read_sft_v6.ds_judged.jsonl — {key, src, ok, why, evidence}
      판정만 기록한다. 데이터를 고치거나 빼는 건 나중에 한꺼번에.

"effort를 올린다": 이 API는 reasoning_effort·thinking 옵션을 받지 않는다(11-14 실측, 응답 같음).
그래서 프롬프트로 일을 늘린다 —
  ① 묶음을 작게(10건) ② 건마다 판정 전에 근거 문장을 지문에서 **그대로 인용**하게 한다
  ③ 종류 N은 "지문 어디에도 답이 없다"를 확인한 뒤 판정하게 한다.
코드 검사: ok=true인데 종류 A의 evidence가 지문에 글자 그대로 없으면 ok=false로 바꾼다(근거 인용 실패).
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_read_sft import ROOT, call_omo  # noqa: E402

D = os.path.join(ROOT, 'data/sft')
SRCS = ['read_sft_v6.jsonl', 'read_sft_v6_redo.jsonl']
OUT = os.path.join(D, 'read_sft_v6.ds_judged.jsonl')
MODEL = 'hms/deepseek-v4.1-flash-free'

PROMPT = """아래는 한국어 지문 읽기 학습 데이터 {k}건이다. 건마다 아래 순서대로 꼼꼼히 검사하라.

1. 질문이 지문만 보고 답할 수 있게 뜻이 분명한가.
2. 종류 A: 답을 뒷받침하는 문장을 지문에서 **글자 그대로** 찾아 evidence에 옮긴다(80자 이하).
   그다음 답이 그 문장과 사실·숫자·이름까지 정확히 맞는지, 질문에 바로 답하는지, 지문에 없는 말을 덧붙이지 않았는지 본다.
3. 종류 N: 지문 전체를 다시 읽고 질문의 답이 정말 어디에도 없는지 확인한다. 있으면 그 문장을 evidence에 옮기고 ok=false.
4. 질문·답 문장이 자연스러운 한국어인지 본다(번역투·깨진 문장·맞춤법 큰 오류는 false).

하나라도 어긋나면 ok=false, why에 짧은 이유(20자 이하). 맞으면 why는 빈 문자열.
출력은 JSONL {k}줄만. 설명·코드블록 금지.
각 줄: {{"id": 번호, "evidence": "...", "ok": true 또는 false, "why": "..."}}

{items}"""


def load():
    rows = []
    for f in SRCS:
        for l in open(os.path.join(D, f), encoding='utf-8'):
            if l.strip():
                r = json.loads(l)
                r['_src'] = f
                rows.append(r)
    uniq = {}
    for r in rows:
        uniq.setdefault(r['key'], r)
    return list(uniq.values())


def parse(out):
    got = {}
    for line in (out or '').replace('```json', '').replace('```', '').splitlines():
        line = line.strip()
        if line.startswith('{'):
            try:
                g = json.loads(line)
                got[int(g['id'])] = g
            except (ValueError, KeyError, TypeError):
                pass
    return got


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    rows = load()
    done = set()
    if os.path.exists(OUT):
        done = {json.loads(l)['key'] for l in open(OUT, encoding='utf-8') if l.strip()}
    todo = [r for r in rows if r['key'] not in done]
    batches = [todo[i:i + 10] for i in range(0, len(todo), 10)]
    print('대상 {:,} · 이미 판정 {:,} · 묶음 {:,}'.format(len(todo), len(done), len(batches)), flush=True)
    fo = open(OUT, 'a', encoding='utf-8')
    st = {'ok': 0, 'bad': 0, 'noreply': 0, 'cite': 0, 'done': 0}
    t0 = time.time()

    def work(batch):
        items = '\n\n'.join('[{} · 종류 {}]\n지문: {}\n질문: {}\n답: {}'.format(i + 1, r['kind'], r['passage'], r['q'], r['a'])
                            for i, r in enumerate(batch))
        got = {}
        for _ in range(2):
            out, err = call_omo(PROMPT.format(k=len(batch), items=items), MODEL)
            got = parse(out)
            if got:
                break
        for i, r in enumerate(batch):
            g = got.get(i + 1)
            if g is None or not isinstance(g.get('ok'), bool):
                st['noreply'] += 1            # 기록하지 않는다 → 다음 실행에서 다시 보낸다
                continue
            ok, why, ev = g['ok'], str(g.get('why', ''))[:60], str(g.get('evidence', ''))[:200]
            if ok and r['kind'] == 'A' and (not ev or ev not in r['passage']):
                ok, why = False, '근거 인용 실패'
                st['cite'] += 1
            fo.write(json.dumps({'key': r['key'], 'src': r['_src'], 'ok': ok, 'why': why, 'evidence': ev},
                                ensure_ascii=False) + '\n')
            st['ok' if ok else 'bad'] += 1
        fo.flush()
        st['done'] += 1
        print('JUDGE {}/{} · 정상 {} · 비정상 {} (근거 인용 실패 {}) · 응답 없음 {} · {:.0f}분'.format(
            st['done'], len(batches), st['ok'], st['bad'], st['cite'], st['noreply'], (time.time() - t0) / 60), flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, batches))
    print('JUDGE_DONE 정상 {} · 비정상 {} (근거 인용 실패 {}) · 응답 없음 {}'.format(
        st['ok'], st['bad'], st['cite'], st['noreply']), flush=True)


if __name__ == '__main__':
    main()
