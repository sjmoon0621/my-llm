"""평가용 기출 세트 만들기 — 학습에서 뺀 시험(HELD_RAW·csatqa 최신 2학년도)의 지문·문항을 정리한다.

    .venv/bin/python -u src/sft/build_exam_eval.py --workers 2

출력 data/sft/exam/eval_heldout.jsonl — 한 줄 = 지문 1개 {test, exam, context, qs:[{question_number, question,
option#1..5, gold}]}. 정답 풀이는 만들지 않는다(모델이 풀 문제라서). 이어 하기: 이미 있는 key는 건너뛴다.

왜: 400M SFT 2·3 epoch 비교(11-23)와 후속 연구("파인튜닝으로 국어 점수가 오르나")에 같은 평가셋을 쓴다.
시험지 날글은 make_exam_sft.structure()로 정리(DeepSeek, 원문 2글자 85% 검사)하고, csatqa는 이미 정리돼 있다.
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_exam_sft as M  # noqa: E402

OUT = 'data/sft/exam/eval_heldout.jsonl'


def csatqa_held():
    _, held = M.load_csat()
    held = set(held)
    groups = defaultdict(list)
    for l in open(os.path.join(M.SRC, 'csatqa.json'), encoding='utf-8'):
        if not l.strip():
            continue
        it = json.loads(l)
        ctx = (it.get('context') or '').strip()
        if it['test_name'] in held and str(it.get('gold', '')).strip() in '12345':
            groups[(it['test_name'], ctx)].append(it)
    out = []
    for (name, ctx), qs in groups.items():
        qs = [{k: q[k] for k in q if k == 'question_number' or k == 'question' or k == 'gold' or k.startswith('option#')}
              for q in qs]
        out.append({'key': 'cq-' + M.hashlib.sha1((name + ctx).encode()).hexdigest()[:14], 'test': 'csatqa ' + name,
                    'exam': '수능·모의평가', 'context': ctx, 'qs': qs})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=2)
    a = ap.parse_args()
    held_raw = {k: set(v) for k, v in M.HELD_RAW.items()}
    M.HELD_RAW.clear()                       # 평가용 시험도 세트로 나누려고 잠시 비운다
    jobs, _ = M.load_raw()
    jobs = [j for j in jobs if int(j['test'].split()[1]) in held_raw.get(j['test'].split()[0], ())]
    have = {json.loads(l)['key'] for l in open(OUT, encoding='utf-8')} if os.path.exists(OUT) else set()
    cq = [r for r in csatqa_held() if r['key'] not in have]
    with open(OUT, 'a', encoding='utf-8') as f:
        for r in cq:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    jobs = [j for j in jobs if j['key'] not in have]
    print('평가용 시험지 세트 {} · csatqa 지문 {}'.format(len(jobs), len(cq)), flush=True)
    ok = bad = 0

    def one(j):
        return j, M.structure(j)

    with ThreadPoolExecutor(a.workers) as ex, open(OUT, 'a', encoding='utf-8') as f:
        for i, (j, r) in enumerate(ex.map(one, jobs), 1):
            if r:
                f.write(json.dumps({'key': j['key'], 'test': j['test'], 'exam': j['exam'], 'context': r['context'],
                                    'qs': r['qs']}, ensure_ascii=False) + '\n')
                f.flush(); ok += 1
            else:
                bad += 1
            print('EVALSET {}/{} · 통과 {} · 실패 {}'.format(i, len(jobs), ok, bad), flush=True)
    print('EVALSET_DONE 통과 {} · 실패 {}'.format(ok, bad), flush=True)


if __name__ == '__main__':
    main()
