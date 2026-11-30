"""정제 SFT 세트 v1 (11-12) — Gemini 판정 + luna 수정 결과를 원본에 합친다

    .venv/bin/python src/sft/build_clean_sft.py

출력: data/sft/clean_v1/{sft_pairs,facts_train,multiturn}.jsonl + report.json
      원본과 같은 필드 구조라 train_sft.py --data 에 그대로 넣는다.

────────────────────────────────────────────────────────────────
규칙
────────────────────────────────────────────────────────────────
  sft_pairs·facts_train
    Gemini 정상            → 원본 그대로
    luna keep              → 원본 그대로
    luna rewrite           → 질문 그대로 + 새 답 (원답은 answer0)
    luna drop · 응답 없음  → 뺀다
  공통: 질문·답에 개인정보 자리표시(<NAME> 등)가 남아 있으면 뺀다 — 사전학습 전처리와 같은 결정
  multiturn
    switch   → 정제된 sft_pairs로 make_multiturn.py를 다시 돌려 새로 만든다 (같은 시드, 4,000개)
    followup → Gemini 정상이고, 1턴(sft_pairs)이 바뀌지 않은 것만. 1턴 답이 다시 쓰였으면
               2턴이 옛 답을 가리킬 수 있어 뺀다 (나중에 2턴도 다시 쓸 대상, report에 개수)
  tool_sft·identity는 여기서 다루지 않는다 (tool_sft는 판정 중, identity는 11월 새 데이터 사용)
"""
import glob
import json
import os
import random
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
A = os.path.join(ROOT, 'data/sft/audit')
OUT = os.path.join(ROOT, 'data/sft/clean_v1')
MASK = re.compile(r'<[A-Z_]{2,20}>')


def src(name):
    local = os.path.join(ROOT, 'data/local_src/sft', name + '.jsonl')
    return local if os.path.exists(local) else os.path.join(ROOT, 'data/sft', name + '.jsonl')


def lines_of(path):
    return {json.loads(l)['line'] for l in open(path) if l.strip()} if os.path.exists(path) else set()


def fixes(name):
    rows = {}
    for p in glob.glob(os.path.join(A, name + '_fixed*.jsonl')):
        for l in open(p, encoding='utf-8'):
            if l.strip():
                d = json.loads(l)
                rows[d['line']] = d
    return rows


def clean_pairs(name):
    raw = open(src(name), encoding='utf-8').read().splitlines()
    ok = lines_of(os.path.join(A, name + '.ok.jsonl'))
    fx = fixes(name)
    out, st, changed = [], {'정상': 0, '유지': 0, '다시 씀': 0, '버림': 0, '응답 없음': 0, '자리표시': 0, '판정 없음': 0}, set()
    for i, l in enumerate(raw):
        d = json.loads(l)
        if i in ok:
            kind = '정상'
        elif i in fx:
            v = fx[i]['verdict']
            kind = {'keep': '유지', 'rewrite': '다시 씀', 'drop': '버림'}[v]
            if v == 'rewrite':
                d = {**d, 'answer': fx[i]['answer'], 'answer0': d['answer'], 'fixer': fx[i]['fixer']}
                changed.add(d['question'].strip())
            elif v == 'drop':
                changed.add(d['question'].strip())
        else:
            kind = '응답 없음' if os.path.exists(os.path.join(A, name + '.flagged.jsonl')) else '판정 없음'
            changed.add(d['question'].strip())
        if kind in ('버림', '응답 없음', '판정 없음'):
            st[kind] += 1
            continue
        if MASK.search(d.get('question', '') + d.get('answer', '')):
            st['자리표시'] += 1
            changed.add(d['question'].strip())
            continue
        st[kind] += 1
        out.append(d)
    return out, st, changed


def write(name, rows):
    with open(os.path.join(OUT, name + '.jsonl'), 'w', encoding='utf-8') as f:
        for d in rows:
            f.write(json.dumps(d, ensure_ascii=False) + '\n')


def main():
    os.makedirs(OUT, exist_ok=True)
    report = {}
    pairs, report['sft_pairs'], changed_q = clean_pairs('sft_pairs')
    write('sft_pairs', pairs)
    facts, report['facts_train'], _ = clean_pairs('facts_train')
    write('facts_train', facts)

    sw_path = os.path.join(OUT, '_switch.jsonl')
    subprocess.run([sys.executable, os.path.join(ROOT, 'src/sft/make_multiturn.py'), '--sft', os.path.join(OUT, 'sft_pairs.jsonl'),
                    '--switch', '4000', '--out', sw_path], check=True, cwd=ROOT, capture_output=True)
    switch = [json.loads(l) for l in open(sw_path, encoding='utf-8')]
    os.remove(sw_path)

    full = [json.loads(l) for l in open(os.path.join(ROOT, 'data/sft/multiturn_followup_full.jsonl'), encoding='utf-8')]
    fu_ok = lines_of(os.path.join(A, 'multiturn_followup_full.ok.jsonl'))
    fu, fst = [], {'정상': 0, '비정상': 0, '1턴 바뀜': 0, '자리표시': 0}
    for i, d in enumerate(full):
        if i not in fu_ok:
            fst['비정상'] += 1
        elif d['turns'][0]['q'].strip() in changed_q:
            fst['1턴 바뀜'] += 1
        elif any(MASK.search(t['q'] + t['a']) for t in d['turns']):
            fst['자리표시'] += 1
        else:
            fst['정상'] += 1
            fu.append(d)
    multi = switch + fu
    random.Random(20261112).shuffle(multi)
    write('multiturn', multi)
    report['multiturn'] = {'switch(재생성)': len(switch), 'followup': fst}
    report['합계'] = {'sft_pairs': len(pairs), 'facts_train': len(facts), 'multiturn': len(multi)}
    json.dump(report, open(os.path.join(OUT, 'report.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
