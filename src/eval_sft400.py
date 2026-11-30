"""SFT 모델 평가 — 평가용 기출 정답률 + system 지시 따르기 (400M 2·3 epoch 비교, 11-23).

    python src/eval_sft400.py --ckpt runs/31_sft-v2_400M_2ep/best.pt --evalset data/sft/exam/eval_heldout.jsonl \
        --out runs/31_sft-v2_400M_2ep/eval.json --device cuda

기출: 문항마다 학습 첫 턴과 같은 꼴(지문 + 발문 + 선지)로 묻고 탐욕 생성, 마지막 '정답: n'을 공식 정답과 대조.
'정답:' 줄이 없으면 오답으로 센다(형식 실패도 따로 센다). 찍기 기준선은 20%.
system: 코드로 판정되는 지시 4종(반말·한 문장·목록·숫자만) × 새 질문 10개, 지시 있음/없음 비교.
--dump 경로를 주면 기출 문항마다 출력 전문·생성 토큰 수를 jsonl로 남긴다(11-29 무답 원인 진단: 토큰 한도 도달·반복·형식 실패 구분).
"""
import argparse
import collections
import json
import os
import re
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE  # noqa: E402
from model_v2 import GPTv2  # noqa: E402

CIRCLE = '①②③④⑤'
HEAD = '날짜: 2026-11-23 (월) · 도구: 없음\n'
RULES = {
    '반말': ('반말로만 답해.', lambda a: not re.search(r'(요|니다|세요)[.!?]?\s*$|요\.|니다\.', a)),
    '한 문장': ('답은 한 문장으로만.', lambda a: '\n' not in a.strip() and len(re.findall(r'[.!?](\s|$)', a.strip())) <= 1),
    '목록': ('답은 "- "로 시작하는 목록 3~5개로만 써.',
           lambda a: (lambda ls: len(ls) >= 3 and sum(l.startswith('- ') for l in ls) >= 0.8 * len(ls))(
               [l.strip() for l in a.splitlines() if l.strip()])),
    '숫자만': ('숫자만 답해. 다른 말은 쓰지 마.', lambda a: bool(re.fullmatch(r'\s*[0-9][0-9,.]*\s*[가-힣%]{0,3}\s*', a))),
}
QS = ['겨울에 건강을 지키는 방법을 알려줘.', '책을 꾸준히 읽으려면 어떻게 해야 해?', '서울은 어떤 도시야?', '물을 많이 마시면 좋은 점은?',
      '좋은 친구란 어떤 사람일까?', '운동을 시작하려는데 뭐부터 하면 돼?', '스트레스를 줄이는 방법은?', '비행기는 어떻게 하늘을 날아?',
      '시험 공부 계획은 어떻게 세워?', '고양이와 개의 차이는 뭐야?']
NQS = ['1년은 며칠이야?', '사람 손가락은 모두 몇 개야?', '일주일은 며칠이야?', '1시간은 몇 분이야?', '한국 광복은 몇 년이야?',
       '물이 끓는 온도는 몇 도야?', '12 곱하기 12는?', '하루는 몇 시간이야?', '정삼각형 한 각은 몇 도야?', '100 나누기 4는?']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--evalset', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--max-new', type=int, default=600)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--shard', default='0/1', help='i/n: 지문을 n등분해 GPU마다 나눠 푼다. system 평가는 0번만')
    ap.add_argument('--sys-n', type=int, default=10)
    ap.add_argument('--dump', default='', help='기출 출력 전문을 쓸 jsonl 경로')
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    meta = ck['tokenizer']
    tok = BPE([tuple(m) for m in meta['merges']], list(meta['vocab']))
    model = GPTv2(ck['cfg'], drop=0.0)
    model.load_state_dict(ck['model'])
    model = model.to(a.device).eval()
    sp = ck['special']
    T = model.block_size
    torch.manual_seed(0)

    @torch.no_grad()
    def gen(q, system=None, n=None, greedy=True):
        n = n or a.max_new
        ids = ([sp['system']] + tok.encode(system) if system else []) + [sp['user']] + tok.encode(q) + [sp['assistant']]
        ids = ids[-(T - n):]
        x = torch.tensor([ids], device=a.device)
        y = model.generate(x, n, temperature=1.0 if greedy else 0.7, top_k=1 if greedy else 50, eot=tok.eot_id)
        gen.ntok = y.shape[1] - len(ids)
        return tok.decode(y[0].tolist()[len(ids):]).replace('<|endoftext|>', '').strip()

    res = {'ckpt': a.ckpt, 'iter': ck.get('iter'), 'val': ck.get('val')}
    t0 = time.time()
    sets = [json.loads(l) for l in open(a.evalset, encoding='utf-8') if l.strip()]
    if a.limit:
        sets = sets[:a.limit]
    si, sn = map(int, a.shard.split('/'))
    sets = sets[si::sn]
    by = collections.defaultdict(lambda: [0, 0, 0])
    samples = []
    dump = open(a.dump, 'w', encoding='utf-8') if a.dump else None
    for k, s in enumerate(sets):
        group = s['test'].split()[0] if not s['test'].startswith('csatqa') else 'csatqa'
        for q in s['qs']:
            opts = '\n'.join('{} {}'.format(CIRCLE[i], str(q.get('option#%d' % (i + 1), '')).strip()) for i in range(5))
            body = '다음 글을 읽고 물음에 답하시오.\n\n{}\n\n{}\n{}'.format(s['context'], str(q['question']).strip(), opts)
            out = gen(body)
            m = re.findall(r'정답\s*[:：]\s*([①②③④⑤1-5])', out)
            ans = None if not m else (CIRCLE.index(m[-1]) + 1 if m[-1] in CIRCLE else int(m[-1]))
            for g in (group, 'all'):
                by[g][0] += ans == int(q['gold']); by[g][1] += 1; by[g][2] += ans is None
            if dump:
                dump.write(json.dumps({'test': s['test'], 'q': q['question_number'], 'gold': q['gold'], 'ans': ans,
                                       'ntok': gen.ntok, 'out': out}, ensure_ascii=False) + '\n')
                dump.flush()
            if len(samples) < 6:
                samples.append({'test': s['test'], 'q': q['question_number'], 'gold': q['gold'], 'out': out[-300:]})
        print('EXAM {}/{} · 정답률 {:.1%} · {:.0f}분'.format(k + 1, len(sets), by['all'][0] / max(1, by['all'][1]),
                                                      (time.time() - t0) / 60), flush=True)
    res['exam'] = {g: {'correct': c, 'n': n, 'acc': round(c / n, 4), 'no_answer': na} for g, (c, n, na) in by.items()}
    res['exam_samples'] = samples
    sysres = {}
    for rule, (inst, ok) in (RULES.items() if si == 0 else []):
        qs = (NQS if rule == '숫자만' else QS)[:a.sys_n]
        if not qs:  # --sys-n 0: system 평가 건너뜀
            continue
        w = [gen(q, HEAD + inst, 150, greedy=False) for q in qs]
        wo = [gen(q, None, 150, greedy=False) for q in qs]
        sysres[rule] = {'with': sum(map(ok, w)), 'without': sum(map(ok, wo)), 'n': len(qs), 'sample': [qs[0], w[0][:200], wo[0][:200]]}
        print('SYS {} 지시 있음 {}/{n} · 없음 {}/{n}'.format(rule, sysres[rule]['with'], sysres[rule]['without'], n=len(qs)), flush=True)
    res['system'] = sysres
    json.dump(res, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('EVAL_DONE 기출 {:.1%} ({}/{}) · {:.0f}분'.format(res['exam']['all']['acc'], by['all'][0], by['all'][1], (time.time() - t0) / 60))


if __name__ == '__main__':
    main()
