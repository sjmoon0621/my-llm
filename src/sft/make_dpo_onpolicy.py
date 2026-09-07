"""모델 답변 수집 — 질문 / 원본 정답 / 모델 답변을 뽑는다 (DPO 재료)

    .venv/bin/python src/sft/make_dpo_onpolicy.py \
        --ckpt runs/15_260905_sft-multiturn-arith_11M/best.pt --n 5000

────────────────────────────────────────────────────────────────
왜 기존 AI Hub RM 쌍으로는 안 되는가
────────────────────────────────────────────────────────────────
data/sft/dpo_pairs.jsonl(AI Hub RM 1위/최하위)을 재보니:

  chosen에 '질문 복사' 1,388개 · rejected에는 1개
      -> SFT에서 방금 제거한 반향 패턴을 **더 좋은 답이라고** 가르친다
  반복 횟수 중앙값 chosen 4 · rejected 4
      -> 우리 최대 결함인 반복을 전혀 구분하지 않는다
  chosen이 더 긴 비율 63%
      -> DPO의 알려진 길이 편향을 키운다

DPO는 rejected가 **정책 모델 자신의 출력**일 때 가장 잘 듣는다.
우리 모델이 뭘 틀리는지 이미 측정했으니 그걸 직접 뽑는다.

────────────────────────────────────────────────────────────────
자동 판정 — 사람 손이 필요 없다
────────────────────────────────────────────────────────────────
  반복      8글자 구절이 --rep-th 회 이상 등장
  반향      답변이 질문의 앞부분을 그대로 되풀이
  미종료    EOT 없이 길이 한도까지 감
            ⚠️ --npred를 넉넉히 줘야 한다. 짧게 주면 **정상 답변이 잘린 것**을
               결함으로 집계한다 (실측: npred 200에서 미종료 47/49로 대부분이 오탐)
  산술 오답  결론식(따라서 A + B = C)이 실제 계산과 다름

넷 중 하나라도 걸리면 rejected로 채택한다. 깨끗하게 생성된 것은 버린다
(고칠 게 없는 쌍은 DPO에 도움이 안 된다).
"""
import argparse
import json
import os
import random
import re
import sys

import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from bpe import BPE                                            # noqa: E402
from model_v2 import GPTv2                                     # noqa: E402
from progress import Progress                                  # noqa: E402
from train_gpt import GPT                                      # noqa: E402

CONC = re.compile(r'따라서\s*(\d+)\s*([+\-×])\s*(\d+)\s*=\s*(\d+)')


def repeats(s, n=8):
    return max((s.count(s[i:i + n]) for i in range(0, max(1, len(s) - n))), default=1)


def flaws(q, a, stopped, rep_th):
    """이 출력이 왜 나쁜가. 비어 있으면 깨끗한 출력."""
    out = []
    if repeats(a) >= rep_th:
        out.append('반복')
    if a.strip()[:18] and a.strip()[:18] == q.strip()[:18]:
        out.append('반향')
    if not stopped:
        out.append('미종료')
    m = CONC.search(a)
    if m:
        x, op, y, z = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
        if {'+': x + y, '-': x - y, '×': x * y}[op] != z:
            out.append('산술오답')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data', nargs='+',
                    default=['data/sft/sft_pairs.jsonl', 'data/sft/arith_sft.jsonl'])
    ap.add_argument('--n', type=int, default=5000, help='시도할 질문 수')
    ap.add_argument('--out', default=None,
                    help='기본값은 체크포인트 폴더명에서 자동 생성 — '
                         'data/sft/answers/<런이름>.jsonl. 모델마다 다시 뽑을 것이므로 '
                         '파일이 겹치지 않게 한다')
    ap.add_argument('--batch', type=int, default=24)
    ap.add_argument('--npred', type=int, default=520,
                    help="넉넉히 줄 것. SFT 답변 길이 중앙값이 331토큰이라 "
                         "200이면 정상 답변의 75%%가 잘려 '미종료'로 잘못 집계된다 "
                         "(520이면 6%%). 이 프로젝트에서 반복된 함정이다 — "
                         "run05 EOT 오판, run14 산술 1/40 오판이 같은 원인이었다")
    ap.add_argument('--temp', type=float, default=1.0,
                    help='결함을 끌어내려면 높게. 그리디는 결함이 덜 나온다')
    ap.add_argument('--rep-th', type=int, default=6)
    ap.add_argument('--filter', action='store_true',
                    help="규칙에 걸린 것만 저장한다. **기본은 전량 저장**이다 — "
                         "8글자 반복 임계 6이 사람이 쓴 정답의 45%%를 오탐해서, "
                         "규칙으로 거르면 멀쩡한 답까지 rejected로 들어간다. "
                         "판정은 LLM 심판에게 맡기고, 이 필터는 후보가 너무 많을 때만 쓴다")
    ap.add_argument('--seed', type=int, default=20260906)
    ap.add_argument('--progress', default='auto',
                    choices=['auto', 'bar', 'plain', 'off'])
    a = ap.parse_args()

    run_name = os.path.basename(os.path.dirname(os.path.abspath(a.ckpt)))
    if a.out is None:
        a.out = 'data/sft/answers/{}.jsonl'.format(run_name)

    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    m = ck['tokenizer']
    tok = BPE([tuple(x) for x in m['merges']], list(m['vocab']))
    sp = ck['special']
    Model = GPTv2 if ck['cfg'].get('arch') == 'v2' else GPT
    model = Model(ck['cfg'], drop=0.0).to(dev)
    model.load_state_dict(ck['model'])
    model.eval()
    T = ck['cfg']['block_size']

    pairs = []
    for f in a.data:
        pairs += [json.loads(l) for l in open(f, encoding='utf-8')]
    r = random.Random(a.seed)
    pairs = r.sample(pairs, min(a.n, len(pairs)))
    print("{} · {} · 질문 {:,}개 · 배치 {} · temp {}".format(
        a.ckpt, dev, len(pairs), a.batch, a.temp))

    @torch.no_grad()
    def gen(batch):
        """왼쪽 패딩으로 묶어 한 번에 생성. **KV 캐시**를 쓴다.

        캐시 없이는 토큰마다 전체 시퀀스를 다시 밀어서 520토큰 생성이
        1+2+...+520 = 135,460 토큰-순전파가 된다. 캐시는 520이면 된다.
        실측(MPS 배치 32, 200토큰): 28.3초 -> 4.2초.
        """
        seqs = [[sp['user']] + tok.encode(p['question'])[:200] + [sp['assistant']]
                for p in batch]
        L = max(len(s) for s in seqs)
        idx = torch.tensor([[sp['eot']] * (L - len(s)) + s for s in seqs], device=dev)
        done = torch.zeros(len(batch), dtype=torch.bool, device=dev)
        outs = [[] for _ in batch]
        caches, cur, pos = model.empty_cache(), idx, 0
        for _ in range(a.npred):
            if pos + cur.shape[1] > T:            # 문맥을 넘기면 캐시를 버리고 재시작
                caches, cur, pos = model.empty_cache(), idx[:, -T + 1:], 0
            lg, caches = model(cur, caches=caches, pos=pos)
            pos += cur.shape[1]
            lg = lg[:, -1, :] / a.temp
            v, _ = lg.topk(50, dim=-1)
            lg = lg.masked_fill(lg < v[:, [-1]], -float('inf'))
            nx = torch.multinomial(F.softmax(lg, -1), 1)
            for i, t in enumerate(nx[:, 0].tolist()):
                if not done[i]:
                    if t == sp['eot']:
                        done[i] = True
                    else:
                        outs[i].append(t)
            idx = torch.cat([idx, nx], 1)
            cur = nx
            if bool(done.all()):
                break
        return [(tok.decode(o), bool(d)) for o, d in zip(outs, done.tolist())]

    # ⚠️ 배치마다 append로 저장한다. 끝에 한 번에 쓰면 중간에 죽을 때 전부 날아간다
    #    (실측: MPS가 10시간 만에 멈춰 3,264문항 처리분이 통째로 소실됐다)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    fp = open(a.out, 'w', encoding='utf-8')
    kept, seen = [], 0
    tally = {}
    bar = Progress(len(pairs), mode=a.progress)
    for i in range(0, len(pairs), a.batch):
        batch = pairs[i:i + a.batch]
        for p, (text, stopped) in zip(batch, gen(batch)):
            seen += 1
            f = flaws(p['question'], text, stopped, a.rep_th)
            if a.filter and not f:
                continue
            for k in f:
                tally[k] = tally.get(k, 0) + 1
            # 아직 판정 전이므로 'rejected'라 부르지 않는다.
            #   chosen  = 데이터셋 원본 답 (AI Hub 사람 작성 / 파이썬 산술)
            #   answer  = 우리 모델이 실제로 뱉은 답
            # 심판을 거친 뒤에야 chosen/rejected 쌍이 된다 (train_dpo.py 입력 형식).
            rec = {"model": run_name, "question": p['question'],
                   "chosen": p['answer'], "answer": text, "flaws": f}
            kept.append(rec)
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fp.flush()
        bar.update(seen, saved="{:,}".format(len(kept)),
                   flaw="{:.0f}%".format(sum(tally.values()) / max(1, seen) * 100))
        if (i // a.batch) % 20 == 0 and i:
            bar.write("  {:,}/{:,} · 저장 {:,} · 결함표시 {:.0f}%".format(
                seen, len(pairs), len(kept),
                sum(tally.values()) / max(1, seen) * 100))

    bar.close()
    fp.close()
    print("\n-> {}  ({:,}쌍 / {:,} 시도 = {:.0f}%)".format(
        a.out, len(kept), seen, len(kept) / max(1, seen) * 100))
    for k, v in sorted(tally.items(), key=lambda x: -x[1]):
        print("   {:<8}{:>6,}".format(k, v))


if __name__ == '__main__':
    main()
