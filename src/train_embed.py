"""사전학습된 GPTv2를 검색용 임베딩 모델로 대조학습한다 (notes/30).

    .venv/bin/python -u src/train_embed.py --init runs/25_colab_71m/best.pt --run embed_75M_pilot --max-minutes 4
    .venv/bin/python -u src/train_embed.py --init runs/25_colab_71m/best.pt --run embed_75M --steps 3000

입력 data/embed75/pairs_train.jsonl, pairs_val.jsonl (make_embed_pairs.py).
벡터 = 마지막 층(norm_f 뒤) 은닉 상태를 패딩 빼고 평균 → L2 정규화. LM head는 안 쓴다.
인과 마스크라 오른쪽 패딩은 앞 토큰 계산에 영향이 없다 — 평균에서만 빼면 된다.
질문은 "질문: ", 문서는 "문서: "를 앞에 붙여 두 역할을 구분한다 (E5의 query:/passage:).
손실 InfoNCE: 배치 B쌍의 코사인 유사도 행렬 S(B×B)를 τ로 나눠 행마다 정답이 대각선인 분류.
다른 쌍의 문서가 공짜 오답(in-batch negative)이라 배치가 클수록 신호가 세다.
배치는 질문형(rag) 쌍을 --rag-frac(기본 절반)만큼, 나머지를 위키 제목-본문 쌍으로 채운다. rag는 4,842쌍뿐이라 섭어 뽑으면
배치의 2%밖에 안 돼서, 평가 질문과 같은 말투를 거의 못 본다. 두 풀은 각각 섞어 돌며 다 쓰면 다시 섞는다.
--haiku-frac > 0이면 Haiku 예상 질문(요약문에 딸린 질문)을 따로 떼어 세 풀로 뽑는다. 한 풀로 합치면 41.7만 쌍이
드루 질문 4,842쌍을 덮어 토막글(원문) 검색이 크게 나빠졌다 (notes/30 §9).
--stub-frac > 0이면 토막글 질문 쌍(make_embed_pairs.py --stub)도 따로 떼어 네 풀로 뽑는다 (notes/30 §11).
--gc-chunk c: GradCache(notes/32). 배치 B를 c씩 잘라 그래디언트 없이 벡터만 모으고, B×B 손실의 벡터 그래디언트를 구한 뒤
조각별로 다시 인코딩해 (v·g).sum()을 역전파한다. 파라미터 그래디언트는 큰 배치를 한 번에 돌린 것과 같고 메모리는 조각만큼.
drop=0이라 두 번의 순전파가 같은 값을 낸다. M1에서 배치 16이 메모리 한계여서 오답이 15개뿐이었다.
같은 제목이 한 배치에 두 번 들어오면 서로 오답이 돼 버리므로 배치는 제목이 겹치지 않게 뽑는다.
배치는 항상 q_len·d_len까지 채운다 (고정 모양). 길이가 매번 다르면 MPS가 모양별 메모리를 계속 잡아 스왑으로 느려졌다
(2026-10-21 시범: 5스텝까지 3.8초/스텝 → 6~11스텝에 약 4분). 10스텝마다 MPS 캐시도 비운다.
--distill: KURE를 교사로 증류한다 (notes/31). 배치 B쌍마다 문서는 정답 B개 + KURE가 캐낸 어려운 오답 B개.
손실 = InfoNCE(학생, 대각선) + λ·KL(교사 분포 || 학생 분포). 교사 점수는 make_distill_data.py가 미리 저장한 KURE 벡터의 내적이라
학습 중 KURE를 돌리지 않는다. 문서가 2B개라 M1에서는 B=8(문서 16개)이 스왑 없는 크기다.
저장: runs/<run>/best.pt (val in-batch 정확도 최고), last.pt. 체크포인트에 'embed' 설정(풀링·접두어·길이)을 같이 넣는다.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE                      # noqa: E402
from model_v2 import GPTv2               # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q_PREFIX, D_PREFIX = '질문: ', '문서: '


def load_base(path, dev):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = ck['cfg']
    tok = BPE([tuple(m) for m in ck['tokenizer']['merges']], list(ck['tokenizer']['vocab']))
    model = GPTv2(cfg, drop=0.0)
    model.load_state_dict(ck['model'])
    return ck, tok, model.to(dev)


def batch_ids(tok, texts, prefix, max_len, dev):
    seqs = [tok.encode(prefix + t)[:max_len] for t in texts]
    T = max_len
    idx = torch.zeros(len(seqs), T, dtype=torch.long)
    mask = torch.zeros(len(seqs), T)
    for i, s in enumerate(seqs):
        idx[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
    return idx.to(dev), mask.to(dev)


def embed(model, idx, mask):
    x = model.tok_emb(idx)
    f = model.freqs_cis[:idx.shape[1]]
    for blk in model.blocks:
        x = blk(x, f)
    x = model.norm_f(x)
    v = (x * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
    return F.normalize(v.float(), dim=-1)


def endless(rows, rng):
    while True:
        order = list(range(len(rows)))
        rng.shuffle(order)
        for i in order:
            yield rows[i]


def batches(rows, B, rng, rag_frac, haiku_frac=0.0, stub_frac=0.0):
    split = [s for s, f in (('haiku', haiku_frac), ('stub', stub_frac)) if f > 0]
    pools = {}
    for r in rows:
        s = r['src'] if r['src'] == 'wiki' or r['src'] in split else 'rag'
        pools.setdefault(s, []).append(r)
    fr = dict(rag=rag_frac, haiku=haiku_frac, stub=stub_frac)
    n = {s: round(B * fr[s]) if pools.get(s) else 0 for s in ['rag'] + split}
    n['wiki'] = B - sum(n.values())
    streams = {s: endless(p, rng) for s, p in pools.items() if p}
    while True:
        cur, seen = [], set()
        for src, k in n.items():
            n_src = k
            got = 0
            while got < n_src:
                r = next(streams[src])
                if r['title'] in seen:
                    continue
                cur.append(r)
                seen.add(r['title'])
                got += 1
        rng.shuffle(cur)
        yield cur


def step_loss(model, tok, rows, a, dev):
    qi, qm = batch_ids(tok, [r['q'] for r in rows], Q_PREFIX, a.q_len, dev)
    di, dm = batch_ids(tok, [r['d'] for r in rows], D_PREFIX, a.d_len, dev)
    s = embed(model, qi, qm) @ embed(model, di, dm).T / a.tau
    target = torch.arange(len(rows), device=dev)
    return F.cross_entropy(s, target), (s.argmax(1) == target).float().mean().item()


def step_loss_gc(model, tok, rows, a, dev):
    qi, qm = batch_ids(tok, [r['q'] for r in rows], Q_PREFIX, a.q_len, dev)
    di, dm = batch_ids(tok, [r['d'] for r in rows], D_PREFIX, a.d_len, dev)
    c = a.gc_chunk
    cuts = range(0, len(rows), c)
    with torch.no_grad():
        q = torch.cat([embed(model, qi[s:s + c], qm[s:s + c]) for s in cuts])
        d = torch.cat([embed(model, di[s:s + c], dm[s:s + c]) for s in cuts])
    q.requires_grad_()
    d.requires_grad_()
    s = q @ d.T / a.tau
    target = torch.arange(len(rows), device=dev)
    loss = F.cross_entropy(s, target)
    loss.backward()
    for idx, mask, g in ((qi, qm, q.grad), (di, dm, d.grad)):
        for st in cuts:
            (embed(model, idx[st:st + c], mask[st:st + c]) * g[st:st + c]).sum().backward()
    return loss.detach(), (s.argmax(1) == target).float().mean().item()


def step_loss_distill(model, tok, rows, a, dev, teach):
    qi, qm = batch_ids(tok, [r['q'] for r in rows], Q_PREFIX, a.q_len, dev)
    di, dm = batch_ids(tok, [r['d'] for r in rows] + [r['neg_d'] for r in rows], D_PREFIX, a.d_len, dev)
    s = embed(model, qi, qm) @ embed(model, di, dm).T / a.tau
    ix = torch.tensor([r['i'] for r in rows], device=dev)
    tq, td = teach['q'][ix], torch.cat([teach['p'][ix], teach['n'][ix]])
    t = (tq @ td.T) / a.tau_t
    target = torch.arange(len(rows), device=dev)
    ce = F.cross_entropy(s, target)
    kl = F.kl_div(F.log_softmax(s, 1), F.log_softmax(t, 1), log_target=True, reduction='batchmean')
    return ce + a.distill_w * kl, (s.argmax(1) == target).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--max-minutes', type=float, default=0, help='0이면 시간 제한 없음')
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--q-len', type=int, default=64)
    ap.add_argument('--d-len', type=int, default=256)
    ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--warmup', type=int, default=100)
    ap.add_argument('--tau', type=float, default=0.05)
    ap.add_argument('--rag-frac', type=float, default=0.5, help='배치 중 질문형(rag·haiku) 쌍 비율')
    ap.add_argument('--haiku-frac', type=float, default=0.0,
                    help='0보다 크면 haiku 쌍을 별도 풀로 이 비율만큼 (rag는 --rag-frac만큼, 나머지 wiki)')
    ap.add_argument('--stub-frac', type=float, default=0.0, help='0보다 크면 토막글 질문 쌍(src=stub)을 별도 풀로 이 비율만큼')
    ap.add_argument('--train-file', default='pairs_train.jsonl', help='data/embed75/ 안의 학습 쌍 파일 (pairs_train_haiku.jsonl 등)')
    ap.add_argument('--distill', action='store_true', help='KURE 교사 증류 (data/embed75/distill*, notes/31)')
    ap.add_argument('--tau-t', type=float, default=0.05, help='교사 점수 온도')
    ap.add_argument('--distill-w', type=float, default=1.0, help='KL 항 가중치 λ')
    ap.add_argument('--gc-chunk', type=int, default=0, help='GradCache 조각 크기 (0이면 끄기, notes/32)')
    ap.add_argument('--eval-every', type=int, default=100)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    dev = a.device if a.device != 'auto' else ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)

    ck, tok, model = load_base(os.path.join(ROOT, a.init) if not os.path.isabs(a.init) else a.init, dev)
    read = lambda n: [json.loads(l) for l in open(os.path.join(ROOT, 'data/embed75', n), encoding='utf-8')]
    train, val = read(a.train_file), read('pairs_val.jsonl')
    teach = None
    if a.distill:
        import numpy as np
        train = [dict(r, i=i) for i, r in enumerate(read('distill.jsonl'))]
        teach = {k: torch.from_numpy(np.load(os.path.join(ROOT, 'data/embed75', 'distill_t{}.npy'.format(k))).astype('float32')).to(dev)
                 for k in ('q', 'p', 'n')}
        assert all(len(v) == len(train) for v in teach.values())
    out = os.path.join(ROOT, 'runs', a.run)
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, 'train.log'), 'a', encoding='utf-8')

    def say(msg):
        print(msg, flush=True)
        log.write(msg + '\n')
        log.flush()

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.01)
    lr_at = lambda i: a.lr * min(1, (i + 1) / a.warmup) * (0.5 * (1 + math.cos(math.pi * min(1, i / a.steps))))
    say('init {} · {:.1f}M · train {}쌍 · val {}쌍 · B={} (rag {:.0%}) · q{} d{} · lr {} · τ {} · {}'.format(
        a.init, sum(p.numel() for p in model.parameters()) / 1e6, len(train), len(val), a.batch_size, a.rag_frac,
        a.q_len, a.d_len, a.lr, a.tau, dev))

    def save(name, val_acc, step):
        torch.save({**{k: ck[k] for k in ('cfg', 'tokenizer', 'chars_per_token')}, 'model': model.state_dict(),
                    'iter': step, 'val_acc': val_acc, 'init': a.init,
                    'embed': dict(pool='mean', q_prefix=Q_PREFIX, d_prefix=D_PREFIX, q_len=a.q_len, d_len=a.d_len)},
                   os.path.join(out, name))

    def evaluate():
        model.eval()
        with torch.no_grad():
            qv, dv = [], []
            for s in range(0, len(val), a.batch_size):
                rows = val[s:s + a.batch_size]
                qv.append(embed(model, *batch_ids(tok, [r['q'] for r in rows], Q_PREFIX, a.q_len, dev)))
                dv.append(embed(model, *batch_ids(tok, [r['d'] for r in rows], D_PREFIX, a.d_len, dev)))
            s = torch.cat(qv) @ torch.cat(dv).T
            acc = (s.argmax(1) == torch.arange(len(val), device=dev)).float().mean().item()
        model.train()
        if dev == 'mps':
            torch.mps.empty_cache()
        return acc

    best = evaluate()
    say('step 0 · val in-batch 정확도 {:.3f} (val {}쌍 전체가 한 배치)'.format(best, len(val)))
    model.train()
    t0, step, done = time.time(), 0, False
    while not done:
        for rows in batches(train, a.batch_size, rng, a.rag_frac, a.haiku_frac, a.stub_frac):
            for g in opt.param_groups:
                g['lr'] = lr_at(step)
            opt.zero_grad(set_to_none=True)
            if a.gc_chunk:
                loss, acc = step_loss_gc(model, tok, rows, a, dev)
            else:
                loss, acc = step_loss_distill(model, tok, rows, a, dev, teach) if a.distill else step_loss(model, tok, rows, a, dev)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 20 == 0 or step <= 5:
                el = time.time() - t0
                say('step {} · loss {:.3f} · 배치 정확도 {:.2f} · {:.2f}초/스텝 · {:.1f}분'.format(step, loss.item(), acc, el / step, el / 60))
            if step % a.eval_every == 0:
                v = evaluate()
                say('step {} · val in-batch 정확도 {:.3f}'.format(step, v))
                if v > best:
                    best = v
                    save('best.pt', v, step)
            if dev == 'mps' and step % 10 == 0:
                torch.mps.empty_cache()
            if step >= a.steps or (a.max_minutes and time.time() - t0 > a.max_minutes * 60):
                done = True
                break
    v = evaluate()
    if v > best:
        best = v
        save('best.pt', v, step)
    save('last.pt', v, step)
    say('끝 · step {} · val in-batch 정확도 마지막 {:.3f} · 최고 {:.3f} · {:.1f}분'.format(step, v, best, (time.time() - t0) / 60))


if __name__ == '__main__':
    main()
