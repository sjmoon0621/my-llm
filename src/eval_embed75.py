"""75M 임베딩 모델과 KURE-v1을 같은 축소 색인·같은 평가셋으로 비교한다 (notes/30 §5).

    ~/.venvs/my-llm-kure/bin/python src/eval_embed75.py --ckpt runs/embed_75M_pilot/best.pt
    ~/.venvs/my-llm-kure/bin/python src/eval_embed75.py --ckpt runs/embed_75M/best.pt --n-random 0     # 67만 편 전량

축소 색인 = 평가 gold 문서 전부 + 나머지에서 무작위 n편 (seed 고정). 문서 단위 Recall@1/5/20 · MRR, gold_kind별.
KURE는 이미 만든 data/wikisum/kure/vecs.npy에서 같은 행만 꺼내 쓰고, 질문만 새로 인코딩한다.
75M은 train_embed.py의 embed()와 같은 방식(접두어 + 평균 풀링 + L2)으로 문서와 질문을 인코딩한다.
--ckpt 없이 --base runs/25_colab_71m/best.pt를 주면 대조학습 전 모델(기준점)을 같은 방식으로 잰다.
sentence-transformers가 필요해 KURE 전용 가상환경에서 돈다. 우리 모델 코드(bpe, model_v2)는 torch만 쓴다.
--ours-vecs data/wikisum/c75: embed_ours.py로 미리 만든 75M 문서 벡터를 쓴다(전량 --n-random 0 평가용). 본문을 메모리에 올리지 않는다.
--tag <이름>: 체크포인트 폴더에 eval_<이름>.txt(설정+표)와 eval_<이름>_rows.jsonl(문항별 정답 순위, 20위 밖이면 null)을 남긴다.
  논문용 통계(문항 단위 McNemar 등)를 다시 돌리지 않고 낼 수 있게.
--doc-override data/wikisum/stub/sum_all.jsonl: 색인 문서 중 그 파일에 있는 제목의 본문을 summary(다시 쓴 토막글)로 바꾼다.
  토막글 다시 쓰기 시범(notes/30 §11) B용. KURE는 원문 벡터 그대로라 이때 KURE 줄은 참고만 한다.
"""
import argparse
import collections
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from train_embed import batch_ids, embed, load_base   # noqa: E402

KS = (1, 5, 20)


def index_sel(docs, gold, n_random, seed=0):
    """축소 색인의 행 번호 (embed_input 순서). make_wiki_summary.py --pick-stubs도 같은 색인을 고르려고 쓴다."""
    if not n_random:
        return list(range(len(docs)))
    g_idx = [i for i, d in enumerate(docs) if d['title'] in gold]
    rest = [i for i, d in enumerate(docs) if d['title'] not in gold]
    rng = np.random.default_rng(seed)
    return sorted(g_idx + rng.choice(rest, size=min(n_random, len(rest)), replace=False).tolist())


def ranks(doc_vecs, titles, qv, k=20):
    s = qv @ doc_vecs.T
    out = []
    for row in s:
        top = np.argsort(-row)[:k * 3]
        r = []
        for i in top:
            if titles[i] not in r:
                r.append(titles[i])
                if len(r) == k:
                    break
        out.append(r)
    return out


def encode_ours(model, tok, texts, prefix, max_len, dev, bs=32, use_amp=False, dyn_pad=False):
    model.eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    vecs = np.zeros((len(texts), model.tok_emb.weight.shape[1]), dtype=np.float32)
    amp_ok = bool(use_amp and str(dev).startswith('cuda'))
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16, enabled=amp_ok):
        for s in range(0, len(order), bs):
            ids = order[s:s + bs]
            idx, mask = batch_ids(tok, [texts[i] for i in ids], prefix, max_len, dev, dyn_pad=dyn_pad)
            vecs[ids] = embed(model, idx, mask).float().cpu().numpy()
    return vecs


def report(name, rows, ranked, out):
    hit = collections.defaultdict(collections.Counter)
    rr = collections.defaultdict(float)
    n = collections.Counter()
    for r, rk in zip(rows, ranked):
        pos = next((i + 1 for i, t in enumerate(rk) if t in r['gold']), None)
        for g in ('전체', r['gold_kind'], r['src']):
            n[g] += 1
            for k in KS:
                hit[g][k] += pos is not None and pos <= k
            rr[g] += 1 / pos if pos else 0
    for g in ['전체'] + sorted(k for k in n if k != '전체'):
        out.append('{:<8} {:<10} {:>4} '.format(name, g, n[g]) + ''.join('{:>7.1f}%'.format(hit[g][k] / n[g] * 100) for k in KS)
                   + '{:>8.3f}'.format(rr[g] / n[g]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', help='train_embed.py 체크포인트')
    ap.add_argument('--base', help='대조학습 전 체크포인트 (기준점)')
    ap.add_argument('--n-random', type=int, default=20000, help='gold 외 무작위 문서 수, 0이면 전량')
    ap.add_argument('--eval', default=os.path.join(ROOT, 'data/sft/wiki_gold_eval_v2.jsonl'))
    ap.add_argument('--inp', default=os.path.join(ROOT, 'data/wikisum/embed_input.jsonl'), help='embed_input.jsonl 경로')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--ours-vecs', help='embed_ours.py가 만든 폴더(vecs.npy·ids.npy). 주면 문서를 다시 인코딩하지 않는다')
    ap.add_argument('--tag', help='주면 --ckpt 폴더에 eval_<tag>.txt(표)와 eval_<tag>_rows.jsonl(문항별 정답 순위)을 남긴다')
    ap.add_argument('--doc-override', help='제목→summary로 본문을 바꿀 jsonl (다시 쓴 토막글)')
    ap.add_argument('--no-kure', action='store_true', help='KURE 비교 생략 (sentence-transformers 없는 환경용)')
    ap.add_argument('--name', default='75M', help='표시 이름 (예: 75M, 400M)')
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--device', default='auto', choices=('auto', 'cuda', 'mps', 'cpu'))
    ap.add_argument('--amp', default='auto', choices=('auto', 'on', 'off'))
    ap.add_argument('--dyn-pad', action='store_true')
    a = ap.parse_args()
    dev = (a.device if a.device != 'auto' else
           'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    use_amp = (a.amp == 'on') or (a.amp == 'auto' and dev.startswith('cuda'))
    if use_amp and not dev.startswith('cuda'):
        use_amp = False
    rows = [json.loads(l) for l in open(a.eval, encoding='utf-8')]
    gold = set(t for r in rows for t in r['gold'])

    inp_path = a.inp if os.path.isabs(a.inp) else os.path.join(ROOT, a.inp)
    docs = []
    for line in open(inp_path, encoding='utf-8'):
        r = json.loads(line)
        if a.ours_vecs:
            r['text'] = ''
        docs.append(r)
    sel = index_sel(docs, gold, a.n_random, a.seed)
    titles = [docs[i]['title'] for i in sel]
    texts = [docs[i]['text'] for i in sel]
    n_over = 0
    if a.doc_override:
        over = {}
        for line in open(os.path.join(ROOT, a.doc_override), encoding='utf-8'):
            r = json.loads(line)
            over[r['title']] = r['summary']
        for j, t in enumerate(titles):
            if t in over:
                texts[j] = over[t]
                n_over += 1
    out = ['평가 {} · 문항 {} · 색인 {}편 (gold {}편 포함, 무작위 {}) · 본문 바꾼 문서 {}'.format(
        os.path.basename(a.eval), len(rows), len(sel), sum(t in gold for t in titles), a.n_random or '전량', n_over)]
    out.append('{:<8} {:<10} {:>4} '.format('방식', '묶음', 'n') + ''.join('{:>8}'.format('R@{}'.format(k)) for k in KS) + '{:>8}'.format('MRR'))

    ranked_all = {}
    if not a.no_kure:
        from sentence_transformers import SentenceTransformer
        kure_all = np.load(os.path.join(ROOT, 'data/wikisum/kure/vecs.npy'), mmap_mode='r')
        kure_docs = np.asarray(kure_all[sel], dtype=np.float32)
        kure = SentenceTransformer('nlpai-lab/KURE-v1', device=dev)
        kq = kure.encode([r['q'] for r in rows], normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
        ranked_all['KURE'] = ranks(kure_docs, titles, kq)
        report('KURE', rows, ranked_all['KURE'], out)
        del kure
        if dev == 'mps':
            torch.mps.empty_cache()

    for name, path in ((a.name + '전', a.base), (a.name, a.ckpt)):
        if not path:
            continue
        ck, tok, model = load_base(os.path.join(ROOT, path) if not os.path.isabs(path) else path, dev)
        e = ck.get('embed') or dict(q_prefix='질문: ', d_prefix='문서: ', q_len=64, d_len=256)
        t0 = time.time()
        if a.ours_vecs and name == a.name:
            vd = a.ours_vecs if os.path.isabs(a.ours_vecs) else os.path.join(ROOT, a.ours_vecs)
            assert np.array_equal(np.load(os.path.join(vd, 'ids.npy'))[sel], np.array([docs[i]['id'] for i in sel])), 'ids 순서 불일치'
            dv = np.asarray(np.load(os.path.join(vd, 'vecs.npy'), mmap_mode='r')[sel], dtype=np.float32)
        else:
            dv = encode_ours(model, tok, texts, e['d_prefix'], e['d_len'], dev, bs=a.batch_size,
                             use_amp=use_amp, dyn_pad=a.dyn_pad)
        sec = max(time.time() - t0, 1e-9)
        qv = encode_ours(model, tok, [r['q'] for r in rows], e['q_prefix'], e['q_len'], dev, bs=a.batch_size,
                         use_amp=use_amp, dyn_pad=a.dyn_pad)
        ranked_all[name] = ranks(dv, titles, qv)
        report(name, rows, ranked_all[name], out)
        out.append('  ({} 문서 인코딩 {}편 {:.0f}초 · {:.1f}편/초 · 67.3만 편 환산 {:.1f}시간)'.format(
            name, len(texts), sec, len(texts) / sec, 673097 / (len(texts) / sec) / 3600))
        del model
        if dev == 'mps':
            torch.mps.empty_cache()
    out.insert(1, '설정 ' + json.dumps(vars(a), ensure_ascii=False))
    print('\n'.join(out))
    if a.tag and a.ckpt:
        ckpt_abs = a.ckpt if os.path.isabs(a.ckpt) else os.path.join(ROOT, a.ckpt)
        d = os.path.dirname(ckpt_abs)
        with open(os.path.join(d, 'eval_{}.txt'.format(a.tag)), 'w', encoding='utf-8') as f:
            f.write('\n'.join(out) + '\n')
        with open(os.path.join(d, 'eval_{}_rows.jsonl'.format(a.tag)), 'w', encoding='utf-8') as f:
            for i, r in enumerate(rows):
                pos = {m: next((k + 1 for k, t in enumerate(rk[i]) if t in r['gold']), None) for m, rk in ranked_all.items()}
                f.write(json.dumps(dict(q=r['q'], gold=r['gold'], src=r['src'], gold_kind=r['gold_kind'], rank=pos),
                                   ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
