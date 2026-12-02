"""75M 교차 인코더(Cross-Encoder) 리랭커 학습·검증 데이터 생성 (notes/45).

    .venv/bin/python -u src/make_rerank_data.py --limit 100 --out data/rerank75_smoke   # 10초 시범
    .venv/bin/python -u src/make_rerank_data.py                                         # 전량 ~15,000그룹

질문마다 [정답 문단 1개 + 어려운 오답 7개] 그룹을 만든다 (총 8후보/그룹).
정답 문단은 하네스가 실제로 서빙하는 원문 색인(harness/data/wiki_ko_20261001)에서 꺼낸다:
  - rag   : data/sft/rag_sft.jsonl (원문 문단 그대로)
  - haiku : data/wikisum/haiku/part_*/sum.jsonl (qa[].a와 2-gram 겹침이 높은 원문 문단 매칭)
  - stub  : data/wikisum/stub_ds/sum.jsonl (동일)
어려운 오답(Hard Negatives) 3종 혼합:
  1) indoc : 같은 정답 문서 안의 다른 문단 최대 2개 (정답이 후반 문단이면 첫 문단 우선 포함 — Set B 병목 저격)
  2) bm25  : BM25 상위 1~20위 중 타 문서 문단 2개
  3) dense : 400M 임베딩(data/wikisum/e400) 상위 1~20위 중 타 문서 문단으로 나머지(3~5개) 채움
평가 누수 차단: wiki_gold_eval_v2 · bench2 Set B(v2_setB_S/L, v2_candidates) · rag_eval의 모든 정답 제목과 질문을 제외한다.
"""
import argparse
import gc
import glob
import json
import os
import random
import re
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'harness/src'))

from bm25 import query_terms, terms_of              # noqa: E402
from index import top_passages                      # noqa: E402
from make_embed_pairs import has_title              # noqa: E402
from tools import Search                            # noqa: E402
from train_embed import batch_ids, embed, load_base # noqa: E402

MAX_TEXT_CHARS = 900


def bigrams(s):
    s = re.sub(r'\s+', '', s or '')
    return {s[i:i + 2] for i in range(len(s) - 1)}


def load_eval_exclusions():
    """평가셋(wiki_gold_eval_v2 · Set B · rag_eval)의 모든 정답 제목과 질문을 모은다."""
    titles, qs = set(), set()
    v2 = os.path.join(ROOT, 'data/sft/wiki_gold_eval_v2.jsonl')
    if os.path.isfile(v2):
        for line in open(v2, encoding='utf-8'):
            r = json.loads(line)
            titles.update(r.get('gold') or [])
            if r.get('q'):
                qs.add(r['q'].strip())
    for fn in ('v2_setB_S.jsonl', 'v2_setB_L.jsonl', 'v2_candidates.jsonl'):
        p = os.path.join(ROOT, 'data/bench', fn)
        if not os.path.isfile(p):
            continue
        for line in open(p, encoding='utf-8'):
            r = json.loads(line)
            if r.get('title'):
                titles.add(r['title'])
            titles.update(r.get('gold') or [])
            if r.get('q'):
                qs.add(r['q'].strip())
    reval = os.path.join(ROOT, 'data/sft/rag_eval.jsonl')
    if os.path.isfile(reval):
        for line in open(reval, encoding='utf-8'):
            r = json.loads(line)
            if r.get('title'):
                titles.add(r['title'])
            if r.get('q'):
                qs.add(r['q'].strip())
    return titles, qs


def doc_passages(ps, d):
    lo, hi = np.searchsorted(ps.doc, [d, d + 1])
    return list(range(int(lo), int(hi)))


def best_lex_passage(ps, d, q):
    """타 문서 d에서 질문 q와 핵심어 겹침이 가장 큰 문단 1개를 고른다."""
    plist = doc_passages(ps, d)
    if not plist:
        return None
    if len(plist) == 1:
        return plist[0]
    qt = set(query_terms(q))
    tt = set(terms_of(None, ps.titles[d]))
    extra_bg = set()
    for w in qt:
        if w not in tt:
            extra_bg.update(terms_of(None, w))
    if not extra_bg:
        return plist[0]
    best_p, best_sc = plist[0], -1
    for p in plist[:12]:
        ov = len(extra_bg & set(terms_of(None, ps[p][1])))
        if ov > best_sc:
            best_sc, best_p = ov, p
    return best_p


def match_answer_passage(ps, d, title, q, ans, min_overlap=0.35):
    """문서 d의 원문 문단들 중 정답 문장 ans가 가장 잘 담긴 문단과 in-doc 오답 후보를 고른다."""
    plist = doc_passages(ps, d)
    if not plist:
        return None, []
    t_bg = bigrams(title)
    a_bg = bigrams(ans) - t_bg
    if len(a_bg) < 3:
        a_bg = bigrams(ans)
    if not a_bg:
        return None, []
    q_bg = bigrams(q) - t_bg
    scored = []
    for idx, p in enumerate(plist):
        txt = ps[p][1]
        p_bg = bigrams(txt)
        ov_a = len(a_bg & p_bg) / len(a_bg)
        ov_q = len(q_bg & p_bg) / max(1, len(q_bg))
        scored.append((ov_a, ov_q, idx, p, txt))
    scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
    top = scored[0]
    if top[0] < min_overlap:
        return None, []
    pos_idx, pos_p, pos_txt = top[2], top[3], top[4]
    # 같은 문서 내 다른 문단 중 정답 겹침이 낮은 것(특히 정답이 후반이면 첫 문단 우선)을 오답으로
    indoc = []
    others = [x for x in scored[1:] if x[0] < min(0.25, top[0] * 0.5)]
    others.sort(key=lambda x: (0 if x[2] == 0 else 1, -x[1], x[2]))
    for _, _, _, p, txt in others[:2]:
        indoc.append((title, txt[:MAX_TEXT_CHARS], 'indoc'))
    return (title, pos_txt[:MAX_TEXT_CHARS], pos_p), indoc


def mine_dense_top(items, emb_ckpt, vecs_dir, topk=20, bs=16):
    """400M 임베딩(e400)으로 모든 질문의 상위 topk 문서 번호를 저메모리로 채굴한다."""
    dev = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
    t0 = time.time()
    ck, tok, model = load_base(os.path.join(ROOT, emb_ckpt), dev)
    model.eval()
    if dev == 'mps':
        model.half()  # 400M MPS 메모리 1.6GB -> 0.8GB (스왑 방지)
    e = ck.get('embed') or dict(q_prefix='질문: ', q_len=64)
    qs = [it['q'] for it in items]
    dim = model.tok_emb.weight.shape[1]
    qv = np.zeros((len(qs), dim), dtype=np.float32)
    amp_ok = dev.startswith('cuda')
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16, enabled=amp_ok):
        for bi, s in enumerate(range(0, len(qs), bs)):
            sub = qs[s:s + bs]
            idx, mask = batch_ids(tok, sub, e['q_prefix'], e['q_len'], dev, dyn_pad=(dev != 'mps'))
            qv[s:s + len(sub)] = embed(model, idx, mask).float().cpu().numpy()
            if dev == 'mps' and (bi + 1) % 20 == 0:
                torch.mps.empty_cache()
            if (bi + 1) % 125 == 0 or s + len(sub) == len(qs):
                done = s + len(sub)
                el = time.time() - t0
                print('  400M 질문 인코딩 {}/{} ({:.1f}q/s · {:.1f}초)'.format(
                    done, len(qs), done / max(el, 1e-9), el), flush=True)
    del model, ck, tok
    gc.collect()
    if dev == 'mps':
        torch.mps.empty_cache()

    vecs = np.load(os.path.join(ROOT, vecs_dir, 'vecs.npy'), mmap_mode='r')
    n_q, n_d = len(qs), len(vecs)
    top_idx = np.zeros((n_q, topk), dtype=np.int32)
    top_sc = np.full((n_q, topk), -1e9, dtype=np.float32)

    t1 = time.time()
    q_blk, d_blk = 1024, 65536
    for ds in range(0, n_d, d_blk):
        dv = vecs[ds:ds + d_blk].astype(np.float32)
        for qs0 in range(0, n_q, q_blk):
            qs1 = min(n_q, qs0 + q_blk)
            sc = qv[qs0:qs1] @ dv.T
            k_loc = min(topk, sc.shape[1])
            loc_i = np.argpartition(-sc, k_loc - 1, axis=1)[:, :k_loc]
            loc_s = np.take_along_axis(sc, loc_i, axis=1)
            loc_i = loc_i.astype(np.int32) + ds

            comb_s = np.concatenate([top_sc[qs0:qs1], loc_s], axis=1)
            comb_i = np.concatenate([top_idx[qs0:qs1], loc_i], axis=1)
            pick = np.argpartition(-comb_s, topk - 1, axis=1)[:, :topk]
            top_sc[qs0:qs1] = np.take_along_axis(comb_s, pick, axis=1)
            top_idx[qs0:qs1] = np.take_along_axis(comb_i, pick, axis=1)
    order = np.argsort(-top_sc, axis=1)
    top_idx = np.take_along_axis(top_idx, order, axis=1)
    del qv, vecs
    gc.collect()
    print('  400M 67.3만 편 일괄 검색 {:.1f}초'.format(time.time() - t1), flush=True)
    return top_idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-rag', type=int, default=4500)
    ap.add_argument('--n-haiku', type=int, default=6000)
    ap.add_argument('--n-stub', type=int, default=4500)
    ap.add_argument('--n-neg', type=int, default=7, help='질의당 어려운 오답 수 (총 1+n_neg 후보)')
    ap.add_argument('--val-size', type=int, default=500)
    ap.add_argument('--limit', type=int, default=0, help='0보다 크면 전체 N그룹만 빠르게 생성(시범용)')
    ap.add_argument('--emb-ckpt', default='runs/35_embed_400M_pilot/best.pt')
    ap.add_argument('--vecs-dir', default='data/wikisum/e400')
    ap.add_argument('--index', default='harness/data/wiki_ko_20261001')
    ap.add_argument('--out', default='data/rerank75')
    ap.add_argument('--seed', type=int, default=20261202)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    eval_titles, eval_qs = load_eval_exclusions()
    print('평가 제외: 제목 {}개 · 질문 {}개'.format(len(eval_titles), len(eval_qs)), flush=True)

    search = Search(os.path.join(ROOT, a.index))
    ps, bm = search.ps, search.bm
    title_to_doc = {}
    for di, t in enumerate(ps.titles):
        if t not in title_to_doc:
            title_to_doc[t] = di

    if a.limit:
        a.n_rag = min(a.n_rag, max(1, a.limit // 3))
        a.n_haiku = min(a.n_haiku, max(1, a.limit // 3))
        a.n_stub = min(a.n_stub, max(1, a.limit - a.n_rag - a.n_haiku))
        a.val_size = min(a.val_size, max(4, a.limit // 10))

    items = []
    # 1) rag_sft.jsonl (이미 원문 문단이 정답으로 붙어 있음)
    rag_pool = []
    for line in open(os.path.join(ROOT, 'data/sft/rag_sft.jsonl'), encoding='utf-8'):
        r = json.loads(line)
        t, q, ptxt = r['title'], r['q'].strip(), r['passage'].strip()
        if t in eval_titles or q in eval_qs or len(ptxt) < 40:
            continue
        rag_pool.append((t, q, ptxt))
    rng.shuffle(rag_pool)
    for t, q, ptxt in rag_pool[:a.n_rag]:
        d = title_to_doc.get(t, -1)
        indoc = []
        if d >= 0:
            pref = ptxt[:60]
            plist = doc_passages(ps, d)
            others = [p for p in plist if not ps[p][1].startswith(pref) and pref not in ps[p][1]]
            q_bg = bigrams(q) - bigrams(t)
            others.sort(key=lambda p: (0 if p == plist[0] else 1, -len(q_bg & bigrams(ps[p][1]))))
            for p in others[:2]:
                indoc.append((t, ps[p][1][:MAX_TEXT_CHARS], 'indoc'))
        items.append(dict(src='rag', q=q, gold_title=t, gold_doc=d,
                          pos=(t, ptxt[:MAX_TEXT_CHARS]), indoc=indoc))
    print('  rag 수집: {}건'.format(len(items)), flush=True)

    # 2) haiku 긴 문서 QA -> 저수지 표본(최대 n_haiku*4) 후 원문 문단 매칭
    haiku_cap = max(a.n_haiku * 4, 2000)
    haiku_cands, seen_h = [], 0
    for path in sorted(glob.glob(os.path.join(ROOT, 'data/wikisum/haiku/part_*/sum.jsonl'))):
        for line in open(path, encoding='utf-8'):
            r = json.loads(line)
            t = r['title']
            if t in eval_titles or t not in title_to_doc:
                continue
            for qa in r.get('qa') or []:
                q, ans = (qa.get('q') or '').strip(), (qa.get('a') or '').strip()
                if not q or not ans or q in eval_qs or not has_title(q, t):
                    continue
                seen_h += 1
                if len(haiku_cands) < haiku_cap:
                    haiku_cands.append((t, q, ans))
                else:
                    j = rng.randrange(seen_h)
                    if j < haiku_cap:
                        haiku_cands[j] = (t, q, ans)
    rng.shuffle(haiku_cands)
    n_h = 0
    for t, q, ans in haiku_cands:
        if n_h >= a.n_haiku:
            break
        d = title_to_doc[t]
        pos, indoc = match_answer_passage(ps, d, t, q, ans, min_overlap=0.35)
        if pos is None:
            continue
        items.append(dict(src='haiku', q=q, gold_title=t, gold_doc=d, pos=(pos[0], pos[1]), indoc=indoc))
        n_h += 1
    del haiku_cands
    gc.collect()
    print('  haiku 수집: {}건 (후보 {}건 중 표본 매칭)'.format(n_h, seen_h), flush=True)

    # 3) stub_ds 토막글 QA -> 저수지 표본(최대 n_stub*4) 후 원문 문단 매칭 (104만 건 전량 적재 방지)
    keep_ids = set(json.load(open(os.path.join(ROOT, 'data/wikisum/stub_ds/ids_train.json'))))
    stub_cap = max(a.n_stub * 4, 2000)
    stub_cands, seen_s = [], 0
    with open(os.path.join(ROOT, 'data/wikisum/stub_ds/sum.jsonl'), encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            t = r['title']
            if r['id'] not in keep_ids or t in eval_titles or t not in title_to_doc:
                continue
            for qa in r.get('qa') or []:
                q, ans = (qa.get('q') or '').strip(), (qa.get('a') or '').strip()
                if not q or not ans or q in eval_qs or not has_title(q, t):
                    continue
                seen_s += 1
                if len(stub_cands) < stub_cap:
                    stub_cands.append((t, q, ans))
                else:
                    j = rng.randrange(seen_s)
                    if j < stub_cap:
                        stub_cands[j] = (t, q, ans)
    del keep_ids
    rng.shuffle(stub_cands)
    n_s = 0
    for t, q, ans in stub_cands:
        if n_s >= a.n_stub:
            break
        d = title_to_doc[t]
        pos, indoc = match_answer_passage(ps, d, t, q, ans, min_overlap=0.35)
        if pos is None:
            continue
        items.append(dict(src='stub', q=q, gold_title=t, gold_doc=d, pos=(pos[0], pos[1]), indoc=indoc))
        n_s += 1
    del stub_cands, rag_pool, title_to_doc
    print('  stub 수집: {}건 (후보 {}건 중 표본 매칭) · 합계 {}건'.format(n_s, seen_s, len(items)), flush=True)

    # 4) 400M 인코딩 전 Search(BM25) 메모리 해제 -> 400M Dense 채굴 -> Search 재오픈
    search.close()
    del search, ps, bm
    gc.collect()
    dense_top = mine_dense_top(items, a.emb_ckpt, a.vecs_dir, topk=20, bs=16)

    search = Search(os.path.join(ROOT, a.index))
    ps, bm = search.ps, search.bm
    t_bm = time.time()
    groups = []
    neg_counts = dict(indoc=0, bm25=0, dense=0)
    for idx, it in enumerate(items):
        q, gt, gd = it['q'], it['gold_title'], it['gold_doc']
        cands = [dict(title=it['pos'][0], text=it['pos'][1], kind='pos')]
        seen_txt = {it['pos'][1][:80]}
        seen_docs = {gd} if gd >= 0 else set()

        # (a) 같은 문서 내 다른 문단 (최대 2개)
        for nt, nx, nk in it['indoc'][:2]:
            if len(cands) >= 1 + a.n_neg:
                break
            if nx[:80] not in seen_txt:
                cands.append(dict(title=nt, text=nx, kind=nk))
                seen_txt.add(nx[:80])
                neg_counts['indoc'] += 1

        # (b) BM25 타 문서 오답 (최대 2개)
        bm_added = 0
        for p, _ in top_passages(bm, ps, query_terms(q), 20):
            if bm_added >= 2 or len(cands) >= 1 + a.n_neg:
                break
            d = int(ps.doc[p])
            t = ps.titles[d]
            if d in seen_docs or t == gt or t in eval_titles:
                continue
            txt = ps[p][1][:MAX_TEXT_CHARS]
            if txt[:80] in seen_txt:
                continue
            cands.append(dict(title=t, text=txt, kind='bm25'))
            seen_docs.add(d)
            seen_txt.add(txt[:80])
            bm_added += 1
            neg_counts['bm25'] += 1

        # (c) 400M Dense 타 문서 오답으로 나머지 채움
        for d in dense_top[idx]:
            if len(cands) >= 1 + a.n_neg:
                break
            d = int(d)
            t = ps.titles[d]
            if d in seen_docs or t == gt or t in eval_titles:
                continue
            p = best_lex_passage(ps, d, q)
            if p is None:
                continue
            txt = ps[p][1][:MAX_TEXT_CHARS]
            if txt[:80] in seen_txt:
                continue
            cands.append(dict(title=t, text=txt, kind='dense'))
            seen_docs.add(d)
            seen_txt.add(txt[:80])
            neg_counts['dense'] += 1

        if len(cands) == 1 + a.n_neg:
            groups.append(dict(q=q, src=it['src'], gold_title=gt, cands=cands))
        if (idx + 1) % 3000 == 0:
            print('  BM25+조립 {}/{} · {:.1f}분'.format(idx + 1, len(items), (time.time() - t_bm) / 60), flush=True)

    search.close()
    rng.shuffle(groups)
    # 제목 기준으로 train/val 분리 (같은 문서 질문이 train과 val에 나뉘지 않게)
    val_titles = set()
    val, train = [], []
    for g in groups:
        if len(val) < a.val_size and g['gold_title'] not in val_titles:
            val_titles.add(g['gold_title'])
            val.append(g)
    val_title_set = {g['gold_title'] for g in val}
    train = [g for g in groups if g['gold_title'] not in val_title_set]

    out_dir = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
    os.makedirs(out_dir, exist_ok=True)
    for fn, rows in (('train.jsonl', train), ('val.jsonl', val)):
        with open(os.path.join(out_dir, fn), 'w', encoding='utf-8') as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('완료: train {}그룹 · val {}그룹 · 오답 구성 {} → {}'.format(
        len(train), len(val), neg_counts, out_dir))


if __name__ == '__main__':
    main()
