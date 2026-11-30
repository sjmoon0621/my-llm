"""75M 임베딩 대조학습용 (질문, 문서) 쌍을 만든다 (notes/30 §4).

    .venv/bin/python src/make_embed_pairs.py
    .venv/bin/python src/make_embed_pairs.py --wiki 200000
    .venv/bin/python src/make_embed_pairs.py --haiku     # + Haiku 예상 질문 → pairs_train_haiku.jsonl
    .venv/bin/python src/make_embed_pairs.py --haiku --stub data/wikisum/stub/sum_all.jsonl --stub-doc raw      # A
    .venv/bin/python src/make_embed_pairs.py --haiku --stub data/wikisum/stub/sum_all.jsonl --stub-doc rewrite  # B

출력 data/embed75/pairs_train.jsonl, pairs_val.jsonl — 한 줄에 {"q", "d", "title", "src"}.
  src="rag"  : data/sft/rag_sft.jsonl의 (q, passage). 사람 말투 질문.
  src="haiku": --haiku일 때. data/wikisum/haiku/part_*/sum.jsonl의 예상 질문(qa[].q) ↔ 그 문서의 임베딩 입력(요약).
               긴 문서 10만 편에 문서당 약 4개. 평가 질문과 글자까지 같은 질문은 버린다.
               출력은 pairs_train_haiku.jsonl (기존 pairs_train.jsonl은 그대로). 같은 seed라 rag·wiki·val은 기존과 같다.
  src="stub" : --stub일 때. 토막글 시범(notes/30 §11)의 질문 ↔ 토막글 원문(raw) 또는 Haiku가 다시 쓴 본문(rewrite).
               같은 폴더의 ids_train.json에 있는 문서만 쓴다(평가 색인 토막글은 빼고). 출력 pairs_train_stub_<raw|rewrite>.jsonl.
               두 파일은 토막글 문서 텍스트만 다르고 순서까지 같다.
  --title-filter: haiku·stub 질문 중 제목(괄호 뺀) 글자 2-gram이 하나도 없는 것을 버린다 (출력 이름 끝에 _tf).
               "후임은 누가 됐어?"처럼 대상이 빠진 질문은 정답 문서가 하나로 정해지지 않아 잡음이다. Haiku 질문의 약 55% (notes/30 §11).
  src="wiki" : data/wikisum/embed_input.jsonl의 (제목, 요약/본문 앞부분). 제목을 질문 자리에 둔다 (E5의 제목-본문 쌍).
wiki 본문이 제목으로 시작하면 첫 어절(제목+조사)을 지운다. 안 지우면 "제목 글자가 본문 첫머리에 있나"만으로
맞히는 쉬운 문제가 돼, 시범에서 학습 손실은 내려가는데 질문 검색 정확도는 25스텝 뒤 떨어졌다 (notes/30 §7).
평가셋(wiki_gold_eval_v2)의 gold 문서는 어느 쪽에도 넣지 않는다 — 넣으면 평가가 학습 데이터를 다시 보는 셈이다.
rag 쌍의 2%를 val로 떼어 학습 중 in-batch 정확도를 본다.
"""
import argparse
import glob
import json
import re
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOC_CHARS = 800


def has_title(q, title):
    base = re.sub(r'\s*\(.*?\)', '', title).replace(' ', '')
    qs = q.replace(' ', '')
    if len(base) < 2:
        return base in qs
    return any(base[i:i + 2] in qs for i in range(len(base) - 1))


def strip_title(title, text):
    base = title.split(' (')[0]
    if not text.startswith(base):
        return text
    start = len(base)
    if text[start:start + 1] == '(':
        close = text.find(')', start)
        start = close + 1 if close > 0 else start
    cut = text.find(' ', start)
    return text[cut + 1:] if cut > 0 else text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wiki', type=int, default=200000, help='위키 제목-본문 쌍 수 (무작위 추출)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--haiku', action='store_true', help='Haiku 예상 질문 쌍을 더해 pairs_train_haiku.jsonl로 쓴다')
    ap.add_argument('--stub', help='토막글 시범 결과 jsonl (data/wikisum/stub/sum_all.jsonl)')
    ap.add_argument('--name', help='학습 쌍 파일 이름(data/embed75/ 안). 주면 pairs_val.jsonl은 쓰지 않는다')
    ap.add_argument('--title-filter', action='store_true', help='제목 글자가 없는 haiku·stub 질문을 버린다')
    ap.add_argument('--stub-doc', choices=('raw', 'rewrite'), default='raw', help='토막글 질문의 문서: 원문 또는 다시 쓴 본문')
    a = ap.parse_args()
    rng = random.Random(a.seed)

    gold, eval_q = set(), set()
    with open(os.path.join(ROOT, 'data/sft/wiki_gold_eval_v2.jsonl'), encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            gold.update(r['gold'])
            eval_q.add(r['q'].strip())

    rag, skipped = [], 0
    with open(os.path.join(ROOT, 'data/sft/rag_sft.jsonl'), encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if r['title'] in gold:
                skipped += 1
                continue
            rag.append(dict(q=r['q'], d=r['passage'][:DOC_CHARS], title=r['title'], src='rag'))
    rng.shuffle(rag)
    n_val = max(1, len(rag) // 50)
    val, rag = rag[:n_val], rag[n_val:]

    wiki = []
    with open(os.path.join(ROOT, 'data/wikisum/embed_input.jsonl'), encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if r['title'] in gold or not r['text'].strip():
                continue
            wiki.append((r['title'], r['text']))
    text_of = dict(wiki)
    wiki = rng.sample(wiki, min(a.wiki, len(wiki)))
    wiki = [dict(q=t, d=strip_title(t, x)[:DOC_CHARS], title=t, src='wiki') for t, x in wiki]

    train = rag + wiki
    rng.shuffle(train)

    haiku, dup, n_tf = [], 0, 0
    if a.haiku:
        for path in sorted(glob.glob(os.path.join(ROOT, 'data/wikisum/haiku/part_*/sum.jsonl'))):
            with open(path, encoding='utf-8') as f:
                for line in f:
                    r = json.loads(line)
                    if r['title'] not in text_of:
                        continue
                    d = strip_title(r['title'], text_of[r['title']])[:DOC_CHARS]
                    for qa in r.get('qa') or []:
                        if a.title_filter and not has_title(qa['q'], r['title']):
                            n_tf += 1
                            continue
                        if qa['q'].strip() in eval_q:
                            dup += 1
                            continue
                        haiku.append(dict(q=qa['q'], d=d, title=r['title'], src='haiku'))
        train = train + haiku
    stub = []
    if a.stub:
        keep = set(json.load(open(os.path.join(ROOT, os.path.dirname(a.stub), 'ids_train.json'))))
        with open(os.path.join(ROOT, a.stub), encoding='utf-8') as f:
            for line in f:
                r = json.loads(line)
                if r['id'] not in keep or r['title'] in gold or r['title'] not in text_of:
                    continue
                d = strip_title(r['title'], r['summary'] if a.stub_doc == 'rewrite' else text_of[r['title']])[:DOC_CHARS]
                for qa in r['qa']:
                    if a.title_filter and not has_title(qa['q'], r['title']):
                        n_tf += 1
                        continue
                    if qa['q'].strip() in eval_q:
                        dup += 1
                        continue
                    stub.append(dict(q=qa['q'], d=d, title=r['title'], src='stub'))
        train = train + stub
    if a.haiku or a.stub:
        random.Random(a.seed + 1).shuffle(train)
    out = os.path.join(ROOT, 'data/embed75')
    os.makedirs(out, exist_ok=True)
    name = ('pairs_train_stub_{}.jsonl'.format(a.stub_doc) if a.stub else
            'pairs_train_haiku.jsonl' if a.haiku else 'pairs_train.jsonl')
    if a.title_filter:
        name = name.replace('.jsonl', '_tf.jsonl')
    outs = ((name, train), ('pairs_val.jsonl', val))
    if a.name:                                   # 새 이름으로만 쓴다 — 기존 학습 파일·val을 덮어쓰지 않게 (11-15)
        name = a.name
        outs = ((name, train),)
    for fname, rows in outs:
        with open(os.path.join(out, fname), 'w', encoding='utf-8') as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('gold 문서 {}편 제외 · rag {}쌍 (gold와 겹쳐 뺀 것 {}) · wiki {}쌍 · val {}쌍'.format(
        len(gold), len(rag), skipped, len(wiki), len(val)))
    if a.haiku:
        print('haiku {}쌍 추가 (평가 질문과 같아 버린 것 {})'.format(len(haiku), dup))
    if a.stub:
        print('stub {}쌍 추가 ({}) → {}'.format(len(stub), a.stub_doc, name))
    if a.title_filter:
        print('제목 없는 질문 {}개 버림'.format(n_tf))


if __name__ == '__main__':
    main()
