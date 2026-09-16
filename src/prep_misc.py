"""소량 소스 정제 — 018 논문 초록 · 121 국어원 문법 Q&A   (코퍼스 v5)

    .venv/bin/python -u src/prep_misc.py

출력: data/cleaned/papers/papers.jsonl     (018 논문, orginal_text 초록)
      data/cleaned/korean_qa/korean_qa.jsonl (121 국립국어원 질의응답)

둘 다 감사(audit_data.py)에서 깨끗했다 — 논문 문장 종결 100%·손실 꼬리 1.17,
국어원 꼬리 1.15. 코퍼스 v5에서 각 2%·1%. 학술 문체와 문법 설명이라는 새 장르를
소량 넣는 게 목적이지 양을 채우려는 게 아니다.
"""
import argparse
import glob
import json
import os
import random
import re
import unicodedata
import zipfile

MULTI_SP = re.compile(r'[ \t]{2,}')


def norm(t):
    t = unicodedata.normalize("NFC", t).replace('\r', '')
    return MULTI_SP.sub(' ', t).strip()


def papers(out, budget, min_chars):
    zs = sorted(glob.glob("data/ai hub/018.*/**/*논문*.zip", recursive=True))
    docs, seen = [], set()
    for zp in zs:
        z = zipfile.ZipFile(zp)
        for x in [x for x in z.namelist() if x.endswith('.json')]:
            d = json.loads(z.read(x).decode('utf-8-sig'))
            for blk in (d if isinstance(d, list) else [d]):
                for r in blk.get('data', []):
                    for s in r.get('summary_entire', []):
                        t = norm(s.get('orginal_text', ''))
                        if len(t) >= min_chars and t not in seen:
                            seen.add(t)
                            docs.append({"src": "paper", "title": r.get('title', ''),
                                         "field": r.get('ipc', ''), "text": t, "n_chars": len(t)})
    random.Random(1337).shuffle(docs)
    return write(out, docs, budget)


def korean_qa(out, budget, min_chars):
    zs = sorted(glob.glob("data/ai hub/121.*/**/TS_01.한국어말뭉치데이터_구어체_SL*.zip", recursive=True))
    docs, seen = [], set()
    for zp in zs:
        z = zipfile.ZipFile(zp)
        for x in [x for x in z.namelist() if x.endswith('.json')]:
            for di in json.loads(z.read(x).decode('utf-8-sig'))['data_info']:
                if di.get('data_institution') != '문화체육관광부 국립국어원':
                    continue
                t = norm(di.get('contents', ''))
                # "[답변]" 앞뒤로 줄을 나눠 Q/A 구조를 살린다
                t = re.sub(r'\s*\[답변\]\s*', '\n\n[답변] ', t)
                if len(t) >= min_chars and t not in seen and '<' not in t:
                    seen.add(t)
                    docs.append({"src": "korean_qa", "title": di.get('data_title', ''),
                                 "text": t, "n_chars": len(t)})
    random.Random(1337).shuffle(docs)
    return write(out, docs, budget)


def write(out, docs, budget):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    n = chars = 0
    with open(out, 'w', encoding='utf-8') as f:
        for d in docs:
            if budget and chars >= budget:
                break
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
            n += 1; chars += d['n_chars']
    print("  {} · {:,}편 / {:,}자 (후보 {:,}편)".format(out, n, chars, len(docs)))
    return n, chars


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--papers-budget', type=int, default=70_000_000)
    ap.add_argument('--qa-budget', type=int, default=0, help='0이면 전량')
    a = ap.parse_args()
    print("018 논문...", flush=True)
    papers('data/cleaned/papers/papers.jsonl', a.papers_budget, 200)
    print("121 국어원 Q&A...", flush=True)
    korean_qa('data/cleaned/korean_qa/korean_qa.jsonl', a.qa_budget, 100)


if __name__ == '__main__':
    main()
