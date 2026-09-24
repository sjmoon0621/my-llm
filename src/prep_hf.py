"""Hugging Face 원천 정제 → data/cleaned/<이름>/<이름>.jsonl   (코퍼스 v6, notes/25 §4)

    .venv/bin/python -u src/prep_hf.py webtext        # eliceai/korean-webtext-edu, 점수 2 이상, 나무위키·위키 중복 제거
    .venv/bin/python -u src/prep_hf.py fwko           # eliceai/korean-fineweb-edu-demo (번역), 예산 20억자
    .venv/bin/python -u src/prep_hf.py fwen           # smollm-corpus fineweb-edu-dedup (영어), 예산 85억자
    .venv/bin/python -u src/prep_hf.py code           # common-pile/stackv2_edu_filtered Python, 점수 3 이상, 예산 14억자

원본은 data/raw/hf/ 아래 (다운로드 로그 data/raw/hf/download.log). 출력 형식은 다른 prep_*.py와 같다:
{"src", "title", "text", "n_chars"}.

예산은 **글자 수**다. 32k 토크나이저로 바꾸면 자/토큰이 달라지므로(v5에서 코드 1.70 → 32k에서 크게 오름) 여유 있게
뽑아 두고, 최종 비율은 코퍼스 조립(bpe_corpus.py) 때 맞춘다. 예산은 v5 자/토큰 × 목표 토큰 × 약 1.2.

webtext-edu 감사 결과 (data/measure/hf_audit.log): 설명과 달리 점수 1이 70%, 3 이상 9%. 2 이상만 쓴다.
나무위키 문단이 섞여 있다(각주 [1], 말투) → 나무위키 전량·한국어 위키의 줄 해시와 30% 이상 겹치는 문서를 버린다.
"""
import argparse
import glob
import gzip
import json
import os
import random
import re
import time
import unicodedata

import numpy as np

HF = 'data/raw/hf'
CTRL = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f​-‏  ﻿]')
MULTI_SP = re.compile(r'[ \t]{2,}')
MULTI_NL = re.compile(r'\n{3,}')


def clean(t):
    t = CTRL.sub('', unicodedata.normalize('NFC', t)).replace('\r\n', '\n').replace('\r', '\n')
    t = '\n'.join(MULTI_SP.sub(' ', l).rstrip() for l in t.split('\n'))
    return MULTI_NL.sub('\n\n', t).strip()


class Writer:
    def __init__(self, name, budget):
        os.makedirs('data/cleaned/' + name, exist_ok=True)
        self.path = 'data/cleaned/{0}/{0}.jsonl'.format(name)
        self.f = open(self.path, 'w', encoding='utf-8')
        self.name, self.budget, self.n, self.chars, self.t0 = name, budget, 0, 0, time.time()

    def full(self):
        return self.budget and self.chars >= self.budget

    def write(self, text, title=''):
        self.f.write(json.dumps({'src': self.name, 'title': title, 'text': text, 'n_chars': len(text)},
                                ensure_ascii=False) + '\n')
        self.n += 1; self.chars += len(text)
        if self.n % 50000 == 0:
            print('    {:,}편 · {:,}자 · {:.1f}분'.format(self.n, self.chars, (time.time() - self.t0) / 60), flush=True)

    def close(self, **extra):
        self.f.close()
        print('\n{} → {:,}편 · {:,}자 ({:.1f}억) · {:.1f}분 {}'.format(
            self.path, self.n, self.chars, self.chars / 1e8, (time.time() - self.t0) / 60,
            ' · '.join('{} {:,}'.format(k, v) for k, v in extra.items())), flush=True)


# ─────────────────────────────────────────── 중복 판정용 줄 해시 (나무위키 전량 + 한국어 위키)
def _key(line):
    return re.sub(r'\s+', '', line)


def line_hashes():
    """40자 이상 줄의 해시 정렬 배열. 파이썬 hash()는 프로세스마다 다르므로 한 실행 안에서만 쓴다."""
    import pyarrow.parquet as pq
    hs = []
    t0 = time.time()
    for b in pq.ParquetFile('data/raw/namuwiki/namuwiki_20210301_v3.parquet').iter_batches(batch_size=5000, columns=['text']):
        for t in b.column('text').to_pylist():
            for l in (t or '').split('\n'):
                k = _key(l)
                if len(k) >= 40:
                    hs.append(hash(k) & 0xFFFFFFFFFFFFFFFF)
    for l in open('data/cleaned/wiki_v5/wiki_ko.jsonl', encoding='utf-8'):
        for x in json.loads(l)['text'].split('\n'):
            k = _key(x)
            if len(k) >= 40:
                hs.append(hash(k) & 0xFFFFFFFFFFFFFFFF)
    a = np.unique(np.array(hs, dtype=np.uint64))
    print('  중복 판정용 줄 {:,}개 ({:.1f}분)'.format(len(a), (time.time() - t0) / 60), flush=True)
    return a


def overlap(text, H):
    ks = [hash(k) & 0xFFFFFFFFFFFFFFFF for k in (_key(l) for l in text.split('\n')) if len(k) >= 40]
    if not ks:
        return 0.0
    q = np.array(ks, dtype=np.uint64)
    i = np.searchsorted(H, q)
    i[i == len(H)] = 0
    return float((H[i] == q).mean())


# ─────────────────────────────────────────── 원천별
def webtext(a):
    import pyarrow as pa
    H = line_hashes()
    w = Writer('webtext_edu', a.budget)
    drop = dict(score=0, short=0, dup=0)
    for p in sorted(glob.glob(HF + '/korean-webtext-edu/data-*-of-00018.arrow')):
        with pa.memory_map(p) as src:
            tab = pa.ipc.open_stream(src).read_all()
        for t, s in zip(tab.column('text').to_pylist(), tab.column('score').to_pylist()):
            if int(s) < a.min_score:
                drop['score'] += 1; continue
            t = clean(t or '')
            if len(t) < a.min_chars:
                drop['short'] += 1; continue
            if overlap(t, H) >= 0.3:
                drop['dup'] += 1; continue
            w.write(t)
        print('  {} 끝'.format(os.path.basename(p)), flush=True)
    w.close(**{'탈락_점수': drop['score'], '탈락_짧음': drop['short'], '탈락_나무위키·위키중복': drop['dup']})


def parquet_texts(paths, rng):
    import pyarrow.parquet as pq
    for p in paths:
        f = pq.ParquetFile(p)
        groups = list(range(f.num_row_groups))
        rng.shuffle(groups)                                     # 조각 안에서도 앞쪽 치우침 없게
        for g in groups:
            for t in f.read_row_group(g, columns=['text']).column('text').to_pylist():
                yield t


def fwko(a):
    rng = random.Random(1337)
    w = Writer('fineweb_edu_ko', a.budget)
    short = 0
    for t in parquet_texts(sorted(glob.glob(HF + '/korean-fineweb-edu-demo/data/*.parquet')), rng):
        t = clean(t or '')
        if len(t) < a.min_chars:
            short += 1; continue
        w.write(t)
        if w.full():
            break
    w.close(탈락_짧음=short)


def fwen(a):
    rng = random.Random(1337)
    w = Writer('fineweb_edu_en', a.budget)
    short = 0
    for t in parquet_texts(sorted(glob.glob(HF + '/smollm-corpus/fineweb-edu-dedup/*.parquet')), rng):
        t = clean(t or '')
        if len(t) < a.min_chars:
            short += 1; continue
        w.write(t)
        if w.full():
            break
    w.close(탈락_짧음=short)


def code(a):
    w = Writer('code_python', a.budget)
    drop = dict(score=0, short=0, long=0)
    for p in sorted(glob.glob(HF + '/stackv2_edu_filtered/stack-edu-*.json.gz')):
        with gzip.open(p, 'rt', encoding='utf-8') as g:
            for line in g:
                d = json.loads(line)
                if int(d.get('int_score') or 0) < a.min_score:
                    drop['score'] += 1; continue
                t = unicodedata.normalize('NFC', d['text']).replace('\r\n', '\n')   # 코드는 공백을 건드리지 않는다
                if len(t) < 200:
                    drop['short'] += 1; continue
                if len(t) > 100_000:                                              # 데이터 덤프·생성 파일
                    drop['long'] += 1; continue
                w.write(t)
                if w.full():
                    break
        print('  {} 끝'.format(os.path.basename(p)), flush=True)
        if w.full():
            break
    w.close(**{'탈락_점수': drop['score'], '탈락_짧음': drop['short'], '탈락_너무김': drop['long']})


DEFAULTS = {  # (budget 글자, min_score, min_chars)
    'webtext': (0, 2, 300),
    'fwko': (2_000_000_000, 0, 300),
    'fwen': (8_500_000_000, 0, 300),
    'code': (1_400_000_000, 3, 200),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('which', choices=list(DEFAULTS))
    ap.add_argument('--budget', type=int)
    ap.add_argument('--min-score', type=int)
    ap.add_argument('--min-chars', type=int)
    a = ap.parse_args()
    b, s, c = DEFAULTS[a.which]
    a.budget = b if a.budget is None else a.budget
    a.min_score = s if a.min_score is None else a.min_score
    a.min_chars = c if a.min_chars is None else a.min_chars
    print('== {} · 예산 {:,}자 · 최소 점수 {} · 최소 {}자'.format(a.which, a.budget, a.min_score, a.min_chars), flush=True)
    {'webtext': webtext, 'fwko': fwko, 'fwen': fwen, 'code': code}[a.which](a)


if __name__ == '__main__':
    main()
