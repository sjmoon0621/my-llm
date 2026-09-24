"""원천 데이터 실측 — 글자 수 · 문서 수 · 자/토큰 (코퍼스 v6 계획용, 읽기만 한다)

    .venv/bin/python -u src/measure_sources.py            # 전부 (1시간 안팎)
    .venv/bin/python -u src/measure_sources.py --only 121

출력: data/measure/sources.json (+ 표준출력 요약)

세는 기준 — 각 prep_*.py가 실제로 쓰는 필드와 같은 것:
  029 도서   paragraphs[].sentences[].text, 20자 미만 문단 제외, KDC별 · 참고문헌 음차 문단 따로 셈
  121        data_info[].contents, **data_file 기준 중복 제거**(증강 변형 typeA/B가 원문과 같은 파일을 가리킨다),
             기관(data_institution)별 · 마스크(<NAME> 등) 1000자당 개수
  018        data[].summary_entire[].orginal_text, 문서 종류(논문/특허)별, 본문 중복 제거
  나무위키   parquet text 전량 (정제 전)
자/토큰은 원천별 표본 2MB를 bpe_v5로 인코딩해 잰다.
"""
import argparse
import ast
import collections
import glob
import json
import os
import random
import re
import sys
import time
import unicodedata
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE                                            # noqa: E402

OUT = 'data/measure/sources.json'
MASK = re.compile(r'<[A-Z_]{2,20}>|\((?:이름|비속어|반사회적용어|욕설|개인정보)\)')
REF = re.compile(r'(?:[가-힣]{1,6}\s*\(\d{4}\)|et al|ibid|pp\.\s*\d)')
SAMPLE = 2_000_000
rng = random.Random(0)


class Acc:
    """원천 하나의 누계 + 자/토큰 표본 (저수지 표본 — 앞쪽 파일에 치우치지 않게)."""
    def __init__(self):
        self.chars = self.docs = self.masks = self.refs = 0
        self.sample, self.seen, self.slen = [], 0, 0

    def add(self, t, masks=0):
        self.chars += len(t); self.docs += 1; self.masks += masks
        self.seen += 1
        if self.slen < SAMPLE:                   # 누적 길이로 — 매번 합산하면 짧은 문단 수백만 개에서 O(n²)
            self.sample.append(t[:5000]); self.slen += len(self.sample[-1])
        elif rng.random() < 50 / self.seen:
            self.sample[rng.randrange(len(self.sample))] = t[:5000]

    def summary(self, tok):
        text = '\n'.join(self.sample)
        cpt = len(text) / max(1, len(tok.encode(text))) if text else 0
        return dict(chars=self.chars, docs=self.docs, chars_per_token=round(cpt, 3),
                    tokens_est=int(self.chars / cpt) if cpt else 0,
                    mask_per_1k=round(self.masks / max(1, self.chars) * 1000, 3), refs=self.refs)


def norm(t):
    return unicodedata.normalize('NFC', t).replace('\r', '')


def m029(acc):
    zs = sorted(glob.glob('data/ai hub/029.*/**/*.zip', recursive=True))
    t0 = time.time()
    for i, zp in enumerate(zs):
        kdc = os.path.basename(zp).split('_')[-1].split('.')[0]
        split = 'VL' if os.path.basename(zp).startswith('VL') else 'TL'
        a = acc['029/{}/{}'.format(split, kdc)]
        with zipfile.ZipFile(zp) as z:
            for name in z.namelist():
                if 'TEXT' not in name.upper() or not name.endswith('.json'):   # *_INFO.json은 통계 파일
                    continue
                for p in json.loads(z.read(name).decode('utf-8-sig'))['paragraphs']:
                    t = norm('\n'.join(s['text'] for s in p['sentences'])).strip()
                    if len(t) < 20:
                        continue
                    a.add(t)
                    if len(REF.findall(t)) >= 3:
                        a.refs += 1
        print('  029 {}/{} {} · {:.1f}분'.format(i + 1, len(zs), os.path.basename(zp), (time.time() - t0) / 60), flush=True)


def m121(acc):
    zs = sorted(glob.glob('data/ai hub/121.*/**/*S_01.한국어말뭉치데이터_*.zip', recursive=True))
    seen = {}
    t0 = time.time()
    for i, zp in enumerate(zs):
        with zipfile.ZipFile(zp) as z:
            for name in z.namelist():
                if not name.endswith('.json'):
                    continue
                d = json.loads(z.read(name).decode('utf-8-sig'))
                for di in d.get('data_info', []):
                    c = di.get('contents')
                    if not c:
                        continue
                    key = di.get('data_file') or di.get('data_id')
                    if key in seen:
                        continue
                    seen[key] = 1
                    try:
                        cat = ast.literal_eval(di.get('data_category') or '{}').get('main', '?')
                    except (ValueError, SyntaxError):
                        cat = '?'
                    c = norm(c)
                    acc['121/{}/{}'.format(cat, di.get('data_institution', '?'))].add(c, len(MASK.findall(c)))
        print('  121 {}/{} {} · 고유 {:,} · {:.1f}분'.format(i + 1, len(zs), os.path.basename(zp)[-8:], len(seen), (time.time() - t0) / 60), flush=True)


def m018(acc):
    seen = set()
    for zp in sorted(glob.glob('data/ai hub/018.*/**/*.zip', recursive=True)):
        with zipfile.ZipFile(zp) as z:
            for name in z.namelist():
                if not name.endswith('.json'):
                    continue
                d = json.loads(z.read(name).decode('utf-8-sig'))
                for blk in (d if isinstance(d, list) else [d]):
                    for r in blk.get('data', []):
                        se = r.get('summary_entire', [])
                        if isinstance(se, str):
                            se = ast.literal_eval(se)
                        for s in se:
                            t = norm(s.get('orginal_text', '')).strip()
                            if len(t) >= 200 and t not in seen:
                                seen.add(t)
                                acc['018/{}'.format(r.get('doc_type', '?'))].add(t)
        print('  018 {} · {:.0f}자 누계'.format(os.path.basename(zp), sum(a.chars for k, a in acc.items() if k.startswith('018'))), flush=True)


def mnamu(acc):
    import pyarrow.parquet as pq
    a = acc['namu/전량']
    for b in pq.ParquetFile('data/raw/namuwiki/namuwiki_20210301_v3.parquet').iter_batches(batch_size=5000, columns=['text']):
        for t in b.column('text').to_pylist():
            if t:
                a.add(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', nargs='*', default=['018', 'namu', '121', '029'])
    a = ap.parse_args()
    tok = BPE.load('data/tokenizer/bpe_v5.json')
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for src in a.only:
        acc = collections.defaultdict(Acc)
        t0 = time.time()
        print('== {}'.format(src), flush=True)
        {'029': m029, '121': m121, '018': m018, 'namu': mnamu}[src](acc)
        for k, v in sorted(acc.items()):
            res[k] = v.summary(tok)
        json.dump(res, open(OUT, 'w'), ensure_ascii=False, indent=1)
        print('   {} 끝 · {:.1f}분'.format(src, (time.time() - t0) / 60), flush=True)
    print('\n{:<42} {:>14} {:>9} {:>6} {:>14} {:>7}'.format('원천', '글자', '문서', '자/토큰', '토큰(추정)', 'mask/1k'))
    for k, v in sorted(res.items()):
        print('{:<42} {:>14,} {:>9,} {:>6} {:>14,} {:>7}'.format(k[:42], v['chars'], v['docs'], v['chars_per_token'], v['tokens_est'], v['mask_per_1k']))


if __name__ == '__main__':
    main()
