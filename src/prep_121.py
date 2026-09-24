"""AI Hub 121 문어체 원천 정제 → data/cleaned/aihub121/{encyclopedia,gov_news}.jsonl   (코퍼스 v6, notes/25 §4)

    .venv/bin/python -u src/prep_121.py

실측(src/measure_sources.py)으로 notes/22 수치가 약 10배 부풀려져 있었음을 확인했다 — 같은 원문(data_file)에
증강 변형 typeA/typeB가 여러 벌 붙어 있다. 여기서도 data_file 기준으로 한 벌만(원문 우선) 쓴다.

기관별로 두 파일에 나눈다 (조립할 때 반복 수를 따로 주려고):
  encyclopedia  한국민족문화대백과사전 · 국가문화유산포털                      좋음 → ×3
  gov_news      대한민국 정책브리핑 · 각 시도 보도자료 · 조선왕조실록(번역) · 위키독스   보도자료체 → ×1

쓰지 않는 것 (notes/25): 의회 회의록(<NAME> 범벅), 위키문헌(고어·한자), 유튜브(prep_youtube.py가 따로),
국어원 Q&A(prep_misc.py가 따로).
마스크(<NAME> 등)가 든 문장은 버린다 — prep_youtube.py와 같은 결정 (OO 치환은 모델이 OO를 배운다).
"""
import glob
import json
import os
import re
import time
import unicodedata
import zipfile

SRC = "data/ai hub/121.*/**/*S_01.한국어말뭉치데이터_*.zip"
GROUPS = {
    'encyclopedia': ['한국민족문화대백과사전', '국가문화유산포털'],
    'gov_news': ['대한민국 정책브리핑', '경기도뉴스포털', '전라남도', '대구광역시 뉴스룸', '제주특별자치도',
                 '인천광역시', '경상남도 보도자료', '문화체육관광부', '조선왕조실록', '위키독스'],
}
INST = {i: g for g, v in GROUPS.items() for i in v}
MASK = re.compile(r'<[A-Z_]{2,20}>|\((?:이름|비속어|반사회적용어|욕설|개인정보)\)')
SENT = re.compile(r'(?<=[.?!])\s+')
CTRL = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f​-‏  ﻿]')
MULTI_SP = re.compile(r'[ \t]{2,}')
MIN_CHARS = 200


def clean(t):
    t = CTRL.sub('', unicodedata.normalize('NFC', t)).replace('\r', '')
    out = []
    for para in t.split('\n'):
        para = MULTI_SP.sub(' ', para).strip()
        if not para:
            continue
        if MASK.search(para):                                   # 마스크가 든 문장만 뺀다
            para = ' '.join(s for s in SENT.split(para) if not MASK.search(s))
        if para:
            out.append(para)
    return '\n'.join(out)


def main():
    t0 = time.time()
    by_file = {}                                                # data_file → (우선순위, 기관, 제목, 본문)
    for zp in sorted(glob.glob(SRC, recursive=True)):
        with zipfile.ZipFile(zp) as z:
            for name in z.namelist():
                if not name.endswith('.json'):
                    continue
                d = json.loads(z.read(name).decode('utf-8-sig'))
                aug = (d.get('dataset_info') or {}).get('augmentation_type')
                pri = 0 if aug in (None, 'None') else 1
                for di in d.get('data_info', []):
                    inst = di.get('data_institution')
                    if inst not in INST or not di.get('contents'):
                        continue
                    key = di.get('data_file') or di.get('data_id')
                    if key not in by_file or pri < by_file[key][0]:
                        by_file[key] = (pri, inst, di.get('data_title', ''), di['contents'])
        print('  {} · 고유 {:,} · {:.1f}분'.format(os.path.basename(zp)[-8:], len(by_file), (time.time() - t0) / 60), flush=True)

    os.makedirs('data/cleaned/aihub121', exist_ok=True)
    fs = {g: open('data/cleaned/aihub121/{}.jsonl'.format(g), 'w', encoding='utf-8') for g in GROUPS}
    stat = {g: [0, 0] for g in GROUPS}
    short = 0
    for _, inst, title, text in by_file.values():
        text = clean(text)
        if len(text) < MIN_CHARS:
            short += 1
            continue
        g = INST[inst]
        fs[g].write(json.dumps({'src': 'aihub121', 'inst': inst, 'title': ' '.join(title.split()), 'text': text,
                                'n_chars': len(text)}, ensure_ascii=False) + '\n')
        stat[g][0] += 1; stat[g][1] += len(text)
    for f in fs.values():
        f.close()
    for g, (n, c) in stat.items():
        print('{:<13} {:,}편 · {:,}자 ({:.2f}억)'.format(g, n, c, c / 1e8))
    print('{}자 미만 탈락 {:,} · {:.1f}분'.format(MIN_CHARS, short, (time.time() - t0) / 60))


if __name__ == '__main__':
    main()
