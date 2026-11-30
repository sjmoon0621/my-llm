"""이미지 PDF 시험지 OCR — macOS Vision (11-18 주인님: tesseract 말고 맥 기본 OCR, 한국어 ko-KR)

    swiftc -O src/sft/ocr/ocr_lines.swift -o /tmp/ocr_lines        # 한 번 (textbook 레인 스크립트 사본)
    .venv/bin/python -u src/sft/ocr_exam_raw.py [--only leet/2015]   # --only: 경로에 이 글자가 든 PDF만 (시범)

data/exam_raw/manifest.jsonl에서 pdftotext 한글 3천 자 미만인 PDF만 골라
pdftoppm(300dpi 회색) → Vision 줄 단위 글자·위치 → 2단 편집이면 왼쪽 단 위→아래, 다음 오른쪽 단 순서로 이어
같은 이름 .ocr.txt에 쓴다(쪽 사이 \\f). 쪽 폭 가운데를 가로지르는 줄(제목·머리글)은 그 쪽 맨 앞에 둔다.
make_exam_sft.py raw가 .ocr.txt가 있으면 그것을 쓴다. 이미 있는 .ocr.txt는 건너뛴다(이어 하기).
"""
import argparse
import glob
import json
import os
import re
import subprocess
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, 'data/exam_raw')
BIN = '/tmp/ocr_lines'


def page_text(p):
    w, mid = p['w'], p['w'] / 2
    span, left, right = [], [], []
    for l in p['lines']:
        (span if l['x0'] < mid - w * .03 and l['x1'] > mid + w * .03 else left if l['x1'] <= mid + w * .03 else right).append(l)
    two = len(left) > 5 and len(right) > 5
    if not two:
        return '\n'.join(l['t'] for l in sorted(p['lines'], key=lambda l: (round(l['y0'] / 15), l['x0'])))
    key = lambda l: (l['y0'], l['x0'])
    return '\n'.join(l['t'] for l in sorted(span, key=key) + sorted(left, key=key) + sorted(right, key=key))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='')
    a = ap.parse_args()
    if not os.path.exists(BIN):
        subprocess.run(['swiftc', '-O', os.path.join(ROOT, 'src/sft/ocr/ocr_lines.swift'), '-o', BIN], check=True)
    todo = []
    for l in open(os.path.join(RAW, 'manifest.jsonl'), encoding='utf-8'):
        m = json.loads(l) if l.strip() else {}
        pdf = m.get('pdf')
        if not pdf:
            continue
        pdf = pdf if os.path.isabs(pdf) else os.path.join(RAW, pdf)
        out = os.path.splitext(pdf)[0] + '.ocr.txt'
        if not os.path.exists(pdf) or os.path.exists(out) or a.only not in pdf:
            continue
        txt = subprocess.run(['pdftotext', pdf, '-'], capture_output=True, text=True).stdout
        if len(re.findall(r'[가-힣]', txt)) < 3000:
            todo.append((pdf, out))
    print('OCR 대상 {}개 (Vision)'.format(len(todo)), flush=True)
    t0 = time.time()
    for i, (pdf, out) in enumerate(todo, 1):
        with tempfile.TemporaryDirectory() as d:
            subprocess.run(['pdftoppm', '-r', '300', '-gray', '-png', pdf, os.path.join(d, 'p')], check=True)
            pngs = sorted(glob.glob(os.path.join(d, 'p-*.png')))
            r = subprocess.run([BIN] + pngs, capture_output=True, text=True, check=True)
            pages = [page_text(json.loads(x)) for x in r.stdout.splitlines() if x.strip()]
        text = '\f'.join(pages)
        open(out + '.tmp', 'w', encoding='utf-8').write(text)
        os.replace(out + '.tmp', out)
        print('OCR {}/{} · {} · {}쪽 · 한글 {:,}자 · {:.0f}분'.format(
            i, len(todo), os.path.relpath(pdf, RAW), len(pages), len(re.findall(r'[가-힣]', text)),
            (time.time() - t0) / 60), flush=True)
    print('OCR_DONE {}개'.format(len(todo)), flush=True)


if __name__ == '__main__':
    main()
