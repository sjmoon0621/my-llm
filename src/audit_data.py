"""데이터 품질 감사 — 모든 소스를 같은 잣대로

    .venv/bin/python src/audit_data.py --ckpt runs/22_260909_pre-trained-v4_22M/best.pt

소스마다 표본 문서를 뽑아 아홉 가지를 잰다. 숫자 하나로 "좋다/나쁘다"를 말하려는 게
아니라, **어떤 종류의 잡음이 얼마나** 있는지를 소스별로 나란히 놓는 게 목적이다.

  문자      unk%(bpe_v4) · 이상 문자%(한글·라틴·숫자·문장부호·공백 밖) · 깨진 문자(U+FFFD)
  구조      줄 길이 중앙값 · 짧은 줄%(<20자, 목록·표 흔적) · 문장 종결%(다/요/./?/! 로 끝나는 줄)
  중복      문서 안 반복 줄% · 표본 안 근사 중복%(8-gram shingle Jaccard>0.5)
  잔재      <NAME>·URL·HTML 태그 (1000자당)
  모델      run22 손실의 문서별 분포 — 중앙값, p90, p90/중앙값.
            같은 장르에서 손실이 유난히 높은 문서가 잡음이다. 꼬리(p90/중앙값)가
            무거울수록 잡음 문서가 섞여 있다. 최악 문서 2개를 그대로 보여준다.

모델 손실은 **장르를 가로질러 비교하면 안 된다** — 문학은 원래 어렵고 영어는 원래
쉽다. 같은 소스 안에서 꼬리를 보는 용도다.
"""
import argparse
import collections
import glob
import json
import os
import random
import re
import statistics as st
import sys
import unicodedata as ud
import zipfile

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE                                            # noqa: E402
from model_v2 import GPTv2                                     # noqa: E402

DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'
OK_PUNCT = set(" \n\t.,!?~'\"()[]{}:;-–—·…%/+=*<>&@#$^_|\\`·‘’“”「」『』、。")
ENDS = re.compile(r'(다|요|죠|네|까|지|음|함|임|[.?!]|["\'”’])\s*$')
NOISE = {'name': re.compile(r'<NAME>'), 'url': re.compile(r'https?://\S+|www\.\S+'),
         'html': re.compile(r'<(?!NAME>)[a-zA-Z/][^>]{0,40}>')}   # <NAME>은 태그가 아니다


def char_class(c):
    o = ord(c)
    if 0xAC00 <= o <= 0xD7A3 or 0x3131 <= o <= 0x318E: return 'ko'
    if c.isascii() and (c.isalnum() or c in OK_PUNCT): return 'ascii'
    if c in OK_PUNCT: return 'punct'
    if c == '�': return 'broken'
    cat = ud.category(c)
    if cat.startswith('C'): return 'ctrl'
    return 'other'


def shingles(t, n=8):
    t = re.sub(r'\s+', ' ', t)
    return {t[i:i + n] for i in range(0, max(1, len(t) - n), 3)}


# ── 소스 로더: 각각 (텍스트 리스트)를 돌려준다 ────────────────────────────
def from_jsonl(path, n, rng, key='text', flt=None):
    rows = []
    for l in open(path, encoding='utf-8'):
        d = json.loads(l)
        if flt is None or flt(d):
            rows.append(d[key])
    return rng.sample(rows, min(n, len(rows)))


def from_121(n, rng, institution):
    zs = sorted(glob.glob("data/ai hub/121.*/**/TS_01.한국어말뭉치데이터_구어체_SL*.zip", recursive=True))
    out = []
    for zp in zs:
        z = zipfile.ZipFile(zp)
        names = [x for x in z.namelist() if x.endswith('.json')]
        for x in rng.sample(names, min(3, len(names))):
            for di in json.loads(z.read(x).decode('utf-8-sig'))['data_info']:
                if di.get('data_institution') == institution and di.get('contents'):
                    out.append(di['contents'])
    return rng.sample(out, min(n, len(out)))


def from_031(n, rng):
    zs = sorted(glob.glob("data/ai hub/031.*/**/TL*.zip", recursive=True))
    out = []
    for zp in zs:
        z = zipfile.ZipFile(zp)
        names = [x for x in z.namelist() if x.endswith('.json')]
        for x in rng.sample(names, min(400, len(names))):
            try:
                d = json.loads(z.read(x).decode('utf-8-sig'))
            except Exception:
                continue
            sents = [c['sentence'] for ne in d.get('named_entity', []) for c in ne.get('content', []) if c.get('sentence')]
            if sents:
                out.append("\n".join(sents))
    return rng.sample(out, min(n, len(out)))


def from_018(n, rng):
    zs = sorted(glob.glob("data/ai hub/018.*/**/*논문*.zip", recursive=True))
    out = []
    for zp in zs:
        z = zipfile.ZipFile(zp)
        for x in [x for x in z.namelist() if x.endswith('.json')]:
            d = json.loads(z.read(x).decode('utf-8-sig'))
            for blk in (d if isinstance(d, list) else [d]):
                for r in blk.get('data', []):
                    for s in r.get('summary_entire', []):
                        if s.get('orginal_text'):
                            out.append(s['orginal_text'])
            if len(out) > n * 5:
                break
    return rng.sample(out, min(n, len(out)))


def from_books_noise(n, rng):
    """029 원본에서 문장 noise_ratio 분포. 문학 KDC 810 하나만."""
    zp = sorted(glob.glob("data/ai hub/029.*/**/TL_810.zip", recursive=True))[0]
    z = zipfile.ZipFile(zp)
    names = [x for x in z.namelist() if x.endswith('.json') and 'TEXT' in x.upper()]
    nr, ex = [], []
    for x in rng.sample(names, min(20, len(names))):
        for p in json.loads(z.read(x).decode('utf-8-sig'))['paragraphs']:
            for s in p.get('sentences', []):
                v = s.get('noise_ratio')
                if v is not None:
                    nr.append(float(v))
                    if float(v) > 0.2 and len(ex) < 3:
                        ex.append((float(v), s['text']))
    return nr, ex


# ── 측정 ─────────────────────────────────────────────────────────────
def measure(texts, tok, unk_ids, model, T):
    n = len(texts); tot = sum(len(t) for t in texts)
    cls = collections.Counter(); noise = collections.Counter()
    lines_all = []; rep_lines = 0; n_lines = 0
    for t in texts:
        for c in t:
            cls[char_class(c)] += 1
        for k, p in NOISE.items():
            noise[k] += len(p.findall(t))
        ls = [l.strip() for l in t.split('\n') if l.strip()]
        lines_all += ls; n_lines += len(ls)
        rep_lines += len(ls) - len(set(ls))
    short = sum(1 for l in lines_all if len(l) < 20) / max(1, n_lines)
    ends = sum(1 for l in lines_all if ENDS.search(l)) / max(1, n_lines)
    med_line = st.median(len(l) for l in lines_all) if lines_all else 0

    # 근사 중복 (표본 안)
    sh = [shingles(t[:2000]) for t in texts]
    dup = 0
    for i in range(len(sh)):
        for j in range(i + 1, min(len(sh), i + 60)):          # 창 60개만 — O(n²) 방지
            a, b = sh[i], sh[j]
            if a and b and len(a & b) / len(a | b) > 0.5:
                dup += 1; break
    # unk
    ids_all = []
    for t in texts[:150]:
        ids_all += tok.encode(t[:3000])
    unk = sum(1 for i in ids_all if i in unk_ids) / max(1, len(ids_all))
    # 모델 손실 (문서별, 첫 T토큰)
    losses = []
    with torch.no_grad():
        for t in texts[:120]:
            ids = tok.encode(t[:T * 3])[:T]
            if len(ids) < 32:
                continue
            x = torch.tensor([ids], device=DEV)
            lg, _ = model(x[:, :-1])
            l = F.cross_entropy(lg.view(-1, lg.size(-1)), x[:, 1:].reshape(-1)).item()
            losses.append((l / (len(t[:T * 3]) / max(1, len(ids))), t))   # 글자당으로
    losses.sort(key=lambda x: x[0])
    L = [x[0] for x in losses]
    return dict(n=n, chars=tot,
                unk=unk * 100, other=cls['other'] / tot * 100, broken=cls['broken'], ctrl=cls['ctrl'],
                med_line=med_line, short=short * 100, ends=ends * 100,
                rep=rep_lines / max(1, n_lines) * 100, dup=dup / max(1, n) * 100,
                name=noise['name'] / tot * 1000, url=noise['url'] / tot * 1000, html=noise['html'] / tot * 1000,
                loss_med=st.median(L) if L else 0, loss_p90=L[int(len(L) * .9)] if L else 0,
                worst=losses[-2:] if losses else [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--seed', type=int, default=17)
    ap.add_argument('--show-worst', action='store_true')
    a = ap.parse_args()
    rng = random.Random(a.seed)

    ck = torch.load(a.ckpt, map_location=DEV, weights_only=False)
    tok = BPE([tuple(x) for x in ck['tokenizer']['merges']], list(ck['tokenizer']['vocab']))
    unk_ids = set(tok.unk_ids)
    model = GPTv2(ck['cfg'], drop=0.0).to(DEV); model.load_state_dict(ck['model']); model.eval()
    T = 512

    SRC = [
        ("도서 029 (현재)",   lambda: from_jsonl('data/cleaned/books/books.jsonl', a.n, rng)),
        ("나무위키",          lambda: from_jsonl('data/cleaned/namu/namu.jsonl', a.n, rng)),
        ("위키 ko",           lambda: from_jsonl('data/cleaned/wiki_v2/wiki.jsonl', a.n, rng, flt=lambda d: d.get('lang') == 'ko')),
        ("위키 en",           lambda: from_jsonl('data/cleaned/wiki_v2/wiki.jsonl', a.n, rng, flt=lambda d: d.get('lang') == 'en')),
        ("유튜브 자막 (121)", lambda: from_121(a.n, rng, '유튜브')),
        ("국어원 Q&A (121)",  lambda: from_121(a.n, rng, '문화체육관광부 국립국어원')),
        ("031 온라인 구어체", lambda: from_031(a.n, rng)),
        ("018 논문",          lambda: from_018(a.n, rng)),
    ]
    R = {}
    for name, fn in SRC:
        try:
            texts = fn()
        except Exception as e:
            print("  [{}] 로드 실패: {}".format(name, e)); continue
        if not texts:
            print("  [{}] 표본 없음".format(name)); continue
        R[name] = measure(texts, tok, unk_ids, model, T)
        print("  {} · {}편".format(name, len(texts)), flush=True)

    def row(label, key, fmt, note=""):
        print("{:<16}".format(label) + "".join(fmt.format(R[n][key]).rjust(11) for n in R) + ("   " + note if note else ""))
    print("\n" + "=" * (16 + 11 * len(R)))
    print("{:<16}".format("") + "".join(n[:10].rjust(11) for n in R))
    print("-" * (16 + 11 * len(R)))
    row("문서 수", 'n', "{}")
    row("표본 글자", 'chars', "{:,}")
    print("─ 문자")
    row("unk %", 'unk', "{:.3f}", "bpe_v4 기준")
    row("이상 문자 %", 'other', "{:.3f}", "이모지·특수기호·외국 문자")
    row("깨진 문자", 'broken', "{}", "U+FFFD")
    row("제어 문자", 'ctrl', "{}")
    print("─ 구조")
    row("줄 길이 중앙값", 'med_line', "{:.0f}")
    row("짧은 줄 %", 'short', "{:.1f}", "<20자 — 목록·표 흔적")
    row("문장 종결 %", 'ends', "{:.1f}", "다/요/./?/! 로 끝나는 줄")
    print("─ 중복")
    row("문서 내 반복줄 %", 'rep', "{:.1f}")
    row("근사 중복 %", 'dup', "{:.1f}", "표본 안, shingle Jaccard>0.5")
    print("─ 잔재 (1000자당)")
    row("<NAME>", 'name', "{:.2f}")
    row("URL", 'url', "{:.2f}")
    row("HTML 태그", 'html', "{:.2f}")
    print("─ run22 글자당 손실 (같은 소스 안 꼬리만 의미 있음)")
    row("중앙값", 'loss_med', "{:.3f}")
    row("p90", 'loss_p90', "{:.3f}")
    print("{:<16}".format("p90/중앙값") + "".join("{:.2f}".format(R[n]['loss_p90'] / max(1e-9, R[n]['loss_med'])).rjust(11) for n in R) + "   1.3↑이면 잡음 문서 섞임")
    print("=" * (16 + 11 * len(R)))

    if a.show_worst:
        print("\n=== 소스별 최악 문서 (run22 손실 상위) ===")
        for n in R:
            print("\n[{}]".format(n))
            for l, t in R[n]['worst']:
                print("  ({:.3f}) {}".format(l, t[:220].replace('\n', ' ⏎ ')))

    nr, ex = from_books_noise(a.n, rng)
    if nr:
        nr.sort()
        print("\n=== 029 도서 문장 noise_ratio (KDC 810, 문장 {:,}개) ===".format(len(nr)))
        print("  중앙값 {:.3f} · p90 {:.3f} · p99 {:.3f} · >0.1 인 문장 {:.1%} · >0.3 {:.1%}".format(
            st.median(nr), nr[int(len(nr) * .9)], nr[int(len(nr) * .99)],
            sum(1 for x in nr if x > 0.1) / len(nr), sum(1 for x in nr if x > 0.3) / len(nr)))
        for v, t in ex:
            print("  [{:.2f}] {}".format(v, t[:120]))


if __name__ == '__main__':
    main()
