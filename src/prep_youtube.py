"""유튜브 자막 정제 -> data/cleaned/youtube/youtube.jsonl   (run25~, 코퍼스 v5)

    .venv/bin/python -u src/prep_youtube.py --budget 200000000

입력: data/ai hub/121.*/TS_01.한국어말뭉치데이터_구어체_SL*.zip  (14개)
      그 안에서 data_institution == '유튜브' 만. 나머지(경기도뉴스포털 56%, 국어원,
      문체부)는 "구어체" 라벨이 붙어 있지만 실물은 보도자료·문어체다 (notes/22 감사).

────────────────────────────────────────────────────────────────
왜 이 데이터인가
────────────────────────────────────────────────────────────────
corpus_v4에 대화체가 0%다. 도서·위키·나무위키 어디에도 `안녕하세요 ~`, `ㅋㅋㅋ`,
`거든요?`, `(아빠)열심히 공부하면 돼` 같은 문체가 없다. 모델은 SFT에서 대화체를
처음 본다. 이 자막이 가진 재료 중 유일한 진짜 구어다 (약 3억자).

────────────────────────────────────────────────────────────────
정제 — 순서대로
────────────────────────────────────────────────────────────────
1. 증강 중복 제거 — 같은 data_file에 typeA/typeB/None 변형이 붙어 있다.
   원문(None)을 우선하고 없으면 첫 것. 실측 47%만 남는다.
2. 문장 분할 — 원문이 문서당 한 줄(중앙값 1,990자)이다. 마침표·물음표·느낌표와
   `요`·`다`·`죠` 뒤에서 자른다. 줄 구조가 생겨 버킷팅에도 유리하다.
3. 마스크 문장 제거 — <NAME>(1000자당 2.85개)·<ADDRESS>·<PHONE>·<EMAIL>·(이름).
   OO로 치환하면 모델이 OO를 배워 출력에 내보낸다(운영자 결정: 부정적).
   문장 단위로 버리면 84%가 남고 모델은 마스크의 존재를 모른다.
4. 손실 필터 — run22로 문서별 글자당 loss를 재서 상위 --drop-top(기본 15%)을 버린다.
   음성 인식이 깨진 문서(`메타를 비틀 어재:의[겜홀]입니다`)가 여기서 걸린다.
   감사에서 p90/중앙값 1.52로 꼬리가 무거웠다 — 깨끗한 소스는 1.1대.
5. 길이 필터 — 정제 후 --min-chars 미만은 버린다.
"""
import argparse
import collections
import glob
import json
import os
import re
import sys
import time
import unicodedata
import zipfile

SRC_GLOB = "data/ai hub/121.*/**/TS_01.한국어말뭉치데이터_구어체_SL*.zip"
DST = "data/cleaned/youtube/youtube.jsonl"

MASK = re.compile(r'<[A-Z_]{2,20}>|\((?:이름|비속어|반사회적용어|욕설|개인정보)\)')
SENT_SPLIT = re.compile(r'(?<=[.?!])\s+|(?<=[요다죠])\s+(?=[가-힣(])')
MULTI_SP = re.compile(r'[ \t]{2,}')


def clean_doc(text):
    text = unicodedata.normalize("NFC", text).replace('\r', '')
    sents = [s.strip() for s in SENT_SPLIT.split(text) if s.strip()]
    kept = [MULTI_SP.sub(' ', s) for s in sents if not MASK.search(s)]
    return "\n".join(kept), len(sents), len(kept)


def collect(rng_seed=0):
    """zip 14개를 훑어 유튜브 문서만 (증강 중복 제거)."""
    zs = sorted(glob.glob(SRC_GLOB, recursive=True))
    by_file = {}                     # data_file -> (우선순위, title, contents)
    n_seen = 0
    for zp in zs:
        z = zipfile.ZipFile(zp)
        for name in [x for x in z.namelist() if x.endswith('.json')]:
            d = json.loads(z.read(name).decode('utf-8-sig'))
            aug = (d.get('dataset_info') or {}).get('augmentation_type')
            pri = 0 if aug in (None, 'None') else 1          # 원문 우선
            for di in d.get('data_info', []):
                if di.get('data_institution') != '유튜브' or not di.get('contents'):
                    continue
                n_seen += 1
                key = di.get('data_file') or di.get('data_id')
                if key not in by_file or pri < by_file[key][0]:
                    by_file[key] = (pri, di.get('data_title', ''), di['contents'])
        print("  {} → 누적 고유 {:,} / 본 것 {:,}".format(os.path.basename(zp)[-8:-4], len(by_file), n_seen), flush=True)
    return [(t, c) for _, t, c in by_file.values()]


def loss_filter(docs, ckpt, drop_top, T=512):
    """run22로 문서별 글자당 loss. 상위 drop_top 비율을 버린다."""
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from bpe import BPE
    from model_v2 import GPTv2
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    tok = BPE([tuple(x) for x in ck['tokenizer']['merges']], list(ck['tokenizer']['vocab']))
    m = GPTv2(ck['cfg'], drop=0.0).to(dev); m.load_state_dict(ck['model']); m.eval()
    scores = []
    t0 = time.time()
    with torch.no_grad():
        for i, (_, text) in enumerate(docs):
            head = text[:T * 3]
            ids = tok.encode(head)[:T]
            if len(ids) < 32:
                scores.append(float('inf')); continue
            x = torch.tensor([ids], device=dev)
            lg, _ = m(x[:, :-1])
            l = F.cross_entropy(lg.view(-1, lg.size(-1)), x[:, 1:].reshape(-1)).item()
            scores.append(l * len(ids) / max(1, len(tok.decode(ids))))      # 글자당
            if (i + 1) % 2000 == 0:
                print("    손실 {:,}/{:,}  {:.1f}분".format(i + 1, len(docs), (time.time() - t0) / 60), flush=True)
            if dev == 'mps' and (i + 1) % 500 == 0:
                torch.mps.empty_cache()
    order = sorted(range(len(docs)), key=lambda i: scores[i])
    keep_n = int(len(docs) * (1 - drop_top))
    cut = scores[order[keep_n - 1]] if keep_n else float('inf')
    return [docs[i] for i in order[:keep_n]], cut, scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=DST)
    ap.add_argument('--ckpt', default='runs/22_260909_pre-trained-v4_22M/best.pt',
                    help='손실 필터용 기반 모델. 없으면 필터를 건너뛴다')
    ap.add_argument('--drop-top', type=float, default=0.15, help='손실 상위 이 비율을 버린다')
    ap.add_argument('--min-chars', type=int, default=300)
    ap.add_argument('--budget', type=int, default=0, help='목표 글자수. 0이면 전량')
    a = ap.parse_args()

    t0 = time.time()
    print("1/4 유튜브 문서 수집 (증강 중복 제거)...", flush=True)
    raw = collect()
    print("    고유 문서 {:,}편 · {:,}자 · {:.1f}분\n".format(
        len(raw), sum(len(c) for _, c in raw), (time.time() - t0) / 60), flush=True)

    print("2/4 문장 분할 · 마스크 문장 제거...", flush=True)
    docs, n_s, n_k = [], 0, 0
    for title, text in raw:
        cleaned, ns, nk = clean_doc(text)
        n_s += ns; n_k += nk
        if len(cleaned) >= a.min_chars:
            docs.append((title, cleaned))
    print("    문장 {:,} → {:,} 유지 ({:.0%}) · {:,}자 미만 제외 후 {:,}편 · {:,}자\n".format(
        n_s, n_k, n_k / max(1, n_s), a.min_chars, len(docs), sum(len(c) for _, c in docs)), flush=True)

    if a.ckpt and os.path.exists(a.ckpt) and a.drop_top > 0:
        print("3/4 손실 필터 (run22 · 상위 {:.0%} 제거)...".format(a.drop_top), flush=True)
        docs, cut, _ = loss_filter(docs, a.ckpt, a.drop_top)
        print("    글자당 loss 컷 {:.3f} · 남은 {:,}편 · {:,}자\n".format(
            cut, len(docs), sum(len(c) for _, c in docs)), flush=True)
    else:
        print("3/4 손실 필터 건너뜀\n")

    print("4/4 저장...", flush=True)
    import random
    random.Random(1337).shuffle(docs)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    n = chars = 0
    with open(a.out, 'w', encoding='utf-8') as f:
        for title, text in docs:
            if a.budget and chars >= a.budget:
                break
            f.write(json.dumps({"src": "youtube", "title": title, "text": text,
                                "n_chars": len(text)}, ensure_ascii=False) + "\n")
            n += 1; chars += len(text)
    print("\n" + "=" * 52)
    print("유튜브 {:,}편 / {:,}자 · 평균 {:,}자 · {:.1f}분".format(n, chars, chars // max(1, n), (time.time() - t0) / 60))
    print("-> {}".format(a.out))


if __name__ == '__main__':
    main()
