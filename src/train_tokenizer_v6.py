"""토크나이저 v6 — 32k와 48k를 한 번에 학습해 비교   (400M, notes/25 §1)

    .venv/bin/python -u src/train_tokenizer_v6.py                 # 표본 1.2억자, 49,152까지 학습 (1~3시간)
    .venv/bin/python -u src/train_tokenizer_v6.py --sample 20000000 --max-vocab 8192   # 빠른 확인

한 번만 학습하는 이유: BPE는 가장 잦은 쌍부터 병합을 쌓으므로 **49,152까지 학습한 병합 목록의 앞 N개는
N으로 따로 학습한 결과와 같다.** 그래서 한 번 학습하고 32,768 / 49,152 두 지점에서 잘라 비교한다.

표본은 **계획한 학습 스트림 비율**대로 뽑는다 (notes/25 §4, 반복 포함). 문서를 무작위로 뽑으면 글자 기준으로
영어가 43%가 되어 영어 병합이 과하게 잡힌다. 원천별 표본 글자 = 토큰 비중 × 대략의 자/토큰(v5 실측, 코드는
v5가 코드 병합이 없어 1.70이라 새 토크나이저 예상치 3.0).

특수 토큰은 병합 뒤 **맨 끝**에 예약한다 (SFT가 쓰던 자리와 같은 규칙, encode()는 만들지 않는다):
    <|user|> <|assistant|> <|system|> <|tool|> <|result|> <|end|> <|think|>
어휘 크기(32,768 / 49,152)에 이 7개가 포함된다.
바이트 폴백 · 숫자 병합 금지는 v5와 같다.

출력: data/tokenizer/bpe_v6_32k.json, bpe_v6_48k.json, data/tokenizer/v6_compare.json
"""
import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE, BYTE_TOK                                  # noqa: E402

SPECIAL = ['<|user|>', '<|assistant|>', '<|system|>', '<|tool|>', '<|result|>', '<|end|>', '<|think|>']
C = 'data/cleaned/'
# (이름, 파일들, 학습 스트림 토큰 비중 %, 예상 자/토큰)
SOURCES = [
    ('도서',      [C + 'books_v6/books.jsonl'], 33, 2.0),
    ('번역edu',   [C + 'fineweb_edu_ko/fineweb_edu_ko.jsonl'], 10, 2.1),
    ('나무위키',  [C + 'namu_v6/namu.jsonl'], 10, 1.9),
    ('위키·백과', [C + 'wiki_v5/wiki_ko.jsonl', C + 'aihub121/encyclopedia.jsonl', C + 'papers/papers.jsonl',
                  C + 'youtube/youtube.jsonl', C + 'korean_qa/korean_qa.jsonl'], 9, 1.9),
    ('webtext',   [C + 'webtext_edu/webtext_edu.jsonl'], 4, 2.0),
    ('정책·보도', [C + 'aihub121/gov_news.jsonl'], 2, 1.8),
    ('영어',      [C + 'fineweb_edu_en/fineweb_edu_en.jsonl'], 27, 3.5),
    ('코드',      [C + 'code_python/code_python.jsonl'], 5, 3.0),
]
DOC_CAP = 20_000           # 표본에서 한 문서당 최대 글자 — 도서 한 권(수십만 자)이 표본을 독차지하지 않게


def sample_source(paths, want, rng, probe_n=200):
    """파일들에서 문서를 무작위 순서로 훑어 want자까지. 표본에 안 쓴 문서 probe_n개는 압축률 측정용."""
    lines = []
    for p in paths:
        with open(p, encoding='utf-8') as f:
            lines += [(p, i) for i, _ in enumerate(f)]
    rng.shuffle(lines)
    pick, probe, got = {}, {}, 0
    for p, i in lines:
        if got < want:
            pick.setdefault(p, set()).add(i)
            got += 1                                           # 길이는 읽을 때 센다 — 여기선 자리만 잡는다
        elif sum(len(v) for v in probe.values()) < probe_n:
            probe.setdefault(p, set()).add(i)
        else:
            break
    return pick, probe


def read(paths_idx, cap=None, budget=None):
    out, got = [], 0
    for p, idx in paths_idx.items():
        with open(p, encoding='utf-8') as f:
            for i, line in enumerate(f):
                if i in idx:
                    t = json.loads(line)['text']
                    t = t[:cap] if cap else t
                    out.append(t); got += len(t)
                    if budget and got >= budget:
                        return out
    return out


def truncate(tok, vocab_size):
    """병합 목록 앞부분만 남기고 특수 토큰을 끝에 붙인다."""
    n_keep = vocab_size - len(SPECIAL) - (len(tok.vocab) - len(tok.merges))
    merges = tok.merges[:n_keep]
    base = tok.vocab[:len(tok.vocab) - len(tok.merges)]
    return BPE(merges, base + [a + b for a, b in merges] + SPECIAL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sample', type=int, default=120_000_000, help='표본 총 글자')
    ap.add_argument('--max-vocab', type=int, default=49_152)
    ap.add_argument('--min-char-freq', type=int, default=20)
    ap.add_argument('--out-dir', default='data/tokenizer')
    a = ap.parse_args()
    rng = random.Random(1337)
    w = {n: s * c for n, _, s, c in SOURCES}
    tot_w = sum(w.values())
    texts, probes = [], {}
    t0 = time.time()
    print('표본 추출 (계획 스트림 비율 기준) — 총 {:,}자'.format(a.sample))
    for name, paths, share, cpt in SOURCES:
        want_chars = int(a.sample * w[name] / tot_w)
        # 문서 수로 먼저 넉넉히 자리를 잡고(평균 길이를 모르므로 1,000자로 가정), 읽으면서 글자로 자른다
        pick, probe = sample_source(paths, max(200, want_chars // 1000), rng)
        got = read(pick, DOC_CAP, want_chars)
        texts += got
        probes[name] = read(probe, DOC_CAP)
        print('  {:<8} 목표 {:>6.1f}M자 · 실제 {:>6.1f}M자 · {:,}편 · 측정용 {}편 ({:.1f}분)'.format(
            name, want_chars / 1e6, sum(map(len, got)) / 1e6, len(got), len(probes[name]), (time.time() - t0) / 60), flush=True)
    rng.shuffle(texts)
    sample = '\n\n'.join(texts)
    del texts
    print('\nBPE 학습 · 표본 {:,}자 · 최대 vocab {:,}'.format(len(sample), a.max_vocab), flush=True)
    t1 = time.time()
    tok = BPE.train(sample, a.max_vocab - len(SPECIAL), a.min_char_freq, no_digit_merge=True, byte_fallback=True)
    print('학습 {:.1f}분 · 병합 {:,}'.format((time.time() - t1) / 60, len(tok.merges)), flush=True)

    res = {}
    for V in (32_768, a.max_vocab):
        t = truncate(tok, V)
        name = 'bpe_v6_{}k.json'.format(V // 1024)
        t.save(os.path.join(a.out_dir, name))
        row = {}
        for src, docs in probes.items():
            s = '\n\n'.join(docs)
            ids = t.encode(s)
            byte_ids = set(range(t.stoi[BYTE_TOK[0]], t.stoi[BYTE_TOK[0]] + 256))
            row[src] = dict(cpt=round(len(s) / len(ids), 3), byte_pct=round(100 * sum(i in byte_ids for i in ids) / len(ids), 3))
        res[V] = row
        print('  {} 저장 · vocab {:,}'.format(name, len(t.vocab)))
    # v5와 비교
    v5 = BPE.load('data/tokenizer/bpe_v5.json')
    res['v5'] = {src: dict(cpt=round(len('\n\n'.join(d)) / len(v5.encode('\n\n'.join(d))), 3)) for src, d in probes.items()}
    json.dump({str(k): v for k, v in res.items()}, open(os.path.join(a.out_dir, 'v6_compare.json'), 'w'), ensure_ascii=False, indent=1)

    print('\n원천별 자/토큰 (클수록 압축 좋음) · 괄호는 바이트 폴백 토큰 %')
    print('{:<10}{:>12}{:>18}{:>18}'.format('원천', 'v5 (21.6k)', '32k', '48k'))
    for src in probes:
        print('{:<10}{:>12.3f}{:>12.3f} ({:.2f}){:>12.3f} ({:.2f})'.format(
            src, res['v5'][src]['cpt'], res[32_768][src]['cpt'], res[32_768][src]['byte_pct'],
            res[a.max_vocab][src]['cpt'], res[a.max_vocab][src]['byte_pct']))
    print('\n총 {:.1f}분'.format((time.time() - t0) / 60))


if __name__ == '__main__':
    main()
