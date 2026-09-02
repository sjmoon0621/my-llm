"""GGUF 변환 타당성 검증 — 토크나이저만 먼저

    .venv/bin/python -u src/gguf_tokenizer_check.py

────────────────────────────────────────────────────────────────
무엇이 문제인가
────────────────────────────────────────────────────────────────
우리 BPE는 **글자 단위**다. 기본 단위가 '가', '나' 같은 한글 음절 1,364종.
(한글 음절이 UTF-8 3바이트라, 바이트에서 출발하면 병합 예산을 음절 조립에 낭비하므로
 의도적으로 이렇게 만들었다 — src/bpe.py 참조)

llama.cpp의 `gpt2` 토크나이저는 **바이트 단위 BPE**를 전제한다.
기본 단위가 0~255 바이트이고, GPT-2의 byte_encoder로 눈에 보이는 유니코드에 매핑한다.

-> 그대로 넣으면 llama.cpp가 '가'를 3바이트로 쪼개 놓고
   우리 병합표에는 그걸 다시 '가'로 만드는 규칙이 없어 토크나이징이 어긋난다.

────────────────────────────────────────────────────────────────
해결안
────────────────────────────────────────────────────────────────
병합표 **앞에** 바이트 -> 글자 조립 규칙을 끼워 넣는다.

    [바이트 병합]  (0xEA,0xB0) -> 0xEAB0 ,  (0xEAB0,0x80) -> '가'
    [기존 병합]    ('가','나') -> '가나' ...

이러면 바이트에서 출발해도 먼저 음절이 조립되고, 그 다음 우리 병합이 적용된다.
대가: 중간 산물(0xEAB0 같은 것)이 vocab에 추가로 들어간다.

**핵심 제약**: 모델 출력층이 5,368행이므로 **우리 토큰의 id가 0~5367로 유지**되어야 한다.
보조 토큰은 전부 그 뒤(5368+)에 붙인다.

이 스크립트는 그 변환을 만들고, **실제 문장에서 우리 토크나이저와 id가 일치하는지** 검증한다.
여기서 실패하면 GGUF 변환은 의미가 없다.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE, pretokenize                               # noqa: E402

TOKENIZER = "data/tokenizer/bpe_books.json"


def gpt2_byte_encoder():
    """GPT-2 방식: 0~255 바이트를 '보이는' 유니코드 문자로 매핑."""
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


BE = gpt2_byte_encoder()


def to_bytes_repr(s):
    """문자열 -> GPT-2 바이트 표현 문자열."""
    return "".join(BE[b] for b in s.encode("utf-8"))


def build_byte_level(tok):
    """우리 토크나이저 -> 바이트 단위 등가물.

    반환: (tokens, merges, our_id_of)
      tokens : id 순서대로. 0~len(tok.vocab)-1 은 우리 토큰과 1:1
      merges : "A B" 문자열 리스트 (적용 순서)
    """
    tokens = [to_bytes_repr(t) for t in tok.vocab]     # id 보존
    index = {t: i for i, t in enumerate(tokens)}
    aux = []                                            # 보조 토큰 (id 5368+)

    def ensure(t):
        if t not in index:
            index[t] = len(tokens) + len(aux)
            aux.append(t)
        return index[t]

    merges = []
    seen_merge = set()

    def add_merge(a, b):
        """중복 방지. 한글 음절은 앞 두 바이트를 공유하므로
        (0xEA,0xB0) 같은 쌍이 수십 번 중복 생성된다."""
        if (a, b) not in seen_merge:
            seen_merge.add((a, b))
            merges.append((a, b))

    # ① 0~255 바이트 토큰이 전부 있어야 한다
    for b in range(256):
        ensure(BE[b])

    # ② 각 기본 문자를 바이트에서 조립하는 병합
    base_chars = [t for t in tok.vocab if len(t) == 1]
    for ch in base_chars:
        parts = [BE[b] for b in ch.encode("utf-8")]
        if len(parts) == 1:
            continue                                    # ASCII — 이미 바이트 토큰
        cur = parts[0]
        for nxt in parts[1:]:
            merged = cur + nxt
            add_merge(cur, nxt)
            ensure(merged)
            cur = merged

    # ③ 우리 병합을 바이트 표현으로
    for a, b in tok.merges:
        add_merge(to_bytes_repr(a), to_bytes_repr(b))

    return tokens + aux, merges, index


def byte_bpe_encode(text, index, rank):
    """llama.cpp의 gpt2 BPE와 같은 방식으로 인코딩 (검증용 재구현)."""
    out = []
    for word in pretokenize(text):
        syms = [BE[b] for b in word.encode("utf-8")]
        while len(syms) >= 2:
            at, best = None, float('inf')      # len(rank)로 두면 뒤쪽 병합이 도달 불가
            for i in range(len(syms) - 1):
                r = rank.get((syms[i], syms[i + 1]))
                if r is not None and r < best:
                    at, best = i, r
            if at is None:
                break
            syms[at:at + 2] = [syms[at] + syms[at + 1]]
        for s in syms:
            out.append(index.get(s, -1))
    return out


def main():
    tok = BPE.load(TOKENIZER)
    print("우리 토크나이저: vocab {:,} · 기본문자 {:,} · 병합 {:,}".format(
        len(tok.vocab), sum(1 for t in tok.vocab if len(t) == 1), len(tok.merges)))

    tokens, merges, index = build_byte_level(tok)
    rank = {p: i for i, p in enumerate(merges)}
    n_aux = len(tokens) - len(tok.vocab)
    print("\n바이트 단위 등가물")
    print("  vocab {:,} (우리 {:,} + 보조 {:,})".format(len(tokens), len(tok.vocab), n_aux))
    print("  병합 {:,} (바이트조립 {:,} + 기존 {:,})".format(
        len(merges), len(merges) - len(tok.merges), len(tok.merges)))

    # ── 검증: 같은 id 열이 나오는가
    samples = []
    for line in open('data/cleaned/books/books.jsonl', encoding='utf-8'):
        r = json.loads(line)
        samples.append(r['text'][:3000])
        if len(samples) >= 40:
            break
    samples += ["빛의 속도는 초속 30만 킬로미터이다.",
                "블랙홀의 사건의 지평선을 넘어가면 다시 나올 수 없다.",
                "1904년 켈빈은 논문을 발표했다.  숫자 0123456789 도 있다."]

    ok = bad = 0
    first_bad = None
    for s in samples:
        a = tok.encode(s)
        b = byte_bpe_encode(s, index, rank)
        if a == b:
            ok += 1
        else:
            bad += 1
            if first_bad is None:
                for i, (x, y) in enumerate(zip(a, b)):
                    if x != y:
                        first_bad = (s, i, a[max(0, i - 3):i + 3], b[max(0, i - 3):i + 3])
                        break
                else:
                    first_bad = (s, min(len(a), len(b)), a[-4:], b[-4:])

    print("\n{:,}개 표본 중 일치 {:,} / 불일치 {:,}".format(len(samples), ok, bad))
    if bad:
        s, i, ea, eb = first_bad
        print("\n첫 불일치 위치 {}:".format(i))
        print("  우리 : {} -> {}".format(ea, [tok.vocab[t] for t in ea if 0 <= t < len(tok.vocab)]))
        print("  바이트: {} -> {}".format(eb, [tokens[t] if 0 <= t < len(tokens) else '?' for t in eb]))
        print("  문맥 : {!r}".format(s[max(0, i - 20):i + 20]))
        print("\n=> 변환 불가. 원인 분석 필요.")
    else:
        print("\n=> 모든 표본에서 id 열이 완전히 일치. **GGUF 변환 가능.**")
        print("   보조 토큰 {:,}개는 출력층에 -inf bias로 추가해 생성되지 않게 한다.".format(n_aux))

    # 참고: 보조 토큰이 최종 결과에 등장하는가 (등장하면 모델이 못 뱉는 토큰)
    used_aux = set()
    for s in samples:
        for t in byte_bpe_encode(s, index, rank):
            if t >= len(tok.vocab):
                used_aux.add(t)
    print("\n최종 토큰열에 보조 토큰 등장: {}개 {}".format(
        len(used_aux), "(없음 — 정상)" if not used_aux else sorted(used_aux)[:10]))


if __name__ == '__main__':
    main()
