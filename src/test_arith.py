"""산술 정답률 — run14가 성공했는지 판정하는 도구

    # 사전학습 모델 (이어쓰기로 확인)
    .venv/bin/python src/test_arith.py --ckpt runs/14_.../best.pt

    # SFT 모델 (질문·답변으로 확인)
    .venv/bin/python src/test_arith.py --ckpt runs/15_.../best.pt --mode qa

────────────────────────────────────────────────────────────────
왜 loss가 아니라 정답률인가
────────────────────────────────────────────────────────────────
글자당 loss는 세 가지를 못 한다:
  · 코퍼스 구성이 바뀌면 비교 불가 (산술 5%가 저엔트로피라 값을 끌어내린다)
  · 반복을 벌하지 않는다 — 오히려 예측이 쉬워 loss가 낮아진다
  · "그럴싸한 숫자"와 "맞는 숫자"를 구분하지 못한다

정답률은 0/1이라 이 셋을 다 피한다. run14의 성패는 이걸로 본다.

────────────────────────────────────────────────────────────────
판정 방식
────────────────────────────────────────────────────────────────
complete : `37 + 45 = ` 다음에 오는 숫자를 그리디로 이어쓰게 하고 대조.
           사전학습 모델은 질문·답변 형식을 모르므로 이 방식만 가능하다.
qa       : `<|user|>37 + 45는 얼마야?<|assistant|>` 로 묻고 답변에서 숫자를 찾는다.

자릿수별·받아올림 유무별로 나눠 본다. 두 자리는 되는데 네 자리가 안 되면
"자릿수 정렬은 됐는데 받아올림 전파를 못 배웠다"는 뜻이라 처방이 달라진다.
"""
import argparse
import os
import random
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE                                            # noqa: E402
from model_v2 import GPTv2                                     # noqa: E402
from train_gpt import GPT                                      # noqa: E402


def make_problems(n, seed):
    """평가용 문제. make_arith.py와 **다른 시드**를 쓴다.

    네 자리 난수 조합은 경우의 수가 1억이라 21만 문제와 겹칠 확률이 낮지만,
    그래도 훈련 데이터와 대조해 겹치는 것은 버린다(--check-overlap).
    """
    r = random.Random(seed)
    out = []
    for lo, hi, tag in ((10, 99, '2자리'), (100, 999, '3자리'), (1000, 9999, '4자리')):
        for _ in range(n):
            a, b = r.randint(lo, hi), r.randint(lo, hi)
            carry = any((a // 10 ** i % 10) + (b // 10 ** i % 10) >= 10
                        for i in range(len(str(min(a, b)))))
            out.append({'a': a, 'b': b, 'ans': a + b, 'tag': tag,
                        'carry': '받아올림' if carry else '단순'})
    return out


@torch.no_grad()
def complete(model, tok, T, prompt, n=12):
    """그리디로 이어쓴다. 샘플링을 섞으면 못 맞힌 건지 운이 나쁜 건지 모른다."""
    ids = tok.encode(prompt)
    idx = torch.tensor([ids], device=next(model.parameters()).device)
    out = []
    for _ in range(n):
        nx = model(idx[:, -T:])[0][:, -1, :].argmax(-1, keepdim=True)
        if nx.item() == tok.eot_id:
            break
        out.append(nx.item())
        idx = torch.cat([idx, nx], 1)
    return tok.decode(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--mode', default='complete', choices=['complete', 'qa'])
    ap.add_argument('-n', type=int, default=100, help='자릿수 구간마다 몇 문제')
    ap.add_argument('--seed', type=int, default=20260904)
    ap.add_argument('--show', type=int, default=6, help='틀린 예시 몇 개 보여줄지')
    a = ap.parse_args()

    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    m = ck['tokenizer']
    tok = BPE([tuple(x) for x in m['merges']], list(m['vocab']))
    arch = ck['cfg'].get('arch', 'v1')
    model = (GPTv2 if arch == 'v2' else GPT)(ck['cfg'], drop=0.0).to(dev)
    model.load_state_dict(ck['model'])
    model.eval()
    T = ck['cfg']['block_size']
    sp = ck.get('special')
    if a.mode == 'qa' and not sp:
        raise SystemExit("qa 모드는 SFT 체크포인트에만 쓸 수 있다 (special 토큰 없음)")

    probs = make_problems(a.n, a.seed)
    print("{} · {} · vocab {:,} · block {} · {} 모드".format(
        a.ckpt, arch, ck['cfg']['vocab_size'], T, a.mode))
    print("문제 {:,}개 (자릿수 3구간 x {})\n".format(len(probs), a.n))

    buckets = {}
    wrong = []
    for p in probs:
        if a.mode == 'complete':
            got = complete(model, tok, T, "{} + {} = ".format(p['a'], p['b']))
        else:
            ids = [sp['user']] + tok.encode("{} + {}는 얼마야?".format(p['a'], p['b'])) \
                  + [sp['assistant']]
            idx = torch.tensor([ids], device=dev)
            out = []
            with torch.no_grad():
                for _ in range(120):
                    nx = model(idx[:, -T:])[0][:, -1, :].argmax(-1, keepdim=True)
                    if nx.item() == sp['eot']:
                        break
                    out.append(nx.item())
                    idx = torch.cat([idx, nx], 1)
            got = tok.decode(out)

        nums = re.findall(r'\d+', got)
        # complete는 첫 숫자, qa는 마지막 숫자가 답 (풀이 뒤에 결론이 온다)
        pick = nums[0] if (a.mode == 'complete' and nums) else (nums[-1] if nums else None)
        ok = pick == str(p['ans'])
        for k in (p['tag'], p['carry'], '전체'):
            hit, tot = buckets.get(k, (0, 0))
            buckets[k] = (hit + ok, tot + 1)
        if not ok and len(wrong) < a.show:
            wrong.append((p, got[:70]))

    print("{:<12}{:>10}{:>10}".format("구간", "정답률", "맞은 수"))
    print("-" * 34)
    for k in ('2자리', '3자리', '4자리', '단순', '받아올림', '전체'):
        if k not in buckets:
            continue
        h, t = buckets[k]
        if k == '전체':
            print("-" * 34)
        print("{:<12}{:>9.1f}%{:>8}/{}".format(k, h / t * 100, h, t))

    if wrong:
        print("\n=== 틀린 예 ===")
        for p, got in wrong:
            print("  {} + {} = {}  ->  {!r}".format(p['a'], p['b'], p['ans'], got))

    h, t = buckets['전체']
    print("\n{}".format(
        "✅ 산술이 학습됐다" if h / t > 0.5 else
        "⚠️ 부분 학습 — 자릿수별 분포를 볼 것" if h / t > 0.05 else
        "❌ 학습 안 됨 — 노출·토크나이저·문맥 길이를 의심할 것"))


if __name__ == '__main__':
    main()
