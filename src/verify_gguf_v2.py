"""GGUF(Ollama)가 PyTorch 원본과 **같은 것을 생성하는지** 대조

    .venv/bin/python src/verify_gguf_v2.py \
        --ckpt runs/11_260903_sft-identity-v2_6.2M/best.pt --model sj-v2

────────────────────────────────────────────────────────────────
왜 참조 구현으로는 부족한가
────────────────────────────────────────────────────────────────
to_gguf_v2.py의 llama_forward()는 **재배치**(이름·모양·tying)만 검증한다.
rope type이 llama.cpp와 같은지는 증명하지 못한다 — 참조 구현을 내가 짜면
내 가정을 그대로 반복할 뿐이기 때문이다.

RoPE 규약이 틀려도 조용히 통과한다는 걸 실측으로 확인했다
(난수 가중치에서 틀린 규약: 오차 4.27e-03인데 top-1은 100% 일치).
-> **실제 llama.cpp를 돌려 대조하는 것만이 진짜 검증이다.**

────────────────────────────────────────────────────────────────
⚠️ Ollama의 context 필드로 비교하면 안 된다
────────────────────────────────────────────────────────────────
처음엔 응답의 `context`(토큰 id 열)를 우리 greedy 결과와 비교했다. 4/5만 맞았다.
갈라지는 자리를 파보니 PyTorch가 `'\\n\\n'`(id 1215)를 p=0.88로 고르는데
Ollama는 `'\\n'`(id 2)을 골랐다. 마진 83.7%는 부동소수점으로 뒤집힐 수 없다.

원인은 모델이 아니라 **`context`가 생성 id가 아니라는 것**이었다.
이어붙이기용으로 전체 텍스트를 **다시 토큰화**한 결과라 `'\\n\\n'`가 `'\\n'`+`'\\n'`로
쪼개져 있었다. 프롬프트 토큰은 11/11, 6/6으로 정확히 일치했다.

-> **생성물은 텍스트(`response`)로 비교하고, 토큰 id 비교는 프롬프트에만 쓴다.**
   (greedy는 한 자리만 갈려도 이후가 전부 달라지므로 접두 비교로 판정한다.)
"""
import argparse
import json
import os
import sys
import urllib.request

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE                                            # noqa: E402
from model_v2 import GPTv2                                     # noqa: E402

# 숫자가 든 프롬프트를 반드시 넣는다 — pre-tokenizer 'default'가 여기서 깨졌다
# (' 100' -> ' ','1','00'). to_gguf_v2.py는 이제 'gpt-2'를 기본으로 쓴다.
PROMPTS = ["너 누구야?", "이름이 뭐야?", "블랙홀이 무엇인가요?",
           "물이 끓는 온도는?", "조선시대에 대해 설명해줘.", "오늘 날씨 어때?",
           "1 더하기 1은?", "가격은 100원", "2026년 9월 4일"]


def ollama(model, prompt, n, host):
    body = json.dumps({
        "model": model, "prompt": prompt, "stream": False,
        # greedy로 고정. Modelfile의 repeat_penalty 1.2를 여기서 무력화한다.
        "options": {"temperature": 0, "top_k": 1, "repeat_penalty": 1.0,
                    "num_predict": n, "seed": 0},
    }).encode()
    req = urllib.request.Request(host + "/api/generate", body,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


@torch.no_grad()
def torch_greedy(model, tok, sp, prompt, n, T):
    idx = torch.tensor([[sp['user']] + tok.encode(prompt) + [sp['assistant']]])
    out = []
    for _ in range(n):
        nxt = model(idx[:, -T:])[0][:, -1, :].argmax(-1, keepdim=True)
        if nxt.item() == sp['eot']:
            break
        out.append(nxt.item())
        idx = torch.cat([idx, nxt], 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--model', required=True, help='ollama 모델 이름')
    ap.add_argument('-n', type=int, default=48)
    ap.add_argument('--host', default='http://localhost:11434')
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    m = ck['tokenizer']
    tok = BPE([tuple(x) for x in m['merges']], list(m['vocab']))
    sp = ck['special']
    model = GPTv2(ck['cfg'], drop=0.0)
    model.load_state_dict(ck['model'])
    model.eval()
    T = ck['cfg']['block_size']

    print("PyTorch {} vs Ollama {}  (greedy {}토큰)\n".format(
        os.path.basename(os.path.dirname(a.ckpt)), a.model, a.n))

    n_tok, n_txt = 0, 0
    for q in PROMPTS:
        try:
            r = ollama(a.model, q, a.n, a.host)
        except Exception as e:
            print("❌ Ollama 호출 실패: {}".format(str(e)[:80]))
            return 1

        # ── ① 프롬프트 토큰화 (id 단위로 엄밀히 비교 가능)
        ours_p = [sp['user']] + tok.encode(q) + [sp['assistant']]
        ctx = r.get('context', [])
        cut = (len(ctx) - 1 - ctx[::-1].index(sp['assistant']) + 1
               if sp['assistant'] in ctx else 0)
        tok_ok = ctx[:cut] == ours_p
        n_tok += tok_ok

        # ── ② 생성물 (텍스트로 비교 — 위 주석 참조)
        theirs = r['response']
        mine = tok.decode(torch_greedy(model, tok, sp, q, a.n, T))
        k = min(len(theirs), len(mine))
        txt_ok = k > 0 and theirs[:k] == mine[:k]
        n_txt += txt_ok

        print("{} {!r}  (프롬프트 {}토큰 {})".format(
            "✅" if txt_ok else "❌", q, len(ours_p), "일치" if tok_ok else "불일치"))
        if txt_ok:
            print("   {}자 일치: {!r}".format(k, mine[:70]))
        else:
            d = next((i for i in range(k) if theirs[i] != mine[i]), k)
            print("   {}자째 갈림  PyTorch {!r}".format(d, mine[d:d + 30]))
            print("              Ollama  {!r}".format(theirs[d:d + 30]))

    n = len(PROMPTS)
    print("\n프롬프트 토큰화 {}/{} · 생성 텍스트 {}/{}".format(n_tok, n, n_txt, n))
    ok = n_tok == n and n_txt == n
    print("✅ GGUF 변환이 정확하다 — RoPE 규약·RMSNorm eps·토크나이저 모두" if ok
          else "❌ 불일치. rope type(NORM vs NEOX)·eps·토크나이저를 의심할 것")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
