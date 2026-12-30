"""
훈련한 한국어 GPT로 텍스트 생성하기

    # 한 번 생성 (기본: 최신 런)
    .venv/bin/python src/04_generate.py -p "김독자는"

    # temperature 비교 (같은 프롬프트, 다른 온도)
    .venv/bin/python src/04_generate.py -p "성좌" --compare

    # 대화형 (프롬프트를 계속 입력, 빈 줄로 종료)
    .venv/bin/python src/04_generate.py -i

    # 다른 런 / 학습 도중 스냅샷
    .venv/bin/python src/04_generate.py --ckpt runs/02_260901_pre-trained_5.2M/snap_2000.pt

study_note/15-생성-전략의 temperature·top-k·top-p·repetition penalty를 전부 조절해볼 수 있다.

모델 정의는 train_gpt.py에서 가져온다.
예전엔 여기에 복사본이 있었는데, 구조를 바꿀 때 한쪽만 고치면 조용히 어긋난다.
"""
import argparse
import os
import sys

import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE                                            # noqa: E402
from model_moe import GPTv2MoE                                 # noqa: E402
from model_v2 import GPTv2                                     # noqa: E402
from train_gpt import GPT, CharTok                             # noqa: E402

DEFAULT_CKPT = 'runs/03_260901_pre-trained_5.8M/best.pt'
device = 'mps' if torch.backends.mps.is_available() else 'cpu'


def load(path):
    """체크포인트 2세대를 모두 읽는다.

    run 01~02: {'stoi', 'itos', 'cfg'}       char-level
    run 03~ : {'tokenizer': {...}, 'cfg'}    BPE 또는 char
    """
    ck = torch.load(path, map_location='cpu', weights_only=False)
    meta = ck.get('tokenizer')
    if meta is None:                                  # run 01~02
        itos = ck['itos']
        tok = CharTok([itos[i] for i in range(1, len(itos))])
    elif meta['kind'] == 'bpe':
        tok = BPE([tuple(m) for m in meta['merges']], meta['vocab'])
    else:
        tok = CharTok(meta['vocab'][1:])

    arch = ck['cfg'].get('arch', 'v1')
    if arch == 'v2_moe':
        m_cfg = dict(ck['cfg'])
        m_cfg['use_mtp'] = False
        m_cfg['mtp_weight'] = 0.0
        m_cfg['use_static_capacity'] = False
        model = GPTv2MoE(m_cfg, drop=0.0, init_weights=False).to(device)
        sd = {
            k: (v.float() if v.is_floating_point() else v)
            for k, v in ck['model'].items()
            if not k.startswith('mtp.')
        }
        model.load_state_dict(sd, strict=True)
    elif arch == 'v2':
        model = GPTv2(ck['cfg'], drop=0.0).to(device)
        model.load_state_dict(ck['model'])
    else:
        model = GPT(ck['cfg'], drop=0.0).to(device)
        model.load_state_dict(ck['model'])
    model.eval()
    return model, tok, ck


@torch.no_grad()
def generate(model, idx, n, temperature=0.8, top_k=50, top_p=None,
             rep_penalty=1.0, stop_id=None):
    for _ in range(n):
        logits, _ = model(idx[:, -model.block_size:])
        logits = logits[:, -1, :]

        if rep_penalty != 1.0:                  # 이미 나온 토큰의 점수를 깎는다
            for t in set(idx[0].tolist()):
                logits[0, t] /= rep_penalty

        logits = logits / temperature

        if top_k:                               # top-k
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('inf')

        probs = F.softmax(logits, dim=-1)

        if top_p:                               # top-p (nucleus)
            sp, si = torch.sort(probs, descending=True)
            cum = torch.cumsum(sp, dim=-1)
            sp[cum - sp > top_p] = 0.0
            sp = sp / sp.sum(dim=-1, keepdim=True)
            nxt = si.gather(-1, torch.multinomial(sp, 1))
        else:
            nxt = torch.multinomial(probs, 1)

        idx = torch.cat((idx, nxt), dim=1)
        if stop_id is not None and nxt.item() == stop_id:
            break
    return idx


def gen(model, tok, prompt, n, **kw):
    ids = tok.encode(prompt) or [tok.eot_id]
    out = generate(model, torch.tensor([ids], device=device), n, **kw)
    return tok.decode(out[0].tolist())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('-p', '--prompt', default='그는')
    ap.add_argument('-n', '--tokens', type=int, default=250)
    ap.add_argument('-t', '--temp', type=float, default=0.8)
    ap.add_argument('-k', '--top-k', type=int, default=50)
    ap.add_argument('--top-p', type=float, default=None)
    ap.add_argument('--rep', type=float, default=1.0, help='repetition penalty (1.0=없음)')
    ap.add_argument('--compare', action='store_true', help='temperature 비교')
    ap.add_argument('-i', '--interactive', action='store_true')
    ap.add_argument('--ckpt', default=DEFAULT_CKPT)
    ap.add_argument('--stop-eot', action='store_true', help='<|endoftext|>에서 멈춤')
    a = ap.parse_args()

    model, tok, ck = load(a.ckpt)
    cfg = ck['cfg']
    n_params = sum(q.numel() for q in model.parameters())
    cpt = ck.get('chars_per_token', 1.0)
    stop = tok.eot_id if a.stop_eot else None

    print(a.ckpt)
    print("모델 {:.2f}M · vocab {:,} · {}층 {}차원 · 문맥 {}토큰({:.0f}자)".format(
        n_params / 1e6, cfg['vocab_size'], cfg['n_layer'], cfg['n_embd'],
        cfg['block_size'], cfg['block_size'] * cpt))
    if 'val' in ck:
        print("step {} · val {:.4f} (글자당 {:.4f})".format(
            ck.get('iter', '?'), ck['val'], ck['val'] / cpt))
    print()

    if a.compare:
        print("프롬프트: {!r}".format(a.prompt))
        print("=" * 74)
        for t in [0.3, 0.6, 0.8, 1.0, 1.3]:
            print("\n[temperature {}]".format(t))
            out = gen(model, tok, a.prompt, 120, temperature=t, top_k=a.top_k,
                      stop_id=stop)
            print(" ", out.replace('\n', '\n  '))
        print("\n" + "=" * 74)
        print("낮을수록 안전·반복적, 높을수록 다양·헛소리 — study_note/15-생성-전략")

    elif a.interactive:
        print("프롬프트를 입력하세요 (빈 줄 또는 Ctrl+C로 종료)\n")
        while True:
            try:
                q = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q:
                break
            print(gen(model, tok, q, a.tokens, temperature=a.temp, top_k=a.top_k,
                      top_p=a.top_p, rep_penalty=a.rep, stop_id=stop), "\n")

    else:
        print(gen(model, tok, a.prompt, a.tokens, temperature=a.temp,
                  top_k=a.top_k, top_p=a.top_p, rep_penalty=a.rep, stop_id=stop))
