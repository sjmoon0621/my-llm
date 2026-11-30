"""
한국어 GPT 훈련

    # BPE + 회차 단위 (run 03~)
    .venv/bin/python -u src/train_gpt.py --run 03_260901_pre-trained_5.8M

    # char-level (run 02 방식)
    .venv/bin/python -u src/train_gpt.py --run X \
        --data data/cleaned/webnovel/corpus.txt --tokenizer none

    # 중단된 훈련 이어서
    .venv/bin/python -u src/train_gpt.py --run 03_260901_pre-trained_5.8M --resume

run 02에서 바뀐 것:
  1. **BPE 토크나이저** — 자/토큰 1.81, 같은 block_size로 문맥 1.8배 (src/bpe.py)
  2. **회차 단위 데이터** — episodes.jsonl, 소설별 층화 추출로 val을 고르게
  3. **<|endoftext|>** — 회차 사이에 삽입. 없으면 "어떤 화의 끝 다음엔
     다른 화의 시작"이라는 없는 규칙을 학습한다
  4. **진행 표시줄** — 터미널이면 막대, 파일이면 주기적 한 줄
  5. **max_iters를 epoch에서 계산** + eval_interval 배수로 올림
     (run 02는 4600 % 500 != 0 이라 마지막 100스텝이 평가되지 않았다)
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

from contextlib import nullcontext as _nullctx
SEED_TRAV = 20260915          # 셔플 순회용 — epoch 번호를 더해 epoch마다 다른 순서
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn import functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE                                            # noqa: E402
from progress import Progress                                  # noqa: E402
from model_v2 import GPTv2                                     # noqa: E402


# ─────────────────────────────────────────────────── 모델
class Head(nn.Module):
    """single-head self-attention — study_note/07-어텐션-2"""
    def __init__(self, C, hs, T, drop):
        super().__init__()
        self.key = nn.Linear(C, hs, bias=False)
        self.query = nn.Linear(C, hs, bias=False)
        self.value = nn.Linear(C, hs, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(T, T)))
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        B, T, C = x.shape
        k, q = self.key(x), self.query(x)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5           # scaled
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))  # causal
        return self.drop(F.softmax(wei, dim=-1)) @ self.value(x)


class MultiHead(nn.Module):
    """study_note/08-multi-head"""
    def __init__(self, nh, C, T, drop):
        super().__init__()
        self.heads = nn.ModuleList([Head(C, C // nh, T, drop) for _ in range(nh)])
        self.proj = nn.Linear(C, C)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.proj(torch.cat([h(x) for h in self.heads], dim=-1)))


class FeedForward(nn.Module):
    """study_note/10-FFN — 4배로 넓혔다 좁힌다"""
    def __init__(self, C, drop):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(C, 4 * C), nn.GELU(),
                                 nn.Linear(4 * C, C), nn.Dropout(drop))

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """study_note/11-residual과-layernorm — pre-norm + residual"""
    def __init__(self, C, nh, T, drop):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(C), nn.LayerNorm(C)
        self.attn = MultiHead(nh, C, T, drop)
        self.ffn = FeedForward(C, drop)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.ffn(self.ln2(x))


class GPT(nn.Module):
    """study_note/12-GPT-전체구조"""
    def __init__(self, cfg, drop=0.1):
        super().__init__()
        C, T, V, L, H = (cfg['n_embd'], cfg['block_size'], cfg['vocab_size'],
                         cfg['n_layer'], cfg['n_head'])
        self.block_size = T
        self.tok_emb = nn.Embedding(V, C)
        self.pos_emb = nn.Embedding(T, C)          # study_note/09-위치-인코딩
        self.blocks = nn.Sequential(*[Block(C, H, T, drop) for _ in range(L)])
        self.ln_f = nn.LayerNorm(C)
        # head_bias: 구 체크포인트(run 01~07)는 키가 없으므로 True로 읽혀 호환된다.
        # 새 런은 False. GPT-2·Llama·nanoGPT 모두 lm_head에 bias를 쓰지 않는다 —
        # weight tying으로 임베딩과 묶으면 빈도 정보가 임베딩 크기에 이미 들어가
        # bias는 중복이고, vocab만큼 파라미터를 더 쓴다.
        # 게다가 GGUF(gpt2 아키텍처)에는 이 bias를 넣을 자리가 없어
        # 변환 시 버려진다 -> top-1 예측 3%가 갈린다 (run 05 실측).
        self.head = nn.Linear(C, V, bias=cfg.get('head_bias', True))
        self.head.weight = self.tok_emb.weight     # weight tying
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        logits = self.head(self.ln_f(self.blocks(x)))
        if targets is None:
            return logits, None
        return logits, F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))

    @torch.no_grad()
    def generate(self, idx, n, temperature=0.8, top_k=50):
        """study_note/15-생성-전략 — temperature + top-k"""
        for _ in range(n):
            logits, _ = self(idx[:, -self.block_size:])
            logits = logits[:, -1, :] / temperature
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('inf')
            idx = torch.cat((idx, torch.multinomial(F.softmax(logits, -1), 1)), 1)
        return idx


# ─────────────────────────────────────────────────── 데이터
class CharTok:
    """char-level 토크나이저 (run 02 방식). BPE와 같은 인터페이스."""
    eot_id = 0

    def __init__(self, chars):
        self.vocab = ['□'] + chars
        self.stoi = {c: i + 1 for i, c in enumerate(chars)}

    def encode(self, s):
        return [self.stoi.get(c, 0) for c in s]

    def decode(self, ids):
        return ''.join(self.vocab[i] for i in ids)


def load_chars(path, min_freq):
    import collections
    corpus = open(path, encoding='utf-8').read()
    cnt = collections.Counter(corpus)
    chars = sorted(c for c, n in cnt.items() if n >= min_freq)
    tok = CharTok(chars)
    data = torch.tensor(tok.encode(corpus), dtype=torch.long)
    n = int(0.95 * len(data))
    print("  {:,}자 · vocab {:,} (빈도<{} 인 {}종 제외)".format(
        len(corpus), len(tok.vocab), min_freq, len(cnt) - len(chars)))
    return tok, data[:n], data[n:], 1.0


def load_episodes(path, tok, val_every):
    """회차 JSONL -> (train, val, 자/토큰).

    **소설별 층화 추출**: 각 소설 안에서 val_every번째 회차를 val로.
    전체에서 무작위로 5%를 뽑으면 표본 오차로 소설별 비중이 17/30/53%처럼 튄다(실측).
    소설 안에서 뽑으면 정확히 1/val_every씩 걸린다.

    회차 끝마다 <|endoftext|>를 넣는다. 없으면 모델이
    "어떤 화의 마지막 문장 다음엔 다른 화의 첫 문장이 온다"를 학습한다.
    """
    eps = [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]
    novels = list(dict.fromkeys(e['novel'] for e in eps))
    val_idx = set()
    for nv in novels:
        ids = [i for i, e in enumerate(eps) if e['novel'] == nv]
        val_idx.update(ids[::val_every])

    tr, va, n_chars = [], [], 0
    for i, e in enumerate(eps):
        n_chars += len(e['text'])
        ids = tok.encode(e['text']) + [tok.eot_id]
        (va if i in val_idx else tr).extend(ids)

    print("  회차 {:,}편 · train {:,}편 / val {:,}편".format(
        len(eps), len(eps) - len(val_idx), len(val_idx)))
    for nv in novels:
        n_all = sum(1 for e in eps if e['novel'] == nv)
        n_val = sum(1 for i in val_idx if eps[i]['novel'] == nv)
        print("    {:<16} val {:>3}/{:<4} = {:.1f}%".format(
            nv, n_val, n_all, n_val / n_all * 100))
    return (torch.tensor(tr, dtype=torch.long),
            torch.tensor(va, dtype=torch.long),
            n_chars / (len(tr) + len(va)))


def load_npy(dirpath):
    """미리 인코딩해 둔 토큰 캐시를 읽는다 (src/bpe_books.py 산출물).

    91M 토큰을 int64 torch 텐서로 들면 731MB다. **uint16 numpy로 두고
    배치를 뽑을 때만 int64로 변환**하면 183MB로 끝난다.
    M1 통합메모리에서는 이 차이가 크다.
    """
    meta = json.load(open(os.path.join(dirpath, 'split.json'), encoding='utf-8'))
    if os.path.exists(os.path.join(dirpath, 'tokens_train.npy')):
        tr = np.load(os.path.join(dirpath, 'tokens_train.npy'), mmap_mode='r')   # 4GB급도 RAM 안 먹음
        va = np.load(os.path.join(dirpath, 'tokens_val.npy'))
    else:   # 코퍼스 v6 (build_corpus_v6.py): 헤더 없는 uint16 .bin — npy 변환에 디스크 2배가 들어서
        tr = np.memmap(os.path.join(dirpath, 'tokens_train.bin'), dtype=np.uint16, mode='r')
        va = np.fromfile(os.path.join(dirpath, 'tokens_val.bin'), dtype=np.uint16)
    tok = BPE.load(meta['tokenizer'])
    load_npy.meta = meta                    # manifest에 실제 값을 쓰기 위해
    assert len(tok.vocab) == meta['vocab_size'], "토크나이저와 캐시 불일치"
    print("  캐시 {} · vocab {:,} · {:.3f}자/토큰".format(
        dirpath, meta['vocab_size'], meta['chars_per_token']))
    # 캐시 생성기마다 키 이름이 다르다 (bpe_books.py=n_books / bpe_corpus.py=n_docs)
    n_all = meta.get('n_docs', meta.get('n_books'))
    n_val = meta.get('n_val_docs', meta.get('n_val_books'))
    print("  문서 {:,}편 (val {:,}편, {}편마다 1편)".format(n_all, n_val, meta['val_every']))
    if meta.get('sources'):
        print("  출처: {}".format(", ".join(os.path.basename(x) for x in meta['sources'])))
    return tok, tr, va, meta['chars_per_token']


# ─────────────────────────────────────────────────── 메인
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True, help='runs/ 아래 폴더명')
    p.add_argument('--data', default='data/cleaned/webnovel/episodes.jsonl')
    p.add_argument('--tokenizer', default='data/tokenizer/bpe_4096.json',
                   help="BPE json 경로, 또는 'none'이면 char-level")
    # ── Colab/CUDA (run25~). 전부 M1에는 없던 것이고 400M 런에 그대로 실려 간다.
    p.add_argument('--device', default='auto', choices=['auto', 'cuda', 'mps', 'cpu'])
    p.add_argument('--amp', default='auto', choices=['auto', 'on', 'off'],
                   help='fp16 autocast + GradScaler. auto=cuda에서만 켬. T4는 fp16 텐서 코어가 '
                        'fp32의 8배라 필수. MPS는 bf16이 오히려 느려서(notes/22) 끈다')
    p.add_argument('--qk-norm', action='store_true',
                   help='헤드별 QK-Norm. fp16에서 q·k 내적 오버플로 방지 (model_v2.py)')
    p.add_argument('--z-loss', type=float, default=0.0,
                   help='z-loss 계수. fp16이면 1e-4 권장 (PaLM). 0이면 없음')
    p.add_argument('--schedule', default='cosine', choices=['cosine', 'wsd'],
                   help='wsd = warmup-stable-decay. 중간이 평평해서 세션이 끊겨도 --resume이 '
                        '스케줄을 안 어긋내고, 총 길이를 나중에 늘려도 된다')
    p.add_argument('--decay-frac', type=float, default=0.2,
                   help='wsd의 감쇠 구간 비율 (마지막 20%%)')
    p.add_argument('--trav-block', type=int, default=0,
                   help='데이터 순회와 val 창의 길이. 0이면 --block-size. 문맥만 늘려 --resume할 때(2048→4096) 옛 값을 주면 '
                        '순회 위치가 그대로 이어지고 val도 같은 창으로 재 앞뒤를 비교할 수 있다 (notes/35)')
    p.add_argument('--stop-at', type=int, default=0,
                   help='이 스텝 직전에서 last.pt를 저장하고 멈춘다(다음 --resume이 이 스텝부터). 문맥·감쇠 데이터를 '
                        '정확한 스텝에서 바꿀 때 쓴다. 0이면 없음')
    p.add_argument('--trav-ptr', type=int, default=0,
                   help='epoch 0 순회를 이 창 번호부터 시작. --init으로 체크포인트에서 갈라질 때 이미 본 데이터를 건너뛴다 '
                        '(창 수 = 스텝 x batch-size x grad-accum). --resume이면 저장된 위치가 우선')
    p.add_argument('--decay-shape', default='linear', choices=['linear', '1-sqrt'],
                   help="wsd 감쇠 모양. r=감쇠 진행률(0~1)일 때 linear: 1-r, 1-sqrt: 1-sqrt(r). 끝 값은 --min-lr")
    p.add_argument('--decay-data', default=None,
                   help='감쇠 구간에 섞을 토큰 파일 (같은 토크나이저, uint16 .bin 또는 .npy). --decay-mix와 함께')
    p.add_argument('--decay-mix', type=float, default=0.0,
                   help='감쇠 구간 창 중 --decay-data에서 뽑는 비율 (0~1). 0이면 끝까지 원래 코퍼스만')
    p.add_argument('--save-minutes', type=float, default=0,
                   help='이 분마다 last.pt 저장 (eval 주기와 별개). Colab처럼 세션이 죽는 '
                        '환경용. 0이면 eval 때만')
    p.add_argument('--max-minutes', type=float, default=0,
                   help='벽시계로 이 분이 지나면 last.pt를 저장하고 깨끗이 종료. Kaggle(12h)·Colab처럼 '
                        '세션이 강제로 끊기는 환경에서 끊기기 전에 나오려고. 0이면 없음. --resume으로 이어감')
    p.add_argument('--untie', action='store_true',
                   help='입력 임베딩과 출력층을 따로 둔다 (400M, notes/25). 기본은 묶음')
    p.add_argument('--compile', action='store_true',
                   help='torch.compile로 훈련 스텝만 컴파일. eval·생성은 원본(동적 모양이라 '
                        '컴파일하면 토큰마다 재컴파일). 첫 스텝에 1~2분 컴파일. CUDA 전용')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--reset-best', action='store_true',
                   help='재개할 때 best_val 기준을 새로 잡는다. eval 방식이 바뀌어 '
                        '옛 best와 척도가 다를 때 쓴다 — 안 쓰면 best.pt가 영영 '
                        '갱신되지 않을 수 있다')
    p.add_argument('--init', default=None,
                   help='다른 체크포인트의 가중치로 시작한다(이어서 사전학습). '
                        '--resume과 달리 optimizer/스텝은 새로 시작하고, '
                        'block_size를 바꿔도 된다 — v2는 RoPE 표를 다시 계산하면 끝이다.')
    p.add_argument('--val-every', type=int, default=20, help='N편마다 1편을 val로')
    # 모델
    p.add_argument('--n-layer', type=int, default=6)
    p.add_argument('--n-embd', type=int, default=256)
    p.add_argument('--n-head', type=int, default=8)
    p.add_argument('--block-size', type=int, default=128)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--arch', default='v1', choices=['v1', 'v2'],
                   help="v1=GPT-2(2019) / v2=Llama계열(RMSNorm·RoPE·SwiGLU·SDPA)")
    p.add_argument('--n-kv-head', type=int, default=None, help='v2 전용. GQA용 kv 헤드 수')
    p.add_argument('--head-bias', action='store_true',
                   help='출력층에 bias 사용 (기본 False — GGUF 무손실 변환을 위해)')
    # 훈련
    p.add_argument('--batch-size', type=int, default=48)
    p.add_argument('--val-batch-size', type=int, default=0,
                   help='val 한 번에 볼 창 수(×eval-iters). 0이면 --batch-size. GPU를 바꿔도 val 기준을 유지하려면 고정 (run28: 2)')
    p.add_argument('--grad-accum', type=int, default=1,
                   help='이 횟수만큼 순전파/역전파를 모아 옵티마이저를 한 번 밟는다. '
                        '실효 배치 = batch_size x block_size x grad_accum. '
                        'MPS 메모리가 배치를 제한할 때 쓴다 — 총 연산량과 시간은 그대로이고 '
                        '기울기 노이즈만 줄어든다 (run22: 6x1024x2 = 12,288으로 run14와 동일)')
    p.add_argument('--epochs', type=float, default=4.0,
                   help='max_iters를 여기서 계산 (4 초과는 과적합 — study_note/16)')
    p.add_argument('--max-iters', type=int, default=None, help='주면 --epochs 무시')
    p.add_argument('--eval-interval', type=int, default=500)
    p.add_argument('--eval-iters', type=int, default=20)
    p.add_argument('--snap-interval', type=int, default=2000)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--min-lr', type=float, default=3e-5)
    p.add_argument('--warmup', type=int, default=200)
    p.add_argument('--patience', type=int, default=40,
                   help='val이 이 횟수만큼 연속으로 개선되지 않으면 중단. '
                        '사전학습은 토큰/파라미터 20 안팎에서 데이터를 한 번도 다 못 보므로 '
                        '과적합이 사실상 불가능하다 — 조기종료는 미세조정용 도구다. '
                        '작게 잡으면 노이즈에 오탐한다(run22가 9,500에서 걸렸다)')
    p.add_argument('--min-char-freq', type=int, default=5)
    p.add_argument('--progress', default='auto',
                   choices=['auto', 'bar', 'plain', 'off'])
    p.add_argument('--progress-every', type=int, default=100,
                   help="plain 모드에서 몇 스텝마다 한 줄 찍나 (Kaggle/Colab 로그용)")
    a = p.parse_args()

    # ── 다중 GPU (DDP). torchrun이 RANK/WORLD_SIZE/LOCAL_RANK를 준다. 단일 실행이면 그대로.
    #    데이터 병렬: 각 프로세스가 자기 GPU에 모델 전체를 두고 서로 다른 창을 읽어 grad를 평균한다.
    #    --grad-accum은 **전체** 기준이라 스텝당 토큰·순회 포인터·체크포인트가 GPU 수와 무관하게 같다.
    world = int(os.environ.get('WORLD_SIZE', 1))
    rank = int(os.environ.get('RANK', 0))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    ddp = world > 1
    master = rank == 0
    if ddp:
        dist.init_process_group('nccl' if torch.cuda.is_available() else 'gloo')
        if not master:
            sys.stdout = open(os.devnull, 'w')       # 로그·저장·eval은 rank 0만
        assert a.grad_accum % world == 0, '--grad-accum은 GPU 수의 배수여야 한다'
    accum_local = a.grad_accum // world

    if a.device == 'auto':
        device = ('cuda' if torch.cuda.is_available() else
                  'mps' if torch.backends.mps.is_available() else 'cpu')
    else:
        device = a.device
    if ddp and device == 'cuda':
        device = 'cuda:{}'.format(local_rank)
        torch.cuda.set_device(local_rank)
    use_amp = (a.amp == 'on') or (a.amp == 'auto' and device.startswith('cuda'))
    scaler = torch.amp.GradScaler('cuda') if use_amp else None
    if device.startswith('cuda'):
        print("CUDA: {} · AMP {}{}".format(torch.cuda.get_device_name(local_rank), 'fp16' if use_amp else 'off',
                                            ' · DDP {}장'.format(world) if ddp else ''))
        torch.backends.cuda.matmul.allow_tf32 = True     # 무료 정밀도 트레이드 (Ampere+)
    OUT = 'runs/{}'.format(a.run)
    os.makedirs(OUT, exist_ok=True)

    # ── 데이터
    print("데이터 로딩...", flush=True)
    t_load = time.time()
    if os.path.isdir(a.data) and os.path.exists(os.path.join(a.data, 'split.json')):
        tok, train_data, val_data, cpt = load_npy(a.data)
        tok_meta = {'kind': 'bpe', 'merges': tok.merges, 'vocab': tok.vocab}
        # 인자 기본값이 아니라 캐시가 실제로 쓴 값을 기록한다
        a.tokenizer = load_npy.meta['tokenizer']
        a.val_every = load_npy.meta['val_every']
    elif a.tokenizer == 'none':
        tok, train_data, val_data, cpt = load_chars(a.data, a.min_char_freq)
        tok_meta = {'kind': 'char', 'vocab': tok.vocab}
    else:
        tok = BPE.load(a.tokenizer)
        print("  토크나이저 {} · vocab {:,}".format(a.tokenizer, len(tok.vocab)))
        train_data, val_data, cpt = load_episodes(a.data, tok, a.val_every)
        tok_meta = {'kind': 'bpe', 'merges': tok.merges, 'vocab': tok.vocab}

    vocab_size = len(tok.vocab)
    tps = a.batch_size * a.block_size * a.grad_accum      # 옵티마이저 스텝당 토큰
    if a.max_iters is None:
        raw = a.epochs * len(train_data) / tps
        # eval_interval 배수로 올림 — run 02의 "마지막 100스텝 미평가" 버그 방지
        a.max_iters = int(math.ceil(raw / a.eval_interval) * a.eval_interval)
    epochs = a.max_iters * tps / len(train_data)
    print("  train {:,} / val {:,} 토큰 · {:.2f}자/토큰 · {:.2f} epoch · {:.1f}초\n".format(
        len(train_data), len(val_data), cpt, epochs, time.time() - t_load))

    if torch.is_tensor(train_data):                    # 옛 경로와 형식을 맞춘다
        train_data, val_data = train_data.numpy(), val_data.numpy()

    # val은 **매번 같은 구간**을 본다. 무작위로 뽑으면 모델이 나아져도 뽑기 운에
    # 따라 값이 오르내려, 개선폭이 그 노이즈보다 작아지는 순간 조기종료가 오탐한다.
    # (run22 실측: 연속 eval 간 변동폭 중앙값 0.042 — 후반 개선폭과 같은 크기다)
    # 창 수는 학습 배치가 아니라 --val-batch-size로 정한다. 배치를 따르면 GPU를 바꿀 때 val 창이 달라져 값이 튄다
    # (run28: Kaggle 배치 2 = 창 40개, Modal H100 배치 8 = 창 160개 → 같은 6,412 체크포인트가 2.982 vs 3.085).
    _vb = a.val_batch_size or a.batch_size
    _TB = a.trav_block or a.block_size
    _val_rng = np.random.default_rng(1234)
    _val_ix = [_val_rng.integers(0, len(val_data) - _TB - 1, size=_vb)
               for _ in range(a.eval_iters)]
    _val_k = [0]

    # ── 훈련 배치: 셔플 순회 (복원 추출이 아니다)
    # 무작위 복원 추출(np.random.randint)은 1 epoch를 돌아도 코퍼스의 e^-1 = 37%를
    # 한 번도 안 본다. run22(1.22 epoch)는 29.5%를 못 봤다. 창을 겹치지 않게 잘라
    # 순서를 섞어 순회하면 매 epoch 전부를 정확히 한 번씩 본다.
    # epoch마다 시작 오프셋을 무작위로 밀어 창 경계가 고정되지 않게 한다.
    # (epoch 번호, 창 포인터)를 last.pt에 저장해 --resume 시 이어간다.
    _n_win = (len(train_data) - 1) // _TB - 1
    _trav = {'epoch': 0, 'ptr': 0, 'order': None, 'off': 0}

    def _new_epoch(ep):
        rng = np.random.default_rng(SEED_TRAV + ep)
        _trav['epoch'], _trav['ptr'] = ep, 0
        _trav['off'] = int(rng.integers(0, _TB))
        _trav['order'] = rng.permutation(_n_win)

    if a.trav_ptr:
        _new_epoch(0)
        _trav['ptr'] = a.trav_ptr

    # ── 감쇠 구간 데이터 섞기 (--decay-data, --decay-mix)
    # 평평한 구간은 원래 순회 그대로 — 감쇠 시작 전까지는 이 블록이 아무 일도 안 한다.
    # 감쇠 구간에서는 창 슬롯마다 어느 쪽에서 뽑을지 슬롯 번호로 정한다: floor((s+1)m) > floor(s·m)이면 고품질.
    # 난수를 쓰지 않으니 비율이 정확히 m이고, 모든 rank가 같은 판단을 내리며, --resume 뒤에도 그대로 이어진다.
    # 고품질 쪽도 겹치지 않는 창을 섞어 순회한다. 위치는 last.pt의 trav['hq']에 저장한다.
    # 창 단위는 --trav-block이 아니라 문맥 길이다: 감쇠 파일은 문맥을 바꿀 때 같이 바뀌어 처음부터 순회하므로
    # 2048 순회를 이을 필요가 없고, 2048 단위로 4096을 읽으면 창이 겹쳐 긴 글의 일부를 못 보고 일부는 두 번 본다.
    _dec_start = int(a.max_iters * (1 - a.decay_frac))
    _now = [0]
    _hq = None
    if a.decay_data and a.decay_mix > 0:
        _hd = (np.load(a.decay_data, mmap_mode='r') if a.decay_data.endswith('.npy')
               else np.memmap(a.decay_data, dtype=np.uint16, mode='r'))
        _hq = {'data': _hd, 'n_win': (len(_hd) - 1) // a.block_size - 1,
               'epoch': 0, 'ptr': 0, 'order': None, 'off': 0, 'slot': 0}
        print("  감쇠 구간 데이터: {} · {:,} 토큰 · 비율 {:.0%} · step {}부터".format(
            a.decay_data, len(_hd), a.decay_mix, _dec_start))

    def _hq_epoch(ep):
        rng = np.random.default_rng(SEED_TRAV + 100000 + ep)
        _hq['epoch'], _hq['ptr'] = ep, 0
        _hq['off'] = int(rng.integers(0, a.block_size))
        _hq['order'] = rng.permutation(_hq['n_win'])

    def _hq_key():
        # 감쇠 파일 식별자 = 폴더/파일 이름. p1_tok/tokens_train.bin과 p2_tok/tokens_train.bin처럼 파일 이름이 같아도 구별된다.
        return '/'.join(os.path.normpath(a.decay_data).split(os.sep)[-2:])

    def _same_hq(saved, saved_block):
        # 창 개수가 저장돼 있으면 그것도 맞아야 같은 파일(문맥 길이가 바뀌어도 다르게 본다).
        # 옛 체크포인트(파일 이름만, 창 개수 없음)는 파일 이름만 비교한다.
        if 'n_win' in saved and saved['n_win'] != _hq['n_win']:
            return False
        if saved.get('ptr', 0) >= _hq['n_win']:                   # 이 파일에는 없는 위치 — 다른 파일이다
            return False
        if 'n_win' not in saved and saved_block != a.block_size:  # 옛 형식: 문맥이 바뀌었으면 감쇠 파일도 바뀐 것
            return False
        path = saved.get('path')
        if path is None:
            return True
        return path == _hq_key() if '/' in path else path == os.path.basename(a.decay_data)

    def _trav_state():
        st = {'epoch': _trav['epoch'], 'ptr': _trav['ptr']}
        if _hq is not None:
            st['hq'] = {'epoch': _hq['epoch'], 'ptr': _hq['ptr'], 'slot': _hq['slot'],
                        'path': _hq_key(), 'n_win': _hq['n_win']}
        return st

    def _mixed_windows():
        """감쇠 구간: 이 rank 몫의 창을 [(토큰 배열, 시작 위치)]로. 모든 rank가 두 포인터를 같은 폭으로 민다."""
        step = a.batch_size * world
        if _trav['order'] is None or _trav['ptr'] + step > _n_win:
            _new_epoch(_trav['epoch'] + (0 if _trav['order'] is None else 1))
        if _hq['order'] is None or _hq['ptr'] + step > _hq['n_win']:
            _hq_epoch(_hq['epoch'] + (0 if _hq['order'] is None else 1))
        out = []
        for g in range(step):
            s = _hq['slot'] + g
            if math.floor((s + 1) * a.decay_mix) > math.floor(s * a.decay_mix):
                d, i = _hq['data'], int(_hq['order'][_hq['ptr']]) * a.block_size + _hq['off']
                _hq['ptr'] += 1
            else:
                d, i = train_data, int(_trav['order'][_trav['ptr']]) * _TB + _trav['off']
                _trav['ptr'] += 1
            if rank * a.batch_size <= g < (rank + 1) * a.batch_size:
                out.append((d, i))
        _hq['slot'] += step
        return out

    def _win(d, i, L):
        # 창 시작은 _TB 단위 순회에서 오고, 읽는 길이 L은 그보다 길 수 있다(4096 문맥 + 2048 순회).
        # 그때 파일 끝을 넘지 않게 시작을 당긴다. L == _TB면 원래 범위 안이라 아무 일도 안 한다.
        i = min(int(i), len(d) - L - 1)
        return d[i:i + L], d[i + 1:i + L + 1]

    def get_batch(split):
        if split == 'train' and _hq is not None and _now[0] >= _dec_start:
            xy = [_win(d, i, a.block_size) for d, i in _mixed_windows()]
            x = np.stack([u for u, _ in xy]).astype(np.int64)
            y = np.stack([v for _, v in xy]).astype(np.int64)
            return (torch.from_numpy(x).to(device), torch.from_numpy(y).to(device))
        if split == 'val':
            d, ix = val_data, _val_ix[_val_k[0] % len(_val_ix)]
            _val_k[0] += 1
        elif split == 'train-eval':                        # 측정용 — 순회를 소비하지 않는다
            d = train_data
            ix = np.random.randint(len(d) - a.block_size - 1, size=a.batch_size)
        else:
            d = train_data
            step = a.batch_size * world                    # 모든 rank가 같은 포인터를 같은 폭으로 민다
            if _trav['order'] is None or _trav['ptr'] + step > _n_win:
                _new_epoch(_trav['epoch'] + (0 if _trav['order'] is None else 1))
            base_ = _trav['ptr'] + rank * a.batch_size     # rank r은 자기 조각만 읽는다
            w = _trav['order'][base_:base_ + a.batch_size]
            _trav['ptr'] += step
            ix = w * _TB + _trav['off']
        L = _TB if split == 'val' else a.block_size          # val은 문맥을 늘려도 같은 창 길이로 잰다
        xy = [_win(d, i, L) for i in ix]
        x = np.stack([u for u, _ in xy]).astype(np.int64)
        y = np.stack([v for _, v in xy]).astype(np.int64)
        return (torch.from_numpy(x).to(device), torch.from_numpy(y).to(device))

    # ── 모델
    cfg = dict(n_layer=a.n_layer, n_embd=a.n_embd, n_head=a.n_head,
               block_size=a.block_size, vocab_size=vocab_size,
               head_bias=a.head_bias, arch=a.arch)
    if a.arch == 'v2' and a.n_kv_head:
        cfg['n_kv_head'] = a.n_kv_head
    if a.qk_norm:
        cfg['qk_norm'] = True
    if a.untie:
        cfg['tie_emb'] = False
    if a.z_loss > 0:
        cfg['z_loss'] = a.z_loss
    # cfg에 arch를 넣어두면 04_generate.py 등이 체크포인트만 보고 클래스를 고를 수 있다.
    # 구 체크포인트(run 01~09)는 키가 없으므로 v1으로 읽힌다.
    Model = GPTv2 if a.arch == 'v2' else GPT
    model = Model(cfg, a.dropout).to(device)
    n_params = sum(q.numel() for q in model.parameters())
    # 훈련 스텝 전용 컴파일 래퍼. 파라미터는 model과 공유하므로 저장·eval은 model을 그대로 쓴다.
    train_model = model
    if ddp:
        train_model = nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank] if device.startswith('cuda') else None)
    if a.compile and device.startswith('cuda'):
        train_model = torch.compile(train_model)
    if a.compile and not device.startswith('cuda'):
        print("--compile은 CUDA에서만 켠다 (MPS 무시)")
    n_emb = vocab_size * a.n_embd * (2 if a.untie else 1)

    # Decision.md: 임베딩·LayerNorm은 weight decay 제외. 지금까지는 dim()>=2 조건이
    # 임베딩(vocab x C)을 decay 그룹에 넣고 있었다 — 문서와 코드 불일치.
    # (nanoGPT는 임베딩도 decay한다. 어느 쪽이 나은지는 실측이 없고, 문서를 따른다.)
    decay = [q for n, q in model.named_parameters() if q.dim() >= 2 and 'tok_emb' not in n]
    nodecay = [q for n, q in model.named_parameters() if q.dim() < 2 or 'tok_emb' in n]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': 0.1},
                             {'params': nodecay, 'weight_decay': 0.0}],
                            lr=a.lr, betas=(0.9, 0.95))

    start_iter, best, bad = 0, 1e9, 0
    if a.init:
        # 이어서 사전학습. 문맥을 늘릴 때 쓴다(256 -> 512).
        # v2의 freqs_cis는 등록 버퍼라 state_dict에 들어 있다. 그대로 로드하면
        # 새로 만든 긴 표가 짧은 표로 덮여 버리므로 빼고 넣는다.
        src = torch.load(a.init, map_location=device, weights_only=False)
        old_T = src['cfg']['block_size']
        sd = {k: v for k, v in src['model'].items() if 'freqs_cis' not in k}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if unexpected or any('freqs_cis' not in k for k in missing):
            raise SystemExit("가중치가 안 맞는다. 구조를 확인할 것:\n"
                             "  missing={}\n  unexpected={}".format(missing, unexpected))
        print("이어서 사전학습: {}".format(a.init))
        print("  문맥 {} -> {}{}".format(
            old_T, a.block_size,
            "  (RoPE 재계산 · 새 파라미터 0개)" if a.arch == 'v2' else ""))
        print("  optimizer는 새로 시작 · best val은 이 런에서 다시 잡는다\n")
    if a.resume and os.path.exists('{}/last.pt'.format(OUT)):
        # CPU로 읽는다. GPU로 바로 읽으면 load_state_dict가 모델·옵티마이저에 복사한 뒤에도 ck가 원본을
        # 쥐고 있어 같은 내용이 GPU에 두 벌 — 400M은 옵티마이저 포함 4.75GB라 T4 15GB에서 OOM (run28 2회차).
        # optimizer.load_state_dict는 상태를 파라미터가 있는 장치로 알아서 옮긴다.
        ck = torch.load('{}/last.pt'.format(OUT), map_location='cpu',
                        weights_only=False)
        # RoPE 표(freqs_cis)는 문맥 길이로 정해지는 버퍼라 빼고 읽는다 — 문맥을 늘려 재개해도(2048→4096)
        # 가중치·옵티마이저는 그대로 이어진다. 그 밖에 하나라도 안 맞으면 멈춘다.
        sd = {k: v for k, v in ck['model'].items() if 'freqs_cis' not in k}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if unexpected or any('freqs_cis' not in k for k in missing):
            raise SystemExit("last.pt 가중치가 안 맞는다:\n  missing={}\n  unexpected={}".format(missing, unexpected))
        if ck['cfg']['block_size'] != a.block_size:
            print("  문맥 {} -> {} (RoPE 재계산, 옵티마이저·순회 유지)".format(ck['cfg']['block_size'], a.block_size))
        opt.load_state_dict(ck['optimizer'])
        start_iter, best = ck['iter'] + 1, ck['best_val']
        if ck.get('trav'):                              # 셔플 순회 위치 복원
            _new_epoch(ck['trav']['epoch']); _trav['ptr'] = ck['trav']['ptr']
            print("  순회 복원: epoch {} · 창 {:,}/{:,}".format(
                _trav['epoch'], _trav['ptr'], _n_win))
            same_hq = _hq is not None and bool(ck['trav'].get('hq')) and _same_hq(ck['trav']['hq'], ck['cfg']['block_size'])
            if _hq is not None and ck['trav'].get('hq') and not same_hq:
                print("  감쇠 데이터가 바뀜 ({} -> {}) — 새 파일은 처음부터 순회".format(
                    ck['trav']['hq'].get('path'), _hq_key()))
            if same_hq:
                _hq_epoch(ck['trav']['hq']['epoch'])
                _hq['ptr'], _hq['slot'] = ck['trav']['hq']['ptr'], ck['trav']['hq']['slot']
                print("  감쇠 데이터 순회 복원: epoch {} · 창 {:,}/{:,}".format(
                    _hq['epoch'], _hq['ptr'], _hq['n_win']))
        if a.reset_best:
            print("재개: step {}부터 (best 기준 재설정 — 옛 값 {:.4f} 버림)\n".format(
                start_iter, best))
            best = 1e9
        else:
            print("재개: step {}부터 (best val {:.4f})\n".format(start_iter, best))
        del ck                                          # CPU 사본도 바로 놓는다

    print("[{}] 모델 {:.2f}M · {}층 {}차원 {}헤드 · 임베딩 {:.1f}% · 문맥 {}토큰({:.0f}자) · {}".format(
        a.arch, n_params / 1e6, a.n_layer, a.n_embd, a.n_head,
        n_emb / n_params * 100, a.block_size, a.block_size * cpt, device))
    print("{:,} 스텝 · eval {}마다({}배치) · 스냅샷 {}마다 · 토큰/파라미터 {:.2f}".format(
        a.max_iters, a.eval_interval, a.eval_iters, a.snap_interval,
        a.max_iters * tps / n_params))
    print("=" * 76)

    # ── 훈련
    @torch.no_grad()
    def evaluate():
        model.eval()
        out = {}
        for split in ['train', 'val']:
            L = torch.zeros(a.eval_iters)
            for k in range(a.eval_iters):
                L[k] = model(*get_batch('train-eval' if split == 'train' else split))[1].item()
            out[split] = L.mean().item()
        model.train()
        if device == 'mps':
            torch.mps.empty_cache()
        return out

    def sample(prompt, n=110, temp=0.8):
        ids = tok.encode(prompt) or [tok.eot_id]
        model.eval()
        o = model.generate(torch.tensor([ids], device=device), n, temperature=temp)
        model.train()
        return tok.decode(o[0].tolist())

    def lr_at(i):
        if i < a.warmup:
            return a.lr * i / a.warmup
        if a.schedule == 'wsd':
            # warmup → stable(평평) → decay(마지막 decay_frac 구간에서 --decay-shape 모양으로 하강).
            # 평평한 구간이 길어서 --resume이나 max_iters 연장이 스케줄을 안 깨뜨린다.
            if i < _dec_start:
                return a.lr
            r = (i - _dec_start) / max(1, a.max_iters - _dec_start)
            if a.decay_shape == '1-sqrt':
                return a.min_lr + (a.lr - a.min_lr) * (1 - math.sqrt(r))
            return a.lr + (a.min_lr - a.lr) * r
        r = (i - a.warmup) / max(1, a.max_iters - a.warmup)
        return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * r))

    base = dict(cfg=cfg, tokenizer=tok_meta, chars_per_token=cpt)
    hist, t0, ema = [], time.time(), None
    bar = Progress(a.max_iters, mode=a.progress if master else 'off',
                   plain_every=a.progress_every, start=start_iter)

    # 진행 막대는 사람이 보는 것, train.log는 나중에 되짚는 것 — 둘을 나눈다.
    # 터미널에서 직접 돌려도 로그가 남으므로 진행 상황을 따로 확인할 수 있다.
    logf = open('{}/train.log'.format(OUT), 'a', encoding='utf-8') if master else None

    def say(text):
        if not master:
            return
        bar.write(text)
        logf.write(text + "\n")
        logf.flush()

    def shared(flag):
        """rank 0의 판단(조기종료·시간 한도)을 모두에게. 한쪽만 break하면 나머지가 all-reduce에서 영원히 기다린다."""
        if not ddp:
            return flag
        t = torch.tensor([1 if flag else 0], device=device if device.startswith('cuda') else 'cpu')
        dist.broadcast(t, 0)
        return bool(t.item())

    say("# {} · {} · {:.2f}M · {}층 {}차원 · vocab {:,} · {:,}스텝 {:.2f}epoch".format(
        time.strftime("%Y-%m-%d %H:%M"), a.run, n_params / 1e6,
        a.n_layer, a.n_embd, vocab_size, a.max_iters, epochs))

    last_save = time.time()
    time_up = False
    for it in range(start_iter, a.max_iters + 1):
        lr = lr_at(it)
        for g in opt.param_groups:
            g['lr'] = lr

        if it % a.eval_interval == 0:
            stop = False
            if master:
                L = evaluate()
                hist.append((it, L['train'], L['val']))
                say("\nstep {:>5}  train {:.4f}  val {:.4f}  (ppl {:>6.1f})  "
                    "글자당 {:.4f}  격차 {:+.4f}  {:.1f}분".format(
                        it, L['train'], L['val'], math.exp(L['val']),
                        L['val'] / cpt, L['val'] - L['train'],
                        (time.time() - t0) / 60))
                say("  -> " + repr(sample('그는')))

                # ⚠️ best를 **먼저** 갱신하고 last.pt를 저장한다.
                #    순서가 반대면 last.pt의 best_val이 한 박자 낡아,
                #    --resume 시 낡은 기준으로 판정해 진짜 best.pt를 덮어쓴다.
                #    (run14 실측: last.pt 3.4580 vs 실제 best 3.3937)
                if L['val'] < best:
                    best, bad = L['val'], 0
                    torch.save({**base, 'model': model.state_dict(),
                                'val': best, 'iter': it}, '{}/best.pt'.format(OUT))
                else:
                    bad += 1
                # ⚠️ 저장을 break보다 **먼저** 한다. 순서를 바꾸면 조기종료가 걸린
                #    마지막 구간이 통째로 날아간다 (run22 실측: 9,500 -> 9,000).
                torch.save({**base, 'model': model.state_dict(),
                            'optimizer': opt.state_dict(), 'iter': it,
                            'best_val': best,
                            'trav': _trav_state()},
                           '{}/last.pt'.format(OUT))
                if bad >= a.patience:
                    say("\n[early stop] val이 {}회 연속 개선 없음".format(a.patience))
                    stop = True
                if it > 0 and it % a.snap_interval == 0:
                    torch.save({**base, 'model': model.state_dict(), 'iter': it,
                                'val': L['val']}, '{}/snap_{}.pt'.format(OUT, it))
            if shared(stop):
                break

        if it >= a.max_iters:
            break

        # 기울기 누적 — 미니배치 grad_accum개를 모아 한 번 밟는다.
        # loss를 1/grad_accum로 나누는 이유: backward()는 기울기를 **더한다**.
        # 나누지 않으면 실효 배치가 커진 게 아니라 학습률이 grad_accum배가 된 셈이 된다.
        _now[0] = it
        opt.zero_grad(set_to_none=True)
        tot = torch.zeros((), device=device)        # 장치에서 누적 — 동기화는 스텝 끝에 한 번
        for m_ in range(accum_local):
            xb, yb = get_batch('train')
            # DDP는 backward마다 grad를 all-reduce한다. 마지막 마이크로배치에서만 하도록 no_sync.
            sync = (not ddp) or (m_ == accum_local - 1)
            ctx = train_model.no_sync() if (ddp and not sync) else _nullctx()
            with ctx, torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
                _, loss = train_model(xb, yb)
            if use_amp:
                scaler.scale(loss / accum_local).backward()
            else:
                (loss / accum_local).backward()
            tot += loss.detach() / accum_local
        if ddp:
            dist.all_reduce(tot, op=dist.ReduceOp.AVG)   # 로그용 loss는 GPU 평균
        if use_amp:
            scaler.unscale_(opt)                    # clip은 원래 스케일에서
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if use_amp:
            scaler.step(opt); scaler.update()
        else:
            opt.step()

        tot = tot.item()
        ema = tot if ema is None else 0.98 * ema + 0.02 * tot
        if master and a.save_minutes and time.time() - last_save > a.save_minutes * 60:
            torch.save({**base, 'model': model.state_dict(),
                        'optimizer': opt.state_dict(), 'iter': it, 'best_val': best,
                        'trav': _trav_state()},
                       '{}/last.pt'.format(OUT))
            last_save = time.time()
        at_stop = bool(a.stop_at) and it + 1 >= a.stop_at        # 다음 --resume이 정확히 stop_at부터
        if shared(at_stop or (bool(a.max_minutes) and time.time() - t0 > a.max_minutes * 60)):
            if master:
                torch.save({**base, 'model': model.state_dict(),
                            'optimizer': opt.state_dict(), 'iter': it, 'best_val': best,
                            'trav': _trav_state()},
                           '{}/last.pt'.format(OUT))
            time_up = True
            break
        # MPS 캐싱 할당자는 텐서 모양이 바뀔 때마다 블록을 새로 잡고 옛것을 잘 재활용
        # 못 한다. 길이 버킷팅처럼 모양이 계속 바뀌면 캐시가 물리 메모리를 넘어
        # 스왑에 빠진다 (run24 실측: 22M 모델이 GPU 17GB, 2.7 -> 77 s/step).
        # 50스텝마다 비운다. 재할당 비용은 스텝당 수 ms — 스왑보다 천 배 싸다.
        if device == 'mps' and (it + 1) % 50 == 0:
            torch.mps.empty_cache()
        bar.update(it + 1, loss="{:.3f}".format(ema),
                   lr="{:.1e}".format(lr),
                   ep="{:.2f}".format((it + 1) * tps / len(train_data)))

    bar.close()
    mins = (time.time() - t0) / 60
    if ddp:
        # destroy_process_group()은 **양쪽 rank가 같이** 불러야 끝난다. 한쪽만 부르면 상대가 끝내기를
        # 기다리다 NCCL 워치독에 SIGABRT로 죽고 torchrun이 실패로 끝난다 (PyTorch 2.11 · T4x2 실측:
        # dx_linear_1e1은 학습·저장을 정상으로 마친 뒤 rank1만 죽었다. run28은 노트북이 종료 코드를
        # 안 봐서 드러나지 않았을 뿐, 세션마다 끝에서 8~20분을 이 대기로 버렸다).
        # 아래 sample()은 DDP 래퍼가 아니라 원본 model을 쓰므로 여기서 닫아도 된다.
        dist.barrier()
        dist.destroy_process_group()
        if not master:
            return
    if time_up:
        why = '--stop-at {}'.format(a.stop_at) if a.stop_at and it + 1 >= a.stop_at else '시간 한도 {:.0f}분'.format(a.max_minutes)
        say("{} · step {}에서 last.pt 저장 후 종료 (best val {:.4f}) · --resume으로 이어감".format(
            why, it, best))
        logf.close()
        return
    say("=" * 76)
    say("완료 · best val {:.4f} (ppl {:.1f}, 글자당 {:.4f}) · {:.1f}분".format(
        best, math.exp(best), best / cpt, mins))

    # ── manifest
    rows = "\n".join("| {} | {:.4f} | {:.4f} | {:.1f} | {:.4f} | {:+.4f} |".format(
        i, t, v, math.exp(v), v / cpt, v - t) for i, t, v in hist)
    open('{}/manifest.md'.format(OUT), 'w', encoding='utf-8').write(
        MANIFEST.format(
            run=a.run, data=a.data, tokz=a.tokenizer, V=vocab_size, cpt=cpt, arch=a.arch,
            ntr=len(train_data), nva=len(val_data), ep=epochs, ve=a.val_every,
            P=n_params / 1e6, embp=n_emb / n_params * 100,
            C=a.n_embd, L=a.n_layer, H=a.n_head, T=a.block_size,
            ctx=a.block_size * cpt, do=a.dropout,
            tpp=a.max_iters * tps / n_params,
            lr=a.lr, mlr=a.min_lr, wu=a.warmup, sched=a.schedule, B=a.batch_size,
            ei=a.eval_interval, en=a.eval_iters, dev=device, mins=mins,
            best=best, bppl=math.exp(best), bpc=best / cpt,
            rows=rows, si=a.snap_interval))
    print("manifest: {}/manifest.md".format(OUT))

    say("\n=== 여러 프롬프트 ===")
    # 코퍼스(도서: 자연과학·기술과학·문학·역사 + 한/영 위키)를 고루 찔러본다.
    # `[성좌`는 run02~03 웹소설 시절 잔재라 지금은 <unk> 범벅만 나온다.
    for pr in ["그는", "빛의 속도는", "조선", "The "]:
        say("\n[{!r}]\n  {!r}".format(pr, sample(pr, 180)))
    logf.close()


MANIFEST = """# {run}

## 데이터
- `{data}`
- 토크나이저: `{tokz}` (vocab {V:,}, {cpt:.3f}자/토큰)
- train {ntr:,} / val {nva:,} 토큰 · **{ep:.2f} epoch**
- val 분할: 분류별 층화 추출 ({ve}편마다 1편)

## 모델
| | |
|---|---|
| 파라미터 | {P:.2f}M (임베딩 {embp:.1f}%) |
| 아키텍처 | **{arch}** |
| n_embd / n_layer / n_head | {C} / {L} / {H} |
| block_size | {T}토큰 = {ctx:.0f}자 |
| dropout | {do} |
| weight tying | 사용 |
| 토큰/파라미터 | {tpp:.2f} |

## 훈련
| | |
|---|---|
| 스크립트 | `src/train_gpt.py` |
| lr | {lr} -> {mlr} (warmup {wu} + {sched}) |
| batch x block | {B} x {T} |
| eval | {ei}스텝마다 {en}배치 |
| 장비 | {dev} |
| 소요 | {mins:.1f}분 |
| **best val** | **{best:.4f} (ppl {bppl:.1f})** |
| **글자당 loss** | **{bpc:.4f}** <- 토크나이저가 다른 런과 비교할 땐 이 값 |

## 결과
| step | train | val | ppl | 글자당 | 격차 |
|---|---|---|---|---|---|
{rows}

## 체크포인트
- `best.pt` — val 최저 (배포·생성용)
- `last.pt` — 최종 (optimizer 포함, `--resume`으로 재개)
- `snap_*.pt` — {si}스텝마다 (학습 과정 비교용)
"""


if __name__ == '__main__':
    main()
