"""
SFT (Supervised Fine-Tuning) — 사전학습 모델에 "질문에 답하는 형식"을 얹는다

    .venv/bin/python -u src/train_sft.py \
        --init runs/04_260901_pre-trained_6.1M/best.pt \
        --run 05_260901_sft_6.3M

────────────────────────────────────────────────────────────────
사전학습과 다른 점은 사실상 하나 — loss masking
────────────────────────────────────────────────────────────────
  사전학습:  모든 토큰에 loss
  SFT:       **답변 토큰에만** loss

질문에도 loss를 걸면 모델이 "질문을 생성하는 법"을 배운다.
우리가 원하는 건 질문이 주어졌을 때 답하는 것이다.

시퀀스 형식:
    <|user|> 질문토큰 <|assistant|> 답변토큰 <|endoftext|>
    [--------- 마스킹 ---------][------- loss 계산 -------]

────────────────────────────────────────────────────────────────
모델을 두 군데 늘려야 한다
────────────────────────────────────────────────────────────────
① **vocab 5,366 -> 5,368** (`<|user|>`, `<|assistant|>` 추가)
   새 토큰은 **맨 뒤에** 붙인다. 기존 id가 하나라도 밀리면
   사전학습된 임베딩이 통째로 어긋난다.

② **pos_emb 128 -> 512**
   SFT 답변이 중앙값 306토큰이라 128로는 쌍의 18.6%만 담긴다. 512면 96.2%.

   0~127행은 **그대로 둔다.** 사전학습에서는 창이 임의 위치에서 시작해
   128개 위치가 모두 동등하게 학습되지만, SFT는 **매 예제가 위치 0에서 시작**하므로
   앞쪽 위치가 가장 많이 쓰인다. 이미 잘 학습된 것을 보간으로 늘려 훼손하면 손해다.
   128~511행만 새로 만들고 SFT 중에 학습시킨다.
"""
import argparse
import contextlib
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe import BPE                                            # noqa: E402
from progress import Progress                                  # noqa: E402
from train_gpt import GPT                                      # noqa: E402
from model_v2 import GPTv2                                     # noqa: E402
from model_moe import GPTv2MoE                                 # noqa: E402

USER, ASSIST = "<|user|>", "<|assistant|>"
TOOL, RESULT, END = "<|tool|>", "<|result|>", "<|end|>"          # 도구 SFT (notes/24 §5, harness/TOOL_FORMAT.md)
IGNORE = -100


# ─────────────────────────────────────────── 모델 확장
def grow_vocab(model, n_new):
    """임베딩 표 뒤에 행을 추가한다. weight tying이라 출력층도 함께 커진다."""
    emb = model.tok_emb.weight.data
    V, C = emb.shape
    new = torch.empty(V + n_new, C, dtype=emb.dtype, device=emb.device)
    new[:V] = emb
    new[V:].normal_(0.0, 0.02)
    model.tok_emb = nn.Embedding(V + n_new, C).to(emb.device)
    model.tok_emb.weight.data = new

    has_bias = model.head.bias is not None
    bias = model.head.bias.data.clone() if has_bias else None
    model.head = nn.Linear(C, V + n_new, bias=has_bias).to(emb.device)
    model.head.weight = model.tok_emb.weight              # 다시 묶는다
    if has_bias:
        model.head.bias.data[:V] = bias
        model.head.bias.data[V:] = 0.0
    return model


def grow_positions(model, new_T):
    """위치 임베딩을 늘린다 (v1 전용). 학습된 0~T-1행은 보존하고 뒤만 새로 만든다.

    **v2(RoPE)는 이 함수가 필요 없다.** 위치가 표가 아니라 함수라
    `model.grow_positions(new_T)`가 주파수를 다시 계산하면 끝이고 새 파라미터가 0개다.
    """
    pos = model.pos_emb.weight.data
    T, C = pos.shape
    if new_T <= T:
        return model
    new = torch.empty(new_T, C, dtype=pos.dtype, device=pos.device)
    new[:T] = pos
    # 마지막 학습된 행 주변에서 출발시킨다. 무작위보다 초반이 안정적이고,
    # 전부 같은 값이면 먼 위치를 구분 못 하므로 잡음을 섞는다.
    new[T:] = pos[-1].unsqueeze(0) + 0.02 * torch.randn(new_T - T, C, device=pos.device)
    model.pos_emb = nn.Embedding(new_T, C).to(pos.device)
    model.pos_emb.weight.data = new
    model.block_size = new_T
    for blk in model.blocks:                              # causal mask도 키운다
        for h in blk.attn.heads:
            h.register_buffer('tril', torch.tril(torch.ones(new_T, new_T, device=pos.device)))
    return model


# ─────────────────────────────────────────── 데이터
def turns_of(p):
    """단일 턴({question, answer})과 다중 턴({turns:[{q,a},...]})을 같은 모양으로."""
    if 'turns' in p:
        return [(t['q'], t['a']) for t in p['turns']]
    return [(p['question'], p['answer'])]


def _encode_think_ans(think_s, ans_s, tok, eot, special, think_mode='off'):
    """답변 구간을 인코딩한다.

    think_mode='off' (기본):  a [eot]
    think_mode='adaptive':
      - think가 있으면:   <|think|> \n think \n <|end|> \n answer <|endoftext|>
      - think가 비어있으면: <|think|> <|end|> answer <|endoftext|>  (Auto Thinking OFF)
    """
    if think_mode == 'adaptive' and special and 'think' in special and 'end' in special:
        tid, eid = special['think'], special['end']
        th = (think_s or '').strip()
        if th:
            seq = [tid] + tok.encode('\n' + th + '\n') + [eid] + tok.encode('\n' + ans_s) + [eot]
        else:
            seq = [tid, eid] + tok.encode(ans_s) + [eot]
        return seq, list(seq)
    a = tok.encode(ans_s)
    return a + [eot], a + [eot]


def _encode_tool_turn(q_s, call_s, res_s, a_s, tok, uid, aid, eot, special, tool_mode, think_s='', think_mode='off'):
    """도구 1턴을 (token_ids, loss_targets)로 인코딩한다.

        <|user|> q <|assistant|> <|tool|> name ␣args <|end|> <|result|> result <|end|> [<|think|>...<|end|>] a <|endoftext|>

      loss          auto            forced (도식: 분류기가 고르고 하네스가 써 넣는다)
      <|tool|>name  O (도구 선택)    X (하네스가 씀)
      ␣args <|end|> O               calc만 O (Sub Model 역할: 말로 쓴 식 → 12*34), 나머지 X
      결과 구간     X               X   ← 하네스가 넣는 구간. loss를 걸면 결과를 지어내는 법을 배운다
      답(+think)    O               O

    이름과 인자를 **따로** 인코딩한다: 하네스가 [tool]+encode(name)까지 넣고 모델이 이어 쓰는
    경계가 훈련과 추론에서 같은 토큰 경계가 되도록 (harness/TOOL_FORMAT.md).
    """
    t = special
    name, _, arg = call_s.partition(' ')
    q, res = tok.encode(q_s), tok.encode(res_s)
    nm = tok.encode(name)
    ar = (tok.encode(' ' + arg) if arg else []) + [t['end']]
    a_ids, a_tgt = _encode_think_ans(think_s, a_s, tok, eot, special, think_mode)
    turn_ids = [uid] + q + [aid] + [t['tool']] + nm + ar + [t['result']] + res + [t['end']] + a_ids
    head = [t['tool']] + nm if tool_mode == 'auto' else [IGNORE] * (1 + len(nm))
    args = ar if (tool_mode == 'auto' or name == 'calc') else [IGNORE] * len(ar)
    turn_tgt = ([IGNORE] * (1 + len(q) + 1) + head + args
                + [IGNORE] * (1 + len(res) + 1) + a_tgt)
    return turn_ids, turn_tgt


def _encode_bridge_steps(q_s, steps, ans_s, tok, uid, aid, eot, special, tool_mode, think_mode='off'):
    """2단 이상 도구 연결(b3_bridge: search→search, search→calc)을 인코딩한다."""
    t = special
    q = tok.encode(q_s)
    ids = [uid] + q + [aid]
    tgt = [IGNORE] * len(ids)
    last_had_think = False
    for st in steps:
        call_s = (st.get('call') or '').strip()
        res_s = str(st.get('result') or '')
        name, _, arg = call_s.partition(' ')
        nm = tok.encode(name)
        ar = (tok.encode(' ' + arg) if arg else []) + [t['end']]
        res = tok.encode(res_s)
        head = [t['tool']] + nm if tool_mode == 'auto' else [IGNORE] * (1 + len(nm))
        args = ar if (tool_mode == 'auto' or name == 'calc') else [IGNORE] * len(ar)
        ids += [t['tool']] + nm + ar + [t['result']] + res + [t['end']]
        tgt += head + args + [IGNORE] * (1 + len(res) + 1)
        th = (st.get('think') or '').strip()
        if think_mode == 'adaptive' and 'think' in t and 'end' in t and th:
            th_seq = [t['think']] + tok.encode('\n' + th + '\n') + [t['end']]
            ids += th_seq
            tgt += list(th_seq)
            last_had_think = True
        else:
            last_had_think = False
    final_a = tok.encode(('\n' if last_had_think else '') + ans_s) + [eot]
    ids += final_a
    tgt += list(final_a)
    return ids, tgt


def build(pairs, tok, uid, aid, eot, block, verbose=True, pad_to=None, special=None,
          tool_mode='auto', think_mode='off'):
    """(x, y) 배열을 만든다. y의 마스킹된 자리는 IGNORE.

    다중 턴은 턴을 이어붙이고 **답변마다 따로** 마스크를 잡는다:

        [uid] q1 [aid] a1 [eot] [uid] q2 [aid] a2 [eot]
              ~~~~~~~~  ^^^^^^^       ~~~~~~~~  ^^^^^^^
              무시       학습          무시       학습

    질문을 무시하는 이유는 단일 턴과 같다 — 질문을 생성하는 법이 아니라
    **답하는 법**을 배워야 한다. 2턴째 질문도 마찬가지로 무시한다.
    `turns` 안에 `{q, call, result, a}` 턴이 섞여 있어도 `_encode_tool_turn`으로
    일반 턴과 한 대화 안에서 혼합 인코딩한다.
    """
    X, Y, skipped = [], [], 0
    n_multi = n_tool = n_bridge = n_sys = n_sys_drop = n_th_on = n_th_off = 0
    use_adapt = (think_mode == 'adaptive' and special and 'think' in special and 'end' in special)
    for p in pairs:
        ids, tgt = [], []
        # system 지시(11-16 정제본 v2): [<|system|>] 지시문을 맨 앞에 붙이고 loss는 무시(질문과 같은 이유).
        # v6는 <|system|>을 예약해 두었다. 예약 토큰이 없는 옛 토크나이저면 지시문을 버리고 센다.
        sys_txt = (p.get('system') or '').strip()
        if sys_txt:
            if special and 'system' in special:
                s = [special['system']] + tok.encode(sys_txt)
                ids, tgt = list(s), [IGNORE] * len(s)
                n_sys += 1
            else:
                n_sys_drop += 1
        if isinstance(p.get('steps'), list) and p['steps'] and all(isinstance(s, dict) and 'call' in s for s in p['steps']):
            n_bridge += 1
            n_tool += 1
            ans_txt = p['a'] if 'a' in p else p['answer']
            ti, tt = _encode_bridge_steps(p.get('question', p.get('q', '')), p['steps'], ans_txt,
                                          tok, uid, aid, eot, special, tool_mode, think_mode)
            ids += ti
            tgt += tt
            if use_adapt:
                if any((s.get('think') or '').strip() for s in p['steps']):
                    n_th_on += 1
                else:
                    n_th_off += 1
        elif p.get('kind') == 'tool':
            n_tool += 1
            ans_txt = p['a'] if 'a' in p else p['answer']
            th_s = p.get('think', '')
            ti, tt = _encode_tool_turn(p['q'], p['call'], p['result'], ans_txt,
                                       tok, uid, aid, eot, special, tool_mode,
                                       think_s=th_s, think_mode=think_mode)
            ids += ti
            tgt += tt
            if use_adapt:
                if (th_s or '').strip():
                    n_th_on += 1
                else:
                    n_th_off += 1
        elif 'turns' in p:
            ts = p['turns']
            has_tool = False
            for t_obj in ts:
                ans_txt = t_obj['a'] if 'a' in t_obj else t_obj['answer']
                th_s = t_obj.get('think', '')
                if 'call' in t_obj:
                    has_tool = True
                    ti, tt = _encode_tool_turn(t_obj['q'], t_obj['call'], t_obj['result'], ans_txt,
                                               tok, uid, aid, eot, special, tool_mode,
                                               think_s=th_s, think_mode=think_mode)
                    ids += ti
                    tgt += tt
                else:
                    q = tok.encode(t_obj['q'])
                    a_ids, a_tgt = _encode_think_ans(th_s, ans_txt, tok, eot, special, think_mode)
                    ids += [uid] + q + [aid] + a_ids
                    tgt += [IGNORE] * (1 + len(q) + 1) + a_tgt
                if use_adapt:
                    if (th_s or '').strip():
                        n_th_on += 1
                    else:
                        n_th_off += 1
            n_multi += len(ts) > 1
            n_tool += int(has_tool)
        else:
            q = tok.encode(p['question'])
            ans_txt = p['answer'] if 'answer' in p else p['a']
            th_s = p.get('think', '')
            a_ids, a_tgt = _encode_think_ans(th_s, ans_txt, tok, eot, special, think_mode)
            ids += [uid] + q + [aid] + a_ids
            tgt += [IGNORE] * (1 + len(q) + 1) + a_tgt
            if use_adapt:
                if (th_s or '').strip():
                    n_th_on += 1
                else:
                    n_th_off += 1
        if len(ids) > block + 1:
            skipped += 1
            continue
        x = ids[:-1]
        y = tgt[1:]                                        # 한 칸 밀기
        assert len(x) == len(y)
        pad = (pad_to or len(x)) - len(x)
        X.append(np.array(x + [eot] * pad, dtype=np.int32))
        Y.append(np.array(y + [IGNORE] * pad, dtype=np.int32))
    if verbose:
        th_msg = f" · think ON {n_th_on:,} / OFF {n_th_off:,}" if use_adapt else ""
        br_msg = f" · 브리지 {n_bridge:,}개" if n_bridge else ""
        print("  {:,}개 사용 / {:,}개 제외 (block {} 초과) · 다중 턴 {:,}개 · 도구 {:,}개{} · system {:,}개{}".format(
            len(X), skipped, block, n_multi, n_tool, br_msg, n_sys, th_msg))
        if n_sys_drop:
            print("  ⚠️ <|system|> 토큰이 없어 system 지시 {:,}개는 빼고 질문·답만 학습".format(n_sys_drop))
    return (np.stack(X), np.stack(Y)) if pad_to else (X, Y)


def replay_windows(path, n_tokens, L, seed, vocab_size):
    """사전학습 토큰 파일(uint16 .bin)에서 길이 L 창을 뽑아 (x, y)로 돌려준다. y는 전부 학습(마스크 없음).

    replay(11-30): SFT 도중 사전학습 글을 조금 섞어 파국적 망각을 줄인다.
    run32(2 epoch, replay 없음)는 KoBEST COPA 63.7→53.9, SentiNeg 70.8→49.4, ARC-Easy 45.5→32.7로
    base보다 떨어졌다(notes/40 이후 벤치마크). 창은 한 번 뽑아 고정하고 SFT 쌍과 한 풀에서 섞는다.
    창이 문서 경계(<|endoftext|>)를 넘어도 그대로 둔다 — 사전학습도 그렇게 했다.

    ⚠️ (11-30 감사) 이 pool 방식은 토큰으로 20%를 넣어도 기울기로는 약 3%만 반영된다.
    loss를 미니배치마다 평균내므로 행 하나의 몫이 토큰 수가 아니라 **행 수**를 따르고,
    1024토큰 창은 행으로 2.5%뿐이다. v3(run33)가 이 방식이었다. 정확한 비율은 ReplayStream(--replay-mode stream).
    """
    mm = np.memmap(path, dtype=np.uint16, mode='r')
    n_win = int(n_tokens // L)
    if n_win == 0:
        return [], []
    rng = np.random.default_rng(seed)
    offs = rng.integers(0, len(mm) - L - 1, size=n_win)
    X, Y = [], []
    for o in offs:
        w = np.asarray(mm[o:o + L + 1], dtype=np.int32)
        X.append(w[:-1].copy())
        Y.append(w[1:].copy())
    top = max(int(x.max()) for x in X)
    assert top < vocab_size, 'replay 토큰 id {}가 vocab {} 밖 — 토크나이저가 다른 파일'.format(top, vocab_size)
    return X, Y


class ReplayStream:
    """v4(11-30): replay를 SFT 풀에 섞지 않고 스텝마다 따로 뽑아 손실을 가중 합산한다.

        L = (1 - w) · L_sft + w · L_replay        (w = --replay-weight, 기본 0.2)

    왜 따로 뽑나 — pool 방식(replay_windows)과 '스텝 토큰 합으로 나누기' 둘 다 20%가 안 된다:

        방식                               replay 기울기 몫 (v3 데이터, 창 1024)
        pool + 미니배치 평균 (v3)          약 2.9%   ← 몫이 행 수를 따른다
        pool + 스텝 토큰 합으로 나누기     약 7.3%   ← replay가 스텝의 11%에만 몰리고 스텝끼리 다시 같은 무게
        stream + 가중 합산 (이것)          20% 고정   ← 모든 스텝에 replay가 같은 몫으로 들어간다

    창 크기(--replay-len)와 행 수(--replay-batch)는 몫이 아니라 **표본 노이즈와 계산량**만 바꾼다.
    SFT 쪽 계산(미니배치 평균, 길이 버킷팅)은 v3와 똑같이 둔다 — v3와 다른 점을 replay 하나로 만들려고.
    SFT 토큰 합산 정규화는 v5로 따로 본다.

    표본은 (seed, rank, it)에서 결정된다. 그래서 --resume으로 이어도 같은 스텝에 같은 창을 보고,
    GPU마다 다른 창을 본다. 상태를 저장할 필요가 없다.
    """

    def __init__(self, path, L, n, seed, rank, vocab_size):
        self.mm = np.memmap(path, dtype=np.uint16, mode='r')
        self.L, self.n, self.seed, self.rank, self.vocab = L, n, seed, rank, vocab_size

    def batch(self, it):
        rng = np.random.default_rng([self.seed, self.rank, it])
        offs = rng.integers(0, len(self.mm) - self.L - 1, size=self.n)
        w = np.stack([np.asarray(self.mm[o:o + self.L + 1], dtype=np.int64) for o in offs])
        assert int(w.max()) < self.vocab, 'replay 토큰 id {}가 vocab {} 밖 — 토크나이저가 다른 파일'.format(
            int(w.max()), self.vocab)
        return torch.from_numpy(w[:, :-1].copy()), torch.from_numpy(w[:, 1:].copy())


def accumulate(net, loss_fn, next_sft, n_accum, sync_off, backward, replay=None, w=0.0):
    """옵티마이저 한 스텝의 기울기를 쌓는다. (SFT 평균 loss, replay loss 또는 None)을 돌려준다.

    SFT 미니배치 n_accum개는 각각 (1-w)/n_accum 무게로 backward한다. replay가 있으면 마지막에
    w 무게로 한 번 더 backward한다. DDP 동기화(all-reduce)는 **마지막 backward 한 번**에서만:
      replay 없음 → 마지막 SFT 미니배치 / replay 있음 → SFT는 전부 sync_off()(no_sync) 안에서, replay에서 sync.
    DDP는 no_sync 동안 쌓인 기울기를 다음 동기 backward에서 한꺼번에 평균한다.
    w=0, replay=None이면 v3까지의 루프와 같은 계산이다.
    """
    tot = 0.0
    for k in range(n_accum):
        xb, yb = next_sft()
        quiet = replay is not None or k < n_accum - 1
        with (sync_off() if quiet else contextlib.nullcontext()):
            loss = loss_fn(xb, yb, net)
            backward((1 - w) * loss / n_accum)
        tot = tot + loss.detach() / n_accum
    rl = None
    if replay is not None:
        rl = loss_fn(replay[0], replay[1], net)
        backward(w * rl)
        rl = rl.detach()
    return tot, rl


class PoolBatcher:
    """길이가 비슷한 것끼리 배치로 묶어 패딩 낭비를 줄인다.

    고정 패딩(block=1024)에서는 실제 내용이 배치의 29%뿐이다 — 중앙값이
    323토큰인데 전부 1024로 늘려 놓기 때문이다. 나머지 71%는 <|endoftext|>를
    GPU에 통과시키는 데 쓰인다. loss는 마스킹되니 품질에는 영향이 없지만
    계산은 그대로 다 한다.

    **왜 전부 정렬하지 않는가.** 전역 정렬은 패딩을 0에 가깝게 만들지만
    배치 하나가 한 종류의 데이터로만 채워진다 — 짧은 배치는 산술·사실 QnA,
    긴 배치는 위키 서술. 그러면 한 스텝의 그래디언트가 한 도메인만 보게 되어
    배치의 존재 이유인 노이즈 평균화가 깨진다.

    그래서 정렬을 **풀 안에서만** 한다. 전체를 섞고 pool개씩 끊어 그 안에서만
    길이순으로 정렬해 배치를 만든 뒤, 만들어진 배치들의 순서를 다시 섞는다.
    풀 안에는 길이가 뒤섞여 있으니 내용 편향은 작고, 패딩 절감은 대부분 남는다.

    패딩 길이는 multiple의 배수로 올린다. 배치마다 T가 다르면 MPS가 커널을
    다시 컴파일하는데, 64 단위로 뭉치면 T의 종류가 block/64개로 준다.
    """

    def __init__(self, X, Y, batch_size, eot, pool_batches=50, multiple=64, seed=1337):
        self.X, self.Y, self.B, self.eot = X, Y, batch_size, eot
        self.pool = pool_batches * batch_size
        self.mult = multiple
        self.rng = np.random.default_rng(seed)
        self.queue = []

    def _refill(self):
        idx = self.rng.permutation(len(self.X))
        out = []
        for s in range(0, len(idx) - self.B + 1, self.pool):
            pool = idx[s:s + self.pool]
            pool = pool[np.argsort([len(self.X[i]) for i in pool], kind='stable')]
            for b in range(0, len(pool) - self.B + 1, self.B):   # 자투리는 버린다
                out.append(pool[b:b + self.B])
        self.rng.shuffle(out)
        self.queue = out

    def steps_per_epoch(self):
        n, tot = len(self.X), 0
        for s in range(0, n - self.B + 1, self.pool):
            tot += min(self.pool, n - s) // self.B
        return max(1, tot)

    def padded_tokens(self):
        """한 epoch 동안 GPU를 통과하는 토큰 수(패딩 포함). 큐를 채워 두고 센다."""
        self._refill()
        return sum(self._T(ix) * self.B for ix in self.queue)

    def _T(self, ix):
        T = max(len(self.X[i]) for i in ix)
        return -(-T // self.mult) * self.mult

    def skip(self, n):
        """이어 하기: 이미 본 배치 n개를 건너뛴다. 안 하면 epoch 앞부분을 두 번 보고 뒷부분을 못 본다."""
        for _ in range(n):
            if not self.queue:
                self._refill()
            self.queue.pop()

    def next(self):
        if not self.queue:
            self._refill()
        ix = self.queue.pop()
        T = self._T(ix)
        x = np.full((len(ix), T), self.eot, dtype=np.int64)
        y = np.full((len(ix), T), IGNORE, dtype=np.int64)
        for r, i in enumerate(ix):
            n = len(self.X[i])
            x[r, :n] = self.X[i]
            y[r, :n] = self.Y[i]
        return torch.from_numpy(x), torch.from_numpy(y)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--init', required=True, help='사전학습 체크포인트')
    p.add_argument('--run', required=True)
    p.add_argument('--data', nargs='+', default=['data/sft/sft_pairs.jsonl'],
                   help='여러 개 주면 합친다 (예: 일반 SFT + 정체성)')
    p.add_argument('--block-size', type=int, default=512)
    p.add_argument('--batch-size', type=int, default=12)
    p.add_argument('--grad-accum', type=int, default=1,
                   help='미니배치를 이만큼 모아 옵티마이저를 한 번 밟는다. vocab 14,241부터는 '
                        'block 1024에서 배치 12가 OOM이라 6 x 2로 맞춘다 (train_gpt.py와 동일)')
    p.add_argument('--epochs', type=float, default=3.0)
    p.add_argument('--max-iters', type=int, default=0,
                   help='0보다 크면 epochs 대신 정확히 이 스텝 수만 학습 (통제 비교용)')
    p.add_argument('--grad-ckpt', action='store_true')
    p.add_argument('--max-minutes', type=float, default=0)
    p.add_argument('--time-check', type=int, default=50, help='이 스텝마다 시간 한도를 확인')
    p.add_argument('--lr', type=float, default=3e-5, help='사전학습의 1/10')
    p.add_argument('--min-lr', type=float, default=3e-6)
    p.add_argument('--gate-lr', type=float, default=0.0,
                   help='0보다 크면 loop_gates 전용 최대 학습률(weight_decay=0). UpLoop 0-게이트 개방용 (예: 1e-3)')
    p.add_argument('--warmup', type=int, default=100)
    p.add_argument('--dropout', type=float, default=0.0)
    p.add_argument('--eval-interval', type=int, default=200)
    p.add_argument('--eval-iters', type=int, default=20)
    p.add_argument('--n-val', type=int, default=500)
    p.add_argument('--no-bucket', dest='bucket', action='store_false',
                   help='길이 버킷팅 끄기 — 모든 시퀀스를 block_size로 패딩(구 동작)')
    p.add_argument('--pool-batches', type=int, default=50,
                   help='버킷팅 풀 크기(배치 단위). 클수록 패딩↓ 배치 내용 편향↑')
    p.add_argument('--patience', type=int, default=5)
    p.add_argument('--replay', default='', help='사전학습 토큰 .bin(uint16). 주면 사전학습 글을 섞는다(망각 완화)')
    p.add_argument('--replay-mode', default='pool', choices=['pool', 'stream'],
                   help='pool = replay 창을 SFT 쌍과 한 풀에 섞음(v3, 실제 기울기 몫 약 3%%) / '
                        'stream = 스텝마다 따로 뽑아 (1-w)·L_sft + w·L_replay (v4, ReplayStream)')
    p.add_argument('--replay-frac', type=float, default=0.2, help='pool: 학습 토큰(loss 토큰) 중 replay 비율')
    p.add_argument('--replay-weight', type=float, default=0.2, help='stream: 손실에서 replay 몫 w')
    p.add_argument('--replay-batch', type=int, default=1, help='stream: 스텝·GPU당 replay 행 수')
    p.add_argument('--replay-len', type=int, default=1024, help='replay 창 길이 (stream은 512 권장)')
    p.add_argument('--snap-every', type=int, default=0, help='이 스텝마다 fp16 snap_N.pt 저장 (eval-interval의 배수로)')
    p.add_argument('--save-fp16', action='store_true', help='best.pt/final.pt 가중치를 fp16으로 저장 (Kaggle 용량 절감)')
    p.add_argument('--no-save-last', action='store_true', help='last.pt(옵티마이저 포함 4~5GB) 저장 생략 (단기 비교용)')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--progress', default='auto',
                   choices=['auto', 'bar', 'plain', 'off'])
    p.add_argument('--tool-mode', default='auto', choices=['auto', 'forced'],
                   help='도구 쌍의 loss 위치. auto = 모델이 도구 선택·호출까지 배움 / forced = 분류기·하네스가 '
                        '고르고 모델은 calc 식 쓰기와 결과 읽기만 (harness-structure.png 도식)')
    p.add_argument('--think-mode', default='off', choices=['off', 'adaptive'],
                   help='off = 기존 답변만 학습 / adaptive = <|think|>...<|end|> 또는 빈 <|think|><|end|> 학습 (notes/54)')
    p.add_argument('--device', default='auto', choices=['auto', 'cuda', 'mps', 'cpu'])
    p.add_argument('--amp', default='auto', choices=['auto', 'on', 'off'],
                   help='fp16 autocast + GradScaler. auto = CUDA에서만 (train_gpt.py와 동일)')
    a = p.parse_args()

    if a.device == 'auto':
        device = ('cuda' if torch.cuda.is_available() else
                  'mps' if torch.backends.mps.is_available() else 'cpu')
    else:
        device = a.device
    # DDP (11-22): torchrun으로 띄우면 GPU마다 학습 데이터를 1/N씩 나눠 갖고 기울기를 평균한다.
    #   스텝당 토큰은 N배, epoch당 스텝은 1/N → 같은 epoch를 N배 빨리. 평가·저장·출력은 rank 0만.
    ddp = 'RANK' in os.environ and 'WORLD_SIZE' in os.environ
    rank, world = 0, 1
    if ddp:
        import torch.distributed as dist
        from torch.nn.parallel import DistributedDataParallel as DDP
        gpu = torch.cuda.is_available()
        dist.init_process_group('nccl' if gpu else 'gloo')     # gloo는 CPU 연기 시험용
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ.get('LOCAL_RANK', 0))
        if gpu:
            torch.cuda.set_device(local)
        device = 'cuda:{}'.format(local) if gpu else 'cpu'
    master = rank == 0
    if not master:
        a.progress = 'off'
    use_amp = (a.amp == 'on') or (a.amp == 'auto' and device.startswith('cuda'))
    scaler = torch.amp.GradScaler('cuda') if use_amp else None
    if device.startswith('cuda'):
        torch.backends.cuda.matmul.allow_tf32 = True
        print("CUDA: {} · AMP {}".format(torch.cuda.get_device_name(0), 'fp16' if use_amp else 'off'))
    OUT = a.run if os.path.isabs(a.run) else 'runs/{}'.format(a.run)
    os.makedirs(OUT, exist_ok=True)

    # ── 사전학습 모델
    print("사전학습 체크포인트 로딩: {}".format(a.init))
    ck = torch.load(a.init, map_location='cpu', weights_only=False)
    meta = ck['tokenizer']
    tok = BPE([tuple(m) for m in meta['merges']], list(meta['vocab']))
    cpt = ck.get('chars_per_token', 1.0)
    arch = ck['cfg'].get('arch', 'v1')      # 구 체크포인트(run 01~09)엔 키가 없다
    if arch == 'v2_moe':
        m_cfg = dict(ck['cfg'])
        m_cfg['use_mtp'] = False
        m_cfg['mtp_weight'] = 0.0
        m_cfg['use_static_capacity'] = False
        model = GPTv2MoE(m_cfg, drop=a.dropout, init_weights=False).to(device)
        sd = {
            k: (v.float() if v.is_floating_point() else v)
            for k, v in ck['model'].items()
            if not k.startswith('mtp.')
        }
        model.load_state_dict(sd, strict=True)
        del sd
    else:
        Model = GPTv2 if arch == 'v2' else GPT
        model = Model(ck['cfg'], drop=a.dropout).to(device)
        model.load_state_dict(ck['model'])
    print("  [{}] {:.2f}M · vocab {:,} · block {} · val {:.4f}".format(
        arch, sum(q.numel() for q in model.parameters()) / 1e6,
        ck['cfg']['vocab_size'], ck['cfg']['block_size'], ck.get('val', float('nan'))))

    # ── 확장 ①: 특수 토큰
    # ⚠️ 이미 SFT를 마친 체크포인트라면 특수 토큰이 **이미 있다.** 그때 또 늘리면
    #    모델은 5206에 반응하도록 배웠는데 훈련은 5208을 쓰게 되어 학습이 무의미해진다.
    #    (run09~15는 전부 사전학습 체크포인트에서 시작해 이 경우가 없었다.
    #     SFT -> SFT로 이어받는 run19에서 처음 드러났다.)
    if ck.get('special'):
        uid, aid = ck['special']['user'], ck['special']['assistant']
        need = max(uid, aid) + 1 - len(tok.vocab)
        if need > 0:                                # 토크나이저에만 없으면 자리를 채운다
            tok.vocab = list(tok.vocab) + [USER, ASSIST][:need]
            tok.stoi = {t: i for i, t in enumerate(tok.vocab)}
        print("  기존 특수 토큰 재사용 ({}={}, {}={}) — vocab {:,} 유지".format(
            USER, uid, ASSIST, aid, len(tok.vocab)))
    elif USER in tok.stoi and ASSIST in tok.stoi:
        # v6(bpe_v6_32k)는 특수 토큰 7개를 어휘 끝(32761~32767)에 예약한 채 사전학습했다.
        # 이미 임베딩 자리가 있으니 늘리지 않고 그 id를 쓴다 (늘리면 32768부터 새 행이 생겨 예약 자리가 버려진다).
        uid, aid = tok.stoi[USER], tok.stoi[ASSIST]
        print("  예약된 특수 토큰 사용 ({}={}, {}={}) — vocab {:,} 유지".format(
            USER, uid, ASSIST, aid, len(tok.vocab)))
    else:
        uid, aid = len(tok.vocab), len(tok.vocab) + 1
        tok.vocab = list(tok.vocab) + [USER, ASSIST]
        tok.stoi = {t: i for i, t in enumerate(tok.vocab)}
        model = grow_vocab(model, 2)
        print("  vocab {:,} -> {:,}  ({}={}, {}={})".format(
            uid, len(tok.vocab), USER, uid, ASSIST, aid))

    # ── 확장 ①-b: 도구 토큰 (데이터에 kind=tool이 있을 때만). <|tool|> <|result|> <|end|>
    #    <|user|>·<|assistant|>와 같은 규칙 — 뒤에 붙이고, 이미 있으면 재사용.
    special = {'user': uid, 'assistant': aid, 'eot': tok.eot_id}
    for key, t in (('system', '<|system|>'), ('think', '<|think|>')):   # v6 예약분. 체크포인트에 id만 기록
        if t in tok.stoi:
            special[key] = tok.stoi[t]
    def _row_has_tool(obj):
        if obj.get('kind') == 'tool':
            return True
        if isinstance(obj.get('steps'), list) and any(isinstance(s, dict) and 'call' in s for s in obj['steps']):
            return True
        if 'turns' in obj and any(isinstance(t_o, dict) and 'call' in t_o for t_o in obj['turns']):
            return True
        return False

    has_tool_data = any(_row_has_tool(json.loads(l))
                        for path in a.data for l in open(path, encoding='utf-8') if l.strip())
    if has_tool_data or a.think_mode == 'adaptive':
        sp = ck.get('special') or {}
        if 'tool' in sp:
            special.update(tool=sp['tool'], result=sp['result'], end=sp['end'])
            need = max(special.values()) + 1 - len(tok.vocab)
            if need > 0:
                tok.vocab = list(tok.vocab) + [TOOL, RESULT, END][:need]
                tok.stoi = {t: i for i, t in enumerate(tok.vocab)}
            print("  기존 도구 토큰 재사용 (tool={}, result={}, end={})".format(sp['tool'], sp['result'], sp['end']))
        elif all(t in tok.stoi for t in (TOOL, RESULT, END)):           # v6 예약분
            special.update(tool=tok.stoi[TOOL], result=tok.stoi[RESULT], end=tok.stoi[END])
            print("  예약된 도구 토큰 사용 (tool={}, result={}, end={})".format(
                special['tool'], special['result'], special['end']))
        else:
            base_id = len(tok.vocab)
            special.update(tool=base_id, result=base_id + 1, end=base_id + 2)
            tok.vocab = list(tok.vocab) + [TOOL, RESULT, END]
            tok.stoi = {t: i for i, t in enumerate(tok.vocab)}
            model = grow_vocab(model, 3)
            print("  도구 토큰 추가: vocab {:,} -> {:,}  ({}={}, {}={}, {}={})".format(
                base_id, len(tok.vocab), TOOL, base_id, RESULT, base_id + 1, END, base_id + 2))

    # ── 확장 ①-c: <|system|> (11-22). v6는 예약돼 있어 위에서 잡힌다. 옛 토크나이저(75M v5)는 없으므로
    #    system 행이 있을 때만 맨 뒤에 붙인다(사용자·도구 토큰과 같은 규칙). 이미 SFT한 체크포인트면 그 id를 재사용.
    has_system = any((json.loads(l).get('system') or '').strip()
                     for path in a.data for l in open(path, encoding='utf-8') if l.strip())
    if has_system and 'system' not in special:
        sp = ck.get('special') or {}
        if 'system' in sp:
            special['system'] = sp['system']
            need = sp['system'] + 1 - len(tok.vocab)
            if need > 0:
                tok.vocab = list(tok.vocab) + ['<|system|>']
                tok.stoi = {t: i for i, t in enumerate(tok.vocab)}
            print("  기존 system 토큰 재사용 ({})".format(sp['system']))
        else:
            special['system'] = len(tok.vocab)
            tok.vocab = list(tok.vocab) + ['<|system|>']
            tok.stoi = {t: i for i, t in enumerate(tok.vocab)}
            model = grow_vocab(model, 1)
            print("  system 토큰 추가: <|system|>={} · vocab {:,}".format(special['system'], len(tok.vocab)))

    # ── 확장 ②: 위치
    old_T = ck['cfg']['block_size']
    if a.block_size > old_T:
        if arch in ('v2', 'v2_moe'):
            model.grow_positions(a.block_size)      # RoPE — 주파수 재계산
            print("  RoPE 문맥 {} -> {}  (새 파라미터 0개)".format(old_T, a.block_size))
        else:
            model = grow_positions(model, a.block_size)
            print("  pos_emb {} -> {}  (0~{}행 보존, {}~{}행 신규)".format(
                old_T, a.block_size, old_T - 1, old_T, a.block_size - 1))
    cfg = dict(ck['cfg'])
    cfg['vocab_size'] = len(tok.vocab)
    cfg['block_size'] = a.block_size
    cfg['arch'] = arch
    if arch == 'v2_moe':
        cfg['use_mtp'] = False
        cfg['mtp_weight'] = 0.0
        cfg['use_static_capacity'] = False
    n_params = sum(q.numel() for q in model.parameters())

    # ── 데이터
    print("\n데이터 로딩...", flush=True)
    pairs = []
    for path in a.data:
        got = [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]
        pairs += got
        print("  {} : {:,}쌍".format(path, len(got)))
    random.Random(1337).shuffle(pairs)
    if len(a.data) > 1:
        import collections
        c = collections.Counter(p.get('source', '?') for p in pairs)
        print("  출처 비중: {}".format(
            {k: "{:.2f}%".format(v / len(pairs) * 100) for k, v in c.most_common()}))
    val_pairs, train_pairs = pairs[:a.n_val], pairs[a.n_val:]
    if world > 1:
        train_pairs = train_pairs[rank::world]          # GPU마다 서로 다른 1/N
    Xtr, Ytr = build(train_pairs, tok, uid, aid, tok.eot_id, a.block_size,
                     pad_to=None if a.bucket else a.block_size, special=special,
                     tool_mode=a.tool_mode, think_mode=a.think_mode)
    Xva, Yva = build(val_pairs, tok, uid, aid, tok.eot_id, a.block_size,
                     pad_to=a.block_size, verbose=False, special=special,
                     tool_mode=a.tool_mode, think_mode=a.think_mode)   # val은 늘 고정
    stream = None
    if a.replay and a.replay_mode == 'stream':
        stream = ReplayStream(a.replay, a.replay_len, a.replay_batch, 20261130, rank, len(tok.vocab))
        print("  replay stream {} : 스텝·GPU당 {}×{}토큰 · L = {:.2f}·L_sft + {:.2f}·L_replay".format(
            a.replay, a.replay_batch, a.replay_len, 1 - a.replay_weight, a.replay_weight))
    elif a.replay:
        assert a.bucket, '--replay는 길이 버킷팅(기본값)일 때만'
        n_sft = sum(int((y != IGNORE).sum()) for y in Ytr)
        want = a.replay_frac / (1 - a.replay_frac) * n_sft
        RX, RY = replay_windows(a.replay, want, a.replay_len, seed=20261130 + rank, vocab_size=len(tok.vocab))
        Xtr, Ytr = Xtr + RX, Ytr + RY
        print("  replay {} : 창 {:,}개 × {} = {:,}토큰 (학습 토큰의 {:.0%})".format(
            a.replay, len(RX), a.replay_len, len(RX) * a.replay_len, len(RX) * a.replay_len / max(1, n_sft + len(RX) * a.replay_len)))
    batcher = None
    if a.bucket:
        batcher = PoolBatcher(Xtr, Ytr, a.batch_size, tok.eot_id,
                              pool_batches=a.pool_batches)
        n_micro = batcher.steps_per_epoch()                 # 미니배치 수
        steps_per_epoch = n_micro // a.grad_accum           # 옵티마이저 스텝 수
        n_loss = sum(int((y != IGNORE).sum()) for y in Ytr)
        n_proc = batcher.padded_tokens()
        # 절감률 기준선은 **미니배치** 수로 — 옵티마이저 스텝으로 나누면 절반으로 보인다
        n_fixed = n_micro * a.batch_size * a.block_size
    else:
        steps_per_epoch = max(1, len(Xtr) // (a.batch_size * a.grad_accum))
        n_loss = int((Ytr != IGNORE).sum())
        n_proc = n_fixed = Xtr.size
    print("  train {:,}쌍 / val {:,}쌍".format(len(Xtr), len(Xva)))
    print("  처리 토큰 {:,} · **학습 토큰 {:,}** ({:.0f}%가 답변)".format(
        n_proc, n_loss, n_loss / n_proc * 100))
    if batcher:
        print("  길이 버킷팅 ON · 풀 {:,}개({} 배치) · 고정 패딩 대비 {:.0f}% 절감".format(
            batcher.pool, a.pool_batches, (1 - n_proc / n_fixed) * 100))

    steps_per_epoch = max(1, steps_per_epoch)
    if a.max_iters > 0:
        max_iters = a.max_iters
    else:
        max_iters = int(a.epochs * steps_per_epoch)
        max_iters = int(math.ceil(max_iters / a.eval_interval) * a.eval_interval)
    if ddp:     # GPU마다 맡은 데이터 길이가 달라 스텝 수가 어긋나면 all-reduce에서 멈춘다 → 가장 작은 값으로 맞춘다
        m = torch.tensor([max_iters], device=device)
        dist.all_reduce(m, op=dist.ReduceOp.MIN)
        max_iters = int(m.item())
    print("  {:,} 스텝 ({:.2f} epoch)\n".format(max_iters, max_iters / steps_per_epoch))

    # val은 매번 같은 표본을 본다 — 무작위로 뽑으면 조기종료가 노이즈에 오탐한다
    # (train_gpt.py와 같은 수정. run22가 이걸로 9,500스텝에서 잘못 멈췄다)
    _val_rng = np.random.default_rng(1234)
    _val_ix = [_val_rng.integers(0, len(Xva), size=a.batch_size) for _ in range(a.eval_iters)]
    _val_k = [0]
    # stream이면 평가 때 사전학습 글 loss도 잰다(망각 지표). 학습 표본(it < 1e9)과 겹치지 않는 고정 창.
    _rep_eval = [stream.batch(10 ** 9 + k) for k in range(a.eval_iters)] if (stream and master) else []

    def get_batch(split):
        if split == 'train' and batcher is not None:
            xb, yb = batcher.next()
            return xb.to(device), yb.to(device)
        if split == 'val':
            ix = _val_ix[_val_k[0] % len(_val_ix)]; _val_k[0] += 1
            return (torch.from_numpy(Xva[ix].astype(np.int64)).to(device),
                    torch.from_numpy(Yva[ix].astype(np.int64)).to(device))
        X, Y = Xtr, Ytr
        ix = np.random.randint(len(X), size=a.batch_size)
        return (torch.from_numpy(X[ix].astype(np.int64)).to(device),
                torch.from_numpy(Y[ix].astype(np.int64)).to(device))

    if a.grad_ckpt:     # 11-23 400M·문맥 4096: 블록 활성값을 저장하지 않고 역전파 때 다시 계산(메모리↓, 시간 약 30%↑)
        if arch in ('v2', 'v2_moe'):
            model.grad_ckpt = True      # model_v2 / model_moe 내장 체크포인팅
        else:
            from torch.utils.checkpoint import checkpoint
            for blk in model.blocks:
                def wrap(orig):
                    def f(x, fc, cache=None, pos=0):
                        if cache is None and torch.is_grad_enabled():
                            return checkpoint(orig, x, fc, use_reentrant=False)
                        return orig(x, fc, cache, pos)
                    return f
                blk.forward = wrap(blk.forward)
    # use_reentrant=False 체크포인팅은 루프 공유 가중치 + no_sync()와 static_graph=False에서 호환된다.
    # (static_graph=True는 no_sync()와 충돌해 reducer.cpp INTERNAL ASSERT를 낸다.)
    net = (DDP(model,
               device_ids=[int(os.environ.get('LOCAL_RANK', 0))] if device.startswith('cuda') else None)
           if ddp else model)

    def loss_on(xb, yb, m=None):
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
            logits, _ = (m or model)(xb)
        ce = F.cross_entropy(logits.float().view(-1, logits.size(-1)),
                             yb.view(-1), ignore_index=IGNORE)
        if arch == 'v2_moe' and model.training:
            if model.router_z_loss_coef > 0:
                ce = ce + model.router_z_loss_coef * model._mean_router_z_loss()
            if model.aux_loss_coef > 0:
                ce = ce + model.aux_loss_coef * model._sum_aux_loss()
        return ce

    gate_params = [q for n, q in model.named_parameters() if 'loop_gates' in n] if a.gate_lr > 0 else []
    gate_ids = {id(q) for q in gate_params}
    decay = [q for n, q in model.named_parameters()
             if id(q) not in gate_ids and q.dim() >= 2 and 'tok_emb' not in n
             and not (arch == 'v2_moe' and 'head' in n)]
    nodecay = [q for n, q in model.named_parameters()
               if id(q) not in gate_ids and (q.dim() < 2 or 'tok_emb' in n
                                             or (arch == 'v2_moe' and 'head' in n))]   # Decision.md
    param_groups = [
        {'params': decay, 'weight_decay': 0.1, 'lr_mult': 1.0},
        {'params': nodecay, 'weight_decay': 0.0, 'lr_mult': 1.0},
    ]
    if gate_params:
        param_groups.append({'params': gate_params, 'weight_decay': 0.0, 'lr_mult': a.gate_lr / a.lr})
    opt = torch.optim.AdamW(param_groups, lr=a.lr, betas=(0.9, 0.95))

    start_iter, best, bad = 0, 1e9, 0
    if a.resume and os.path.exists('{}/last.pt'.format(OUT)):
        # CPU로 읽는다: GPU로 읽으면 모델+옵티마이저 사본(400M이면 약 4.7GB)이 GPU에 한 벌 더 남아
        # 첫 역전파에서 OOM이 났다(11-28 T4 실측). opt.load_state_dict가 상태를 파라미터 장치로 옮긴다.
        r = torch.load('{}/last.pt'.format(OUT), map_location='cpu', weights_only=False)
        model.load_state_dict(r['model']); opt.load_state_dict(r['optimizer'])
        start_iter, best = r['iter'], r['best_val']      # last.pt는 그 스텝을 돌기 직전에 저장된다
        if scaler is not None and r.get('scaler'):
            scaler.load_state_dict(r['scaler'])
        if batcher is not None:     # 평가의 train 표본은 rank 0만 뽑아 쓴다
            batcher.skip(start_iter * a.grad_accum + (a.eval_iters * -(-start_iter // a.eval_interval) if master else 0))
        print("재개: step {}부터 (best {:.4f})\n".format(start_iter, best))
        del r
        if device.startswith('cuda'):
            torch.cuda.empty_cache()

    print("모델 {:.2f}M · block {} · lr {} -> {} · {}".format(
        n_params / 1e6, a.block_size, a.lr, a.min_lr, device))
    print("=" * 76)

    @torch.no_grad()
    def evaluate():
        model.eval(); out = {}
        for s in ['train', 'val']:
            L = torch.zeros(a.eval_iters)
            for k in range(a.eval_iters):
                L[k] = loss_on(*get_batch(s)).item()
            out[s] = L.mean().item()
        if _rep_eval:
            out['replay'] = sum(loss_on(x.to(device), y.to(device)).item() for x, y in _rep_eval) / len(_rep_eval)
        model.train()
        if device == 'mps':
            torch.mps.empty_cache()             # eval 배치(고정 1024)와 생성(가변 길이) 잔여물
        return out

    @torch.no_grad()
    def answer(q, n=150, temp=0.7):
        ids = [uid] + tok.encode(q) + [aid]
        idx = torch.tensor([ids], device=device)
        model.eval()
        for _ in range(n):
            logits, _ = model(idx[:, -a.block_size:])
            logits = logits[:, -1, :] / temp
            v, _ = torch.topk(logits, 50)
            logits[logits < v[:, [-1]]] = -float('inf')
            nxt = torch.multinomial(F.softmax(logits, -1), 1)
            idx = torch.cat((idx, nxt), 1)
            if nxt.item() == tok.eot_id:
                break
        model.train()
        return tok.decode(idx[0].tolist()[len(ids):]).replace('<|endoftext|>', '')

    def lr_at(i):
        if i < a.warmup:
            return a.lr * i / a.warmup
        r = (i - a.warmup) / max(1, max_iters - a.warmup)
        return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * r))

    base = dict(cfg=cfg, chars_per_token=cpt,
                tokenizer={'kind': 'bpe', 'merges': tok.merges, 'vocab': tok.vocab},
                special=special, tool_mode=a.tool_mode if has_tool_data else None,
                think_mode=a.think_mode)
    hist, t0, ema, rema = [], time.time(), None, None
    bar = Progress(max_iters, mode=a.progress)
    logf = open('{}/train.log'.format(OUT), 'a', encoding='utf-8')

    def say(t):
        if master:
            bar.write(t); logf.write(t + "\n"); logf.flush()

    say("# {} · {} · SFT · {:.2f}M · block {} · {:,}스텝".format(
        time.strftime("%Y-%m-%d %H:%M"), a.run, n_params / 1e6, a.block_size, max_iters))

    PROBE = "빛의 속도는 얼마인가요?"

    def _pack_half(sd):
        return {
            k: (v.half() if (v.is_floating_point() and not (
                arch == 'v2_moe' and (k.endswith('router.weight') or k.endswith('expert_bias'))
            )) else v)
            for k, v in sd.items()
        }

    def pack_weights():
        sd = model.state_dict()
        return _pack_half(sd) if a.save_fp16 else sd

    def save_last(it):
        if a.no_save_last:
            return
        torch.save({**base, 'model': model.state_dict(), 'optimizer': opt.state_dict(),
                    'scaler': scaler.state_dict() if scaler is not None else None,
                    'iter': it, 'best_val': best}, '{}/last.pt'.format(OUT))

    def eval_and_save(it):
        """rank 0만: 평가·샘플·저장. 조기종료면 1을 돌려준다."""
        nonlocal best, bad
        L = evaluate()
        hist.append((it, L['train'], L['val']))
        ginfo = ''
        if getattr(model, 'loop_gates', None) is not None:
            tg = torch.tanh(model.loop_gates.detach().float())
            ginfo = '  gate|tanh| mean={:.3f} max={:.3f}'.format(tg.abs().mean().item(), tg.abs().max().item())
        say("\nstep {:>5}  train {:.4f}  val {:.4f}  격차 {:+.4f}{}{}  {:.1f}분".format(
            it, L['train'], L['val'], L['val'] - L['train'],
            "  replay {:.4f}".format(L['replay']) if 'replay' in L else '', ginfo, (time.time() - t0) / 60))
        say("  Q: {}\n  A: {}".format(PROBE, repr(answer(PROBE))))
        if L['val'] < best:
            best, bad = L['val'], 0
            torch.save({**base, 'model': pack_weights(), 'val': best, 'iter': it},
                       '{}/best.pt'.format(OUT))
        else:
            bad += 1
        save_last(it)
        if a.snap_every and it and it % a.snap_every == 0:
            # 체크포인트를 val 최저가 아니라 벤치마크·기출로 고르려고 중간 가중치를 남긴다(11-30).
            # fp16으로 저장(0.8GB) — Kaggle 출력 20GB 안에 last.pt(4.75GB)와 함께 들어가게.
            torch.save({**base, 'model': _pack_half(model.state_dict()), 'iter': it},
                       '{}/snap_{}.pt'.format(OUT, it))
        if bad:
            if bad >= a.patience:
                say("\n[early stop] val {}회 연속 개선 없음".format(a.patience))
                return 1
        return 0

    for it in range(start_iter, max_iters + 1):
        lr = lr_at(it)
        for g in opt.param_groups:
            g['lr'] = lr * g.get('lr_mult', 1.0)

        if it % a.eval_interval == 0:
            stop = torch.zeros((), device=device)
            if master:
                stop += eval_and_save(it)
            if ddp:
                dist.broadcast(stop, 0)          # 조기종료를 모든 GPU가 같이 (안 그러면 all-reduce에서 멈춤)
            if stop.item():
                break

        if it >= max_iters:
            if master:
                torch.save({**base, 'model': pack_weights(), 'iter': it}, '{}/final.pt'.format(OUT))
            break
        if a.max_minutes and it > start_iter and it % a.time_check == 0:
            over = torch.zeros((), device=device)
            if master and (time.time() - t0) / 60 > a.max_minutes:
                over += 1
            if ddp:
                dist.broadcast(over, 0)
            if over.item():
                if master:
                    save_last(it)
                    say("\n[시간 한도] {}분 · step {}에서 last.pt 저장 후 멈춤 (--resume으로 이어감)".format(a.max_minutes, it))
                break
        # 기울기 누적 — accumulate() 참고. DDP all-reduce는 스텝의 마지막 backward 한 번.
        opt.zero_grad(set_to_none=True)
        rep = None
        if stream is not None:
            xr, yr = stream.batch(it)
            rep = (xr.to(device), yr.to(device))
        tot, rl = accumulate(net, loss_on, lambda: get_batch('train'), a.grad_accum,
                             net.no_sync if ddp else contextlib.nullcontext,
                             (lambda l: scaler.scale(l).backward()) if use_amp else (lambda l: l.backward()),
                             replay=rep, w=a.replay_weight if stream is not None else 0.0)
        if use_amp:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if use_amp:
            scaler.step(opt); scaler.update()
        else:
            opt.step()
        tot = tot.item()
        ema = tot if ema is None else 0.98 * ema + 0.02 * tot
        if rl is not None:
            rl = rl.item()
            rema = rl if rema is None else 0.98 * rema + 0.02 * rl
        # MPS 캐싱 할당자는 텐서 모양이 바뀔 때마다 블록을 새로 잡고 옛것을 잘 재활용
        # 못 한다. 길이 버킷팅처럼 모양이 계속 바뀌면 캐시가 물리 메모리를 넘어
        # 스왑에 빠진다 (run24 실측: 22M 모델이 GPU 17GB, 2.7 -> 77 s/step).
        # 50스텝마다 비운다. 재할당 비용은 스텝당 수 ms — 스왑보다 천 배 싸다.
        if device == 'mps' and (it + 1) % 50 == 0:
            torch.mps.empty_cache()
        bar.update(it + 1, loss="{:.3f}".format(ema), lr="{:.1e}".format(lr),
                   ep="{:.2f}".format((it + 1) / steps_per_epoch),
                   **({'rep': "{:.3f}".format(rema)} if rema is not None else {}))

    bar.close()
    if master:
        say("=" * 76)
        say("완료 · best val {:.4f} · {:.1f}분".format(best, (time.time() - t0) / 60))
        say("\n=== 질문 응답 ===")
        for q in ["빛의 속도는 얼마인가요?", "블랙홀이 무엇인가요?",
                  "한국의 수도는 어디야?", "물리학이 다른 학문과 어떻게 다른가요?"]:
            say("\nQ: {}\nA: {}".format(q, answer(q, 200)))
        logf.close()
    if ddp:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
