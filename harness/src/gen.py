"""모델 로드 + 샘플링 루프 (KV 캐시 · 생성 토큰만 반복 페널티 · <unk> 금지 · 허용 집합).

serve.py의 generate()를 하네스용으로 다시 쓴 것. 달라진 점:
  - KV 캐시 사용 (model_v2.generate와 같은 방식). 22M이라도 500토큰이면 캐시 없이는 135,460 토큰-순전파.
  - `allow`: 이 스텝에 뽑을 수 있는 토큰 집합. 문법 제약 디코딩의 최소 단위 —
    `<|tool|>` 뒤에는 도구 이름 토큰만, 같은 식으로 형식 오류를 구조적으로 막는다.
  - 토큰을 하나씩 yield 한다 (CLI에서 흘려 보여주기 위해).

페널티는 **생성한 토큰만** 깎는다. 프롬프트(지문)까지 깎으면 지문의 답을 못 베껴 와서 RAG가 죽는다
(run24 실측, serve.py 주석). CTRL 방식: 음수 logit은 곱하고 양수는 나눈다.
"""
import os

import torch
from torch.nn import functional as F

import _paths                                    # noqa: F401
from bpe import BPE
from model_v2 import GPTv2


class LM:
    def __init__(self, ckpt, device='cpu'):
        dev = device if (device == 'cpu' or torch.backends.mps.is_available()) else 'cpu'
        ck = torch.load(ckpt, map_location=dev, weights_only=False)
        meta = ck['tokenizer']
        assert meta['kind'] == 'bpe' and ck['cfg'].get('arch') == 'v2', '하네스는 v2 + BPE 체크포인트만'
        self.tok = BPE([tuple(m) for m in meta['merges']], list(meta['vocab']))
        self.model = GPTv2(ck['cfg'], drop=0.0).to(dev)
        self.model.load_state_dict(ck['model']); self.model.eval()
        self.dev, self.cfg, self.ckpt = dev, ck['cfg'], ckpt
        self.block = ck['cfg']['block_size']
        self.special = ck.get('special') or {}       # user · assistant · eot (· tool · result · end: 도구 SFT 후)
        self.ban = self.tok.unk_ids
        self.n_params = sum(p.numel() for p in self.model.parameters())
        self.name = os.path.basename(os.path.dirname(os.path.abspath(ckpt)))

    def info(self):
        c = self.cfg
        return "{} · {:.1f}M · {}층 {}차원 · vocab {:,} · 문맥 {} · {}".format(
            self.name, self.n_params / 1e6, c['n_layer'], c['n_embd'], c['vocab_size'], self.block, self.dev)

    # ── 채팅 템플릿: <|user|> q <|assistant|> a <|endoftext|> ...
    def encode_chat(self, turns):
        """turns: [(role, text), ...]. 마지막에 열린 <|assistant|>를 붙인다."""
        sp, ids = self.special, []
        for role, text in turns:
            if role == 'user':
                ids += [sp['user']] + self.tok.encode(text)
            elif role == 'assistant':
                ids += [sp['assistant']] + self.tok.encode(text) + [sp['eot']]
        return ids + [sp['assistant']]

    @torch.no_grad()
    def generate(self, ids, n=300, temp=0.7, top_k=50, rep=1.2, stop=None, allow=None):
        """ids(프롬프트)에 이어 최대 n토큰. 토큰 id를 하나씩 yield. stop 토큰을 뽑으면 그것까지 내고 끝.

        allow: 이 호출 동안 허용할 토큰 id 집합 (None이면 전부). 문법 제약용.
        """
        m = self.model
        # <|user|>도 정지 토큰: 단일 턴만 배운 모델이 답 끝에 다음 user 턴을 이어 쓴다 (memory: multi-turn-sft-needed)
        stop = set(stop or [self.special.get('eot', 1), self.special.get('user', -1)])
        if len(ids) > self.block - 1:
            ids = ids[-(self.block - 1):]           # 문맥 초과 시 앞을 버린다 — 예산 관리는 loop.py 몫
        idx = torch.tensor([ids], device=self.dev)
        caches, cur, pos = m.empty_cache(), idx, 0
        gen = []
        allow_mask = None
        if allow is not None:
            allow_mask = torch.full((self.cfg['vocab_size'],), float('-inf'), device=self.dev)
            allow_mask[list(allow)] = 0
        for _ in range(n):
            if pos + cur.shape[1] > self.block:     # 캐시가 문맥을 넘으면 버리고 재시작
                keep = idx[:, -(self.block // 2):]
                caches, cur, pos = m.empty_cache(), keep, 0
            logits, caches = m(cur, caches=caches, pos=pos)
            pos += cur.shape[1]
            lg = logits[0, -1, :].float()
            for t in set(gen):
                lg[t] = lg[t] * rep if lg[t] < 0 else lg[t] / rep
            lg = lg / max(1e-6, temp)
            if self.ban:
                lg[self.ban] = float('-inf')
            if allow_mask is not None:
                lg = lg + allow_mask
            if top_k:
                v, _ = torch.topk(lg, min(top_k, lg.numel()))
                lg[lg < v[-1]] = float('-inf')
            nx = int(torch.multinomial(F.softmax(lg, -1), 1))
            gen.append(nx)
            cur = torch.tensor([[nx]], device=self.dev)
            idx = torch.cat((idx, cur), 1)
            yield nx
            if nx in stop:
                break

    def decode(self, ids):
        return self.tok.decode(ids).replace('<|endoftext|>', '')


class Streamer:
    """토큰 → 화면에 찍을 글자 델타. 바이트 폴백 토큰이 반쯤 온 상태(U+FFFD)를 찍지 않도록
    `hold`토큰 뒤에서 따라간다. CLI·웹이 같이 쓴다."""
    def __init__(self, lm, hold=3):
        self.lm, self.hold, self.ids, self.printed = lm, hold, [], ''

    def feed(self, t):
        self.ids.append(t)
        if len(self.ids) <= self.hold:
            return ''
        text = self.lm.decode(self.ids[:-self.hold])
        d = text[len(self.printed):] if len(text) > len(self.printed) else ''
        self.printed = text if d else self.printed
        return d

    def finish(self):
        full = self.lm.decode(self.ids)
        d = full[len(self.printed):]
        self.printed = full
        return d
