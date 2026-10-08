"""모델 로드 + 샘플링 루프 (KV 캐시 · 생성 토큰만 반복 페널티 · <unk> 금지 · 허용 집합).

serve.py의 generate()를 하네스용으로 다시 쓴 것. 달라진 점:
  - KV 캐시 사용 (model_v2.generate와 같은 방식). 22M이라도 500토큰이면 캐시 없이는 135,460 토큰-순전파.
  - `allow`: 호출 전체에 허용할 토큰 집합을 제한하는 최소 훅. 단계별 문법 상태 머신은 아직 없다.
  - 토큰을 하나씩 yield 한다 (CLI에서 흘려 보여주기 위해).

페널티는 **생성한 토큰만** 깎는다. 프롬프트(지문)까지 깎으면 지문의 답을 못 베껴 와서 RAG가 죽는다
(run24 실측, serve.py 주석). CTRL 방식: 음수 logit은 곱하고 양수는 나눈다.
"""
import codecs
import os

import torch
from torch.nn import functional as F

import _paths                                    # noqa: F401
from bpe import BPE
from model_v2 import GPTv2


class GenerationCancelled(Exception):
    pass


def checkpoint_tool_mode(ck, special, vocab_size):
    """체크포인트 도구 규격을 검증한다. tool_mode가 없으면 기존 텍스트 주입 모델이다."""
    mode = ck.get('tool_mode')
    if mode is None:
        return 'legacy'
    if mode not in ('forced', 'auto'):
        raise ValueError('알 수 없는 tool_mode: {}'.format(mode))
    required = ('user', 'assistant', 'eot', 'tool', 'end', 'result')
    for key in required:
        value = special.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value < vocab_size:
            raise ValueError('도구 모델 특수 토큰이 없거나 범위를 벗어났다: ' + key)
    if len({special[key] for key in required}) != len(required):
        raise ValueError('도구 모델 특수 토큰 ID가 겹친다')
    return mode


class LM:
    def __init__(self, ckpt, device='cpu'):
        dev = device if (device == 'cpu' or torch.backends.mps.is_available()) else 'cpu'
        ck = torch.load(ckpt, map_location=dev, weights_only=False)
        if not isinstance(ck, dict) or not isinstance(ck.get('cfg'), dict) or not isinstance(ck.get('tokenizer'), dict):
            raise ValueError('체크포인트 metadata가 없다')
        meta, cfg = ck['tokenizer'], ck['cfg']
        if meta.get('kind') != 'bpe' or cfg.get('arch') != 'v2':
            raise ValueError('하네스는 arch v2 + BPE 체크포인트만 지원한다')
        for key in ('n_layer', 'n_embd', 'n_head', 'block_size', 'vocab_size'):
            if not isinstance(cfg.get(key), int) or cfg[key] <= 0:
                raise ValueError('잘못된 모델 설정: ' + key)
        if not isinstance(meta.get('vocab'), list) or not isinstance(meta.get('merges'), list):
            raise ValueError('잘못된 BPE tokenizer metadata')
        if len(meta['vocab']) != cfg['vocab_size']:
            raise ValueError('tokenizer/model vocab 크기가 다르다')
        special = ck.get('special') or {}
        for key in ('user', 'assistant', 'eot'):
            value = special.get(key)
            if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value < cfg['vocab_size']:
                raise ValueError('필수 특수 토큰이 없거나 범위를 벗어났다: ' + key)
        if len({special['user'], special['assistant'], special['eot']}) != 3:
            raise ValueError('user/assistant/eot 토큰 ID가 겹친다')
        tool_mode = checkpoint_tool_mode(ck, special, cfg['vocab_size'])
        if not isinstance(ck.get('model'), dict):
            raise ValueError('모델 state_dict가 없다')
        self.tok = BPE([tuple(m) for m in meta['merges']], list(meta['vocab']))
        self.model = GPTv2(cfg, drop=0.0).to(dev)
        self.model.load_state_dict(ck['model']); self.model.eval()
        self.dev, self.cfg, self.ckpt = dev, cfg, ckpt
        self.block = cfg['block_size']
        self.special = special
        self.tool_mode = tool_mode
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
    def generate(self, ids, n=300, temp=0.7, top_k=50, rep=1.2, stop=None, allow=None,
                 cancel_event=None, stop_state=None):
        """ids(프롬프트)에 이어 최대 n토큰. 토큰 id를 하나씩 yield. stop 토큰은 내보내지 않는다.

        allow: 이 호출 동안 허용할 토큰 id 집합 (None이면 전부). 문법 제약용.
        """
        m = self.model
        if stop_state is not None:
            stop_state.clear()
            stop_state.update(token=None, exhausted=False)
        # <|user|>도 정지 토큰: 단일 턴만 배운 모델이 답 끝에 다음 user 턴을 이어 쓴다 (memory: multi-turn-sft-needed)
        stop = set(stop or [self.special.get('eot', 1), self.special.get('user', -1)])
        if not ids:
            raise ValueError('프롬프트가 비었다')
        if len(ids) + n > self.block:
            raise ValueError('문맥 초과: 프롬프트 {} + 생성 {} > {}'.format(len(ids), n, self.block))
        if cancel_event is not None and cancel_event.is_set():
            raise GenerationCancelled()
        idx = torch.tensor([ids], device=self.dev)
        caches, cur, pos = m.empty_cache(), idx, 0
        gen = []
        allow_mask = None
        if allow is not None:
            allow_mask = torch.full((self.cfg['vocab_size'],), float('-inf'), device=self.dev)
            allow_mask[list(allow)] = 0
        for _ in range(n):
            if cancel_event is not None and cancel_event.is_set():
                raise GenerationCancelled()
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
            if cancel_event is not None and cancel_event.is_set():
                raise GenerationCancelled()
            if nx in stop:
                if stop_state is not None:
                    stop_state['token'] = nx
                break
            gen.append(nx)
            cur = torch.tensor([[nx]], device=self.dev)
            idx = torch.cat((idx, cur), 1)
            yield nx
        else:
            if stop_state is not None:
                stop_state['exhausted'] = True

    def decode(self, ids):
        return self.tok.decode(ids).replace('<|endoftext|>', '')


class Streamer:
    """토큰 → 화면 델타. 연속 바이트 폴백은 증분 UTF-8 디코더로 완성된 문자만 낸다."""
    def __init__(self, lm):
        self.lm, self.ids = lm, []
        self._decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
        self._in_bytes = False

    def _flush_bytes(self, final=True):
        if not self._in_bytes:
            return ''
        text = self._decoder.decode(b'', final=final)
        if final:
            self._decoder.reset()
            self._in_bytes = False
        return text

    def feed(self, t):
        self.ids.append(t)
        tok = self.lm.tok
        value = tok.vocab[t] if 0 <= t < len(tok.vocab) else None
        byte = tok._byte_val.get(value) if value is not None and tok.byte_fallback else None
        if byte is not None:
            self._in_bytes = True
            return self._decoder.decode(bytes([byte]), final=False)
        return self._flush_bytes() + self.lm.decode([t])

    def finish(self):
        return self._flush_bytes()
