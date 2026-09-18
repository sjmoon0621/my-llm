"""하네스 루프 — 라우팅 → 도구 실행 → 결과를 프롬프트에 주입 → 생성 → 이력.

원칙 (notes/24 §5): 1턴 1도구, 최대 2홉 · 결과는 짧게 · 문맥 예산은 하네스가 · 판단은 최소한만 모델에.

두 가지 모드:
  forced  라우터(정규식·BM25 점수)가 도구를 고르고, 결과를 **user 턴 안에** 지문처럼 넣는다.
          run24가 배운 RAG 형식 그대로: "{지문}\\n\\n질문: {q}". 도구 SFT 전에도 돈다.
  auto    모델이 <|tool|>name args<|end|>를 내면 실행해 <|result|>로 돌려준다.
          체크포인트에 tool/result/end 특수 토큰이 있어야 켜진다 (도구 SFT 후).
"""
import time

import _paths                                    # noqa: F401
from tools import calc, clock, route, wants_search


class Session:
    def __init__(self, lm, search=None):
        self.lm = lm
        self.search = search
        self.tools = {'calc': True, 'clock': True, 'search': search is not None}
        self.rag_min = 25.0            # BM25 최고 점수 문턱. 질문 단서(tools.QUESTION_CUE)와 함께 쓴다
        self.rag_k = 1
        self.keep_turns = 0            # 이력 몇 턴을 모델에 넣나. run24는 단일 턴 학습이라 0
        self.gen = dict(n=300, temp=0.7, top_k=50, rep=1.2)
        self.mode = 'auto' if 'tool' in lm.special else 'forced'
        self.history = []              # [(role, text)] 원문 (지문 제외)
        self.last = {}

    # ── 한 턴
    def step(self, msg):
        """이벤트를 yield: ('tool', name, arg, result) · ('prompt', n_tokens) · ('token', id) · ('done', text, n, sec)"""
        t0 = time.time()
        tool, arg, result = self._route(msg)
        yield ('tool', tool, arg, result)

        user = self._compose(msg, tool, arg, result)
        turns = self.history[-2 * self.keep_turns:] if self.keep_turns else []
        ids = self.lm.encode_chat(turns + [('user', user)])
        budget = self.lm.block - self.gen['n'] - 2
        while len(ids) > budget and turns:            # 예산 초과: 오래된 이력부터 버린다
            turns = turns[2:]
            ids = self.lm.encode_chat(turns + [('user', user)])
        if len(ids) > budget and tool == 'search':    # 그래도 넘치면 지문을 자른다
            over = len(ids) - budget
            result = [(t, x[:max(50, len(x) - over * 2)], s) for t, x, s in result]
            user = self._compose(msg, tool, arg, result)
            ids = self.lm.encode_chat(turns + [('user', user)])
        yield ('prompt', len(ids))

        out = []
        for t in self.lm.generate(ids, **self.gen):
            out.append(t)
            yield ('token', t)
        text = self.lm.decode(out).strip()
        self.history += [('user', msg), ('assistant', text)]
        self.last = dict(tool=tool, arg=arg, prompt_tokens=len(ids), gen_tokens=len(out),
                         turns_used=len(turns) // 2, user_turn=user, sec=time.time() - t0)
        yield ('done', text, len(out), time.time() - t0)

    # ── 라우팅 (forced)
    def _route(self, msg):
        r = route(msg)
        if r and self.tools.get(r[0]):
            name, arg = r
            return name, arg, calc(arg) if name == 'calc' else clock()
        if self.tools.get('search') and self.search is not None and wants_search(msg):
            hits = self.search(msg, self.rag_k)
            if hits and hits[0][2] >= self.rag_min:
                return 'search', msg, hits
        return None, None, None

    # ── 결과를 user 턴에 (run24 RAG 형식)
    @staticmethod
    def _compose(msg, tool, arg, result):
        if tool == 'search':
            return '{}\n\n질문: {}'.format('\n'.join(x for _, x, _ in result), msg)
        if tool == 'calc':
            return '계산: {} = {}\n\n질문: {}'.format(arg, result, msg)
        if tool == 'clock':
            return '지금: {}\n\n질문: {}'.format(result, msg)
        return msg

    def clear(self):
        self.history = []
