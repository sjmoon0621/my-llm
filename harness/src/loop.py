"""하네스 루프 — 라우팅 → 도구 실행 → 결과를 프롬프트에 주입 → 생성 → 이력.

원칙 (notes/24 §5): 1턴 1도구, 최대 2홉 · 결과는 짧게 · 문맥 예산은 하네스가 · 판단은 최소한만 모델에.

현재는 forced 모드만 구현되어 있다. 라우터(정규식·BM25 점수)가 도구를 고르고, 결과를
**user 턴 안에** 지문처럼 넣는다. run24가 배운 RAG 형식 그대로:
"{지문}\\n\\n질문: {q}". 특수 토큰 존재만으로 미구현 auto 프로토콜을 켜지 않는다.
"""
import time

import _paths                                    # noqa: F401
from gen import GenerationCancelled
from tools import calc, clock, route, wants_search


class ContextBudgetError(ValueError):
    """질문과 채팅 마커만으로 모델 문맥 예산을 넘었을 때."""


class Session:
    def __init__(self, lm, search=None):
        self.lm = lm
        self.search = search
        self.tools = {'calc': True, 'clock': True, 'search': search is not None}
        self.rag_min = 25.0            # BM25 최고 점수 문턱. 질문 단서(tools.QUESTION_CUE)와 함께 쓴다
        self.rag_k = 1
        self.keep_turns = 0            # 이력 몇 턴을 모델에 넣나. run24는 단일 턴 학습이라 0
        self.gen = dict(n=300, temp=0.7, top_k=50, rep=1.2)
        self.mode = 'forced'
        self._histories = {}           # conversation_id -> [(role, text)] 원문 (지문 제외)
        self._last = {}

    @staticmethod
    def _conversation_id(conversation_id):
        return str(conversation_id or 'default')

    def history_for(self, conversation_id=None):
        return self._histories.setdefault(self._conversation_id(conversation_id), [])

    def set_history(self, conversation_id, turns):
        self._histories[self._conversation_id(conversation_id)] = list(turns)

    def restore(self, conversation_id, turns):
        """서버 재시작 뒤 브라우저 이력을 최초 한 번만 복원한다."""
        key = self._conversation_id(conversation_id)
        if key in self._histories:
            return False
        if not isinstance(turns, list) or len(turns) > 200:
            raise ValueError('복원 이력 형식이 잘못됐다')
        clean, expected = [], 'user'
        for item in turns:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError('복원 이력 형식이 잘못됐다')
            role, text = item
            if role != expected or not isinstance(text, str) or len(text) > 100000:
                raise ValueError('복원 이력 형식이 잘못됐다')
            clean.append((role, text))
            expected = 'assistant' if role == 'user' else 'user'
        if expected != 'user':
            raise ValueError('복원 이력은 완료된 user/assistant 쌍이어야 한다')
        self._histories[key] = clean
        return True

    def last_for(self, conversation_id=None):
        return self._last.get(self._conversation_id(conversation_id), {})

    def execution_settings(self):
        """한 요청이 끝날 때까지 사용할 설정의 불변 사본."""
        return dict(gen=dict(self.gen), tools=dict(self.tools), rag_min=self.rag_min,
                    rag_k=self.rag_k, keep_turns=self.keep_turns)

    # CLI와 기존 호출부의 단일 세션 API를 유지한다.
    @property
    def history(self):
        return self.history_for()

    @history.setter
    def history(self, value):
        self._histories['default'] = value

    @property
    def last(self):
        return self.last_for()

    @last.setter
    def last(self, value):
        self._last['default'] = value

    # ── 한 턴
    def step(self, msg, conversation_id=None, cancel_event=None, execution=None):
        """이벤트를 yield: ('tool', name, arg, result) · ('prompt', n_tokens) · ('token', id) · ('done', text, n, sec)"""
        t0 = time.time()
        if cancel_event is not None and cancel_event.is_set():
            raise GenerationCancelled()
        execution = dict(execution or self.execution_settings())
        gen = dict(execution['gen'])     # 실행 중 설정 변경이 이 요청의 예산/샘플링을 바꾸지 않게 고정
        n = gen.get('n')
        if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= self.lm.block - 2:
            raise ValueError('생성 토큰은 1~{}여야 한다'.format(self.lm.block - 2))
        tool, arg, result = self._route(msg, execution)

        user = self._compose(msg, tool, arg, result)
        history = self.history_for(conversation_id)
        keep_turns = execution['keep_turns']
        turns = history[-2 * keep_turns:] if keep_turns else []
        ids = self.lm.encode_chat(turns + [('user', user)])
        budget = self.lm.block - n
        while len(ids) > budget and turns:            # 예산 초과: 오래된 이력부터 버린다
            turns = turns[2:]
            ids = self.lm.encode_chat(turns + [('user', user)])
        if len(ids) > budget and tool == 'search':    # 그래도 넘치면 지문을 토큰 단위로 자른다
            result, user, ids = self._fit_search(msg, arg, result, turns, budget)
        if len(ids) > budget:
            raise ContextBudgetError(
                '질문이 너무 길다: 프롬프트 {}토큰, 허용 {}토큰 '
                '(문맥 {} - 생성 {})'.format(len(ids), budget, self.lm.block, n))
        yield ('tool', tool, arg, result)
        yield ('prompt', len(ids))

        out = []
        for t in self.lm.generate(ids, cancel_event=cancel_event, **gen):
            if cancel_event is not None and cancel_event.is_set():
                raise GenerationCancelled()
            out.append(t)
            yield ('token', t)
        text = self.lm.decode(out).strip()
        self._last[self._conversation_id(conversation_id)] = dict(
            tool=tool, arg=arg, prompt_tokens=len(ids), gen_tokens=len(out),
            turns_used=len(turns) // 2, user_turn=user, prompt_turns=turns + [('user', user)],
            block=self.lm.block, ckpt=getattr(self.lm, 'ckpt', ''), sec=time.time() - t0)
        yield ('done', text, len(out), time.time() - t0)
        # 소비자가 done 전달까지 마치고 generator를 재개했을 때만 이력을 확정한다.
        history += [('user', msg), ('assistant', text)]

    def _fit_search(self, msg, arg, result, turns, budget):
        """검색 지문만 BPE 토큰 prefix로 줄이고 최종 채팅 인코딩을 다시 확인한다."""
        empty = [(t, '', s) for t, _, s in result]
        base_user = self._compose(msg, 'search', arg, empty)
        base_ids = self.lm.encode_chat(turns + [('user', base_user)])
        if len(base_ids) > budget:
            return empty, base_user, base_ids

        tokenized = [self.lm.tok.encode(x) for _, x, _ in result]

        def with_limit(limit):
            q, r = divmod(max(0, limit), max(1, len(result)))
            fitted = []
            for i, ((title, _, score), toks) in enumerate(zip(result, tokenized)):
                take = min(len(toks), q + (1 if i < r else 0))
                # 바이트 폴백 중간에서 끊으면 U+FFFD가 생길 수 있다. 완성된 prefix까지만 쓴다.
                text = self.lm.tok.decode(toks[:take])
                while take and text.endswith('\ufffd'):
                    take -= 1
                    text = self.lm.tok.decode(toks[:take])
                fitted.append((title, text, score))
            user = self._compose(msg, 'search', arg, fitted)
            return fitted, user, self.lm.encode_chat(turns + [('user', user)])

        lo, hi = 0, sum(map(len, tokenized))
        best = (empty, base_user, base_ids)
        while lo <= hi:
            mid = (lo + hi) // 2
            candidate = with_limit(mid)
            if len(candidate[2]) <= budget:
                best = candidate
                lo = mid + 1
            else:
                hi = mid - 1
        return best

    # ── 라우팅 (forced)
    def _route(self, msg, execution=None):
        execution = execution or self.execution_settings()
        enabled = execution['tools']
        r = route(msg)
        if r and enabled.get(r[0]):
            name, arg = r
            return name, arg, calc(arg) if name == 'calc' else clock()
        if enabled.get('search') and self.search is not None and wants_search(msg):
            hits = self.search(msg, execution['rag_k'])
            if hits and hits[0][2] >= execution['rag_min']:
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

    def clear(self, conversation_id=None):
        key = self._conversation_id(conversation_id)
        self._histories[key] = []
        self._last.pop(key, None)
