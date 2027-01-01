"""하네스 루프 — legacy 텍스트 주입과 forced/auto 도구 토큰 규격을 실행한다.

체크포인트에 ``tool_mode``가 없으면 run24와 같은 user-turn 텍스트 주입을 유지한다.
forced/auto 체크포인트는 TOOL_FORMAT.md와 같은 특수 토큰 시퀀스를 쓰며, 저장된 이력도
문자열 기록에서 현재 모델 토크나이저로 다시 인코딩한다.
"""
import datetime
import json
import re
import time

import _paths                                    # noqa: F401
from gen import GenerationCancelled
from tools import calc, clock, compress_passage, looks_like_schedule_request, resolve_followup_query, route, wants_search


TOOLS = ('calc', 'clock', 'search', 'memo', 'schedule')
CALL_TOKEN_LIMIT = 64
_DIGIT_MATH_RE = re.compile(r'^[0-9.,+\-*/=()% ]+$')
_WD = '월화수목금토일'


class ContextBudgetError(ValueError):
    """질문과 채팅 마커만으로 모델 문맥 예산을 넘었을 때."""


class ToolProtocolError(ValueError):
    """모델이 허용되지 않거나 끝나지 않은 도구 호출을 썼을 때."""


class Session:
    def __init__(self, lm, search=None, router=None, organizer=None):
        self.lm = lm
        self.search = search
        self.router = router
        self.organizer = organizer
        self.search_assist = True      # auto: 모델이 도구를 안 부르면 하네스가 검색할지 정한다
        self.web_search = True         # 기본 on: 최신성 질의 직행 · 로컬 미달 시 웹 폴백
        self.max_tool_hops = 2         # DeepSeek-V3.2식 단일 턴 최대 도구 호출 횟수
        self.tools = {'calc': True, 'clock': True, 'search': search is not None,
                      'memo': organizer is not None, 'schedule': organizer is not None}
        self.rag_min = 25.0
        self.rag_k = 1
        self.rag_compress = 0          # 0이면 원문 문단 전체, >0이면 질문과 겹치는 상위 N문장만
        self.system_prompt = ''        # <|system|> 지원 체크포인트에서만 프롬프트 맨 앞에 붙인다
        self.keep_turns = 0
        self.gen = dict(n=300, temp=0.3, top_k=50, min_p=0.08, rep=1.2)
        self.mode = getattr(lm, 'tool_mode', None) or 'legacy'
        self.think = 'auto' if getattr(lm, 'think_mode', 'off') == 'adaptive' else 'off'
        self._rep_exempt_cache = (None, None)
        self._histories = {}           # conversation_id -> [(role, text)] (공개 호환 API)
        self._records = {}             # conversation_id -> [{user, assistant, tool?}]
        self._last = {}

    @staticmethod
    def _conversation_id(conversation_id):
        return str(conversation_id or 'default')

    def history_for(self, conversation_id=None):
        return self._histories.setdefault(self._conversation_id(conversation_id), [])

    @staticmethod
    def _record_tools(record):
        tools = record.get('tools')
        if isinstance(tools, list) and tools:
            return tools
        tool = record.get('tool')
        return [tool] if isinstance(tool, dict) else []

    @staticmethod
    def _clean_tool_entry(tool):
        if not isinstance(tool, dict) or tool.get('name') not in TOOLS:
            raise ValueError('복원 도구 이력 형식이 잘못됐다')
        arg = tool.get('arg')
        if arg is not None and not isinstance(arg, str):
            raise ValueError('복원 도구 인자 형식이 잘못됐다')
        return dict(name=tool['name'], arg=arg or '', result=tool.get('result'))

    @classmethod
    def _clean_records(cls, records):
        clean = []
        for item in records:
            if not isinstance(item, dict):
                raise ValueError('복원 이력 형식이 잘못됐다')
            user, assistant = item.get('user'), item.get('assistant')
            if not isinstance(user, str) or not isinstance(assistant, str):
                raise ValueError('복원 이력 형식이 잘못됐다')
            raw_tools = item.get('tools')
            if isinstance(raw_tools, list) and raw_tools:
                clean_tools = [cls._clean_tool_entry(t) for t in raw_tools]
                tool = clean_tools[0]
            else:
                raw_tool = item.get('tool')
                tool = cls._clean_tool_entry(raw_tool) if raw_tool is not None else None
                clean_tools = [tool] if tool is not None else []
            clean.append(dict(user=user, assistant=assistant, tool=tool, tools=clean_tools))
        return clean

    @staticmethod
    def _records_from_turns(turns):
        if len(turns) % 2:
            raise ValueError('복원 이력은 완료된 user/assistant 쌍이어야 한다')
        records = []
        for i in range(0, len(turns), 2):
            u, a = turns[i], turns[i + 1]
            if (not isinstance(u, (list, tuple)) or len(u) != 2 or u[0] != 'user' or
                    not isinstance(a, (list, tuple)) or len(a) != 2 or a[0] != 'assistant' or
                    not isinstance(u[1], str) or not isinstance(a[1], str)):
                raise ValueError('복원 이력 형식이 잘못됐다')
            records.append(dict(user=u[1], assistant=a[1], tool=None, tools=[]))
        return records

    def set_history(self, conversation_id, turns):
        """완료된 이력을 원문으로 저장한다. dict record면 도구 호출·결과도 보존한다."""
        key = self._conversation_id(conversation_id)
        if not isinstance(turns, list):
            raise ValueError('복원 이력 형식이 잘못됐다')
        records = self._clean_records(turns) if turns and isinstance(turns[0], dict) \
            else self._records_from_turns(turns)
        self._records[key] = records
        self._histories[key] = [(role, text) for r in records
                                for role, text in (('user', r['user']), ('assistant', r['assistant']))]

    def restore(self, conversation_id, turns):
        key = self._conversation_id(conversation_id)
        if key in self._histories:
            return False
        if not isinstance(turns, list) or len(turns) > 200:
            raise ValueError('복원 이력 형식이 잘못됐다')
        for item in turns:
            texts = (item.get('user'), item.get('assistant')) if isinstance(item, dict) \
                else ((item[1],) if isinstance(item, (list, tuple)) and len(item) == 2 else ())
            if not texts or any(not isinstance(text, str) or len(text) > 100000 for text in texts):
                raise ValueError('복원 이력 형식이 잘못됐다')
        self.set_history(key, turns)
        return True

    def _records_for(self, conversation_id=None):
        key = self._conversation_id(conversation_id)
        if key not in self._records:
            self._records[key] = self._records_from_turns(self.history_for(key))
        return self._records[key]

    def last_for(self, conversation_id=None):
        return self._last.get(self._conversation_id(conversation_id), {})

    def execution_settings(self):
        return dict(gen=dict(self.gen), tools=dict(self.tools), rag_min=self.rag_min,
                    rag_k=self.rag_k, rag_compress=self.rag_compress,
                    search_assist=self.search_assist, web_search=self.web_search,
                    max_tool_hops=self.max_tool_hops, system_prompt=self.system_prompt,
                    keep_turns=self.keep_turns, think=self.think)

    def _active_system(self, execution):
        sp = getattr(self.lm, 'special', None) or {}
        if not isinstance(sp.get('system'), int):
            return ''
        raw = str(execution.get('system_prompt', self.system_prompt) or '').strip()
        tools = execution.get('tools') or self.tools
        if (execution.get('web_search', self.web_search)
                and tools.get('search')
                and self.search is not None
                and getattr(self.search, 'has_web', False)
                and '오늘 날짜:' not in raw):
            now = datetime.datetime.now()
            today_line = '오늘 날짜: {} ({})'.format(now.strftime('%Y-%m-%d'), _WD[now.weekday()])
            return (raw + '\n' + today_line) if raw else today_line
        return raw

    def _system_ids(self, system_text):
        if not system_text:
            return []
        return [self.lm.special['system']] + self.lm.tok.encode(system_text)

    @property
    def history(self):
        return self.history_for()

    @history.setter
    def history(self, value):
        self.set_history('default', value)

    @property
    def last(self):
        return self.last_for()

    @last.setter
    def last(self, value):
        self._last['default'] = value

    def step(self, msg, conversation_id=None, cancel_event=None, execution=None):
        """이벤트: tool · prompt · token · done. 내부 도구 호출 토큰은 화면에 내보내지 않는다."""
        if self.mode == 'legacy':
            yield from self._step_legacy(msg, conversation_id, cancel_event, execution)
        else:
            yield from self._step_protocol(msg, conversation_id, cancel_event, execution)

    @staticmethod
    def _check_cancel(cancel_event):
        if cancel_event is not None and cancel_event.is_set():
            raise GenerationCancelled()

    def _settings(self, execution):
        execution = dict(execution or self.execution_settings())
        gen = dict(execution['gen'])
        n = gen.get('n')
        if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= self.lm.block - 2:
            raise ValueError('생성 토큰은 1~{}여야 한다'.format(self.lm.block - 2))
        return execution, gen, n

    @staticmethod
    def _sample_args(gen):
        return {k: v for k, v in gen.items() if k not in ('n', 'rep_exempt_digits')}

    def _digit_exempt_ids(self):
        tok = getattr(self.lm, 'tok', None)
        vocab = getattr(tok, 'vocab', None) or []
        if not vocab:
            return frozenset()
        cid, cached = self._rep_exempt_cache
        if cid == id(tok):
            return cached
        exempt = set()
        for i in range(len(vocab)):
            try:
                s = tok.decode([i])
            except Exception:
                continue
            if s and _DIGIT_MATH_RE.match(s):
                exempt.add(i)
        frozen = frozenset(exempt)
        self._rep_exempt_cache = (id(tok), frozen)
        return frozen

    def _sample_kwargs(self, gen):
        kw = self._sample_args(gen)
        if gen.get('rep_exempt_digits'):
            kw['rep_exempt'] = self._digit_exempt_ids()
        return kw

    def _think_active(self, execution):
        if not getattr(self.lm, 'supports_think', False):
            return False
        think_pref = execution.get('think', self.think)
        return getattr(self.lm, 'think_mode', 'off') == 'adaptive' or think_pref in ('auto', 'on')

    def _generate_with_think(self, ids, answer_n, gen, stop, cancel_event, execution,
                             prefix_out=(), stop_out=None):
        """<|think|>...<|end|> 사고 토큰과 최종 답변 토큰을 분리 yield한다.

        반환값은 (ans_ids, think_text, total_gen_len)이며, 대화 이력에는 최종 답변만 남는다.
        stop_out이 주어지면 정지 토큰과 그 직전까지의 정확한 prompt_ids를 채운다(2-hop KV 보존용).
        """
        sample_kw = self._sample_kwargs(gen)
        if not self._think_active(execution):
            out = []
            for token in prefix_out:
                self._check_cancel(cancel_event)
                out.append(token)
                yield ('token', token)
            if answer_n:
                extra = dict(seed_gen=list(out)) if out else {}
                ans_state = {}
                for token in self.lm.generate(ids + out, n=answer_n, stop=stop,
                                              stop_state=ans_state, cancel_event=cancel_event,
                                              **sample_kw, **extra):
                    self._check_cancel(cancel_event)
                    out.append(token)
                    yield ('token', token)
                if stop_out is not None and ans_state.get('token') in stop:
                    stop_out.update(token=ans_state['token'], prompt_ids=list(ids) + list(out))
            return out, '', len(out)

        sp = self.lm.special
        tid, eid = sp['think'], sp['end']
        think_pref = execution.get('think', self.think)
        if think_pref not in ('auto', 'on', 'off'):
            think_pref = 'auto'
        total_n = len(prefix_out) + max(0, answer_n)
        th_ids = []
        ans_ids = []

        def _gen_ans(prompt_ids, max_toks, seed=()):
            rem = min(max(0, max_toks), max(0, self.lm.block - len(prompt_ids)))
            if rem <= 0:
                return
            base_p = list(prompt_ids)
            start_len = len(ans_ids)
            ans_state = {}
            extra = dict(seed_gen=list(seed)) if seed else {}
            for token in self.lm.generate(base_p, n=rem, stop=stop,
                                          stop_state=ans_state, cancel_event=cancel_event,
                                          **sample_kw, **extra):
                self._check_cancel(cancel_event)
                ans_ids.append(token)
                yield ('token', token)
            if stop_out is not None and ans_state.get('token') in stop:
                stop_out.update(token=ans_state['token'], prompt_ids=base_p + ans_ids[start_len:])

        def _read_think_after_open(open_ids, already_ids=()):
            """<|think|> 이후 사고 토큰을 <|end|>까지 읽은 뒤 답변을 생성한다."""
            cur_prompt = open_ids + list(already_ids)
            th_state = {}
            th_rem = min(max(0, total_n - len(already_ids)), max(0, self.lm.block - len(cur_prompt)))
            if th_rem > 0:
                for token in self.lm.generate(cur_prompt, n=th_rem, stop=set(stop) | {eid},
                                              stop_state=th_state, cancel_event=cancel_event,
                                              **sample_kw):
                    self._check_cancel(cancel_event)
                    th_ids.append(token)
                    yield ('think', token)
            if th_state.get('token') == eid:
                ans_prompt = open_ids + list(already_ids) + th_ids + [eid]
                ans_rem = total_n - len(already_ids) - len(th_ids)
                yield from _gen_ans(ans_prompt, ans_rem)
            elif stop_out is not None and th_state.get('token') in stop:
                stop_out.update(token=th_state['token'], prompt_ids=cur_prompt + list(th_ids))

        if think_pref == 'off':
            if prefix_out and prefix_out[0] != tid:
                for token in prefix_out:
                    self._check_cancel(cancel_event)
                    ans_ids.append(token)
                    yield ('token', token)
                yield from _gen_ans(ids + ans_ids, answer_n, seed=ans_ids)
            else:
                yield from _gen_ans(ids + [tid, eid], total_n)
            return ans_ids, '', len(ans_ids)

        if think_pref == 'on':
            nl_ids = self.lm.tok.encode('\n')
            open_ids = ids + [tid] + nl_ids
            if len(open_ids) >= self.lm.block:
                yield from _gen_ans(ids + [tid], total_n)
                return ans_ids, '', len(ans_ids)
            first_state = {}
            first_th = list(self.lm.generate(open_ids, n=1, stop=stop, ban={eid},
                                             stop_state=first_state, cancel_event=cancel_event,
                                             **sample_kw))
            if not first_th:
                if stop_out is not None and first_state.get('token') in stop:
                    stop_out.update(token=first_state['token'], prompt_ids=list(open_ids))
                return ans_ids, '', 0
            self._check_cancel(cancel_event)
            th_ids.append(first_th[0])
            yield ('think', first_th[0])
            yield from _read_think_after_open(open_ids, already_ids=first_th)
            return ans_ids, self.lm.decode(th_ids).strip(), len(th_ids) + len(ans_ids)

        # think_pref == 'auto'
        if prefix_out:
            if prefix_out[0] != tid:
                for token in prefix_out:
                    self._check_cancel(cancel_event)
                    ans_ids.append(token)
                    yield ('token', token)
                yield from _gen_ans(ids + ans_ids, answer_n, seed=ans_ids)
                return ans_ids, '', len(ans_ids)
            open_ids = ids + [tid]
        else:
            peek_state = {}
            peek = list(self.lm.generate(ids, n=1, stop=stop, stop_state=peek_state,
                                         cancel_event=cancel_event, **sample_kw))
            if not peek:
                if stop_out is not None and peek_state.get('token') in stop:
                    stop_out.update(token=peek_state['token'], prompt_ids=list(ids))
                return ans_ids, '', 0
            if peek[0] != tid:
                self._check_cancel(cancel_event)
                ans_ids.append(peek[0])
                yield ('token', peek[0])
                yield from _gen_ans(ids + ans_ids, max(0, total_n - 1), seed=ans_ids)
                return ans_ids, '', len(ans_ids)
            open_ids = ids + [tid]

        inner_state = {}
        inner = list(self.lm.generate(open_ids, n=1, stop=set(stop) | {eid},
                                      stop_state=inner_state, cancel_event=cancel_event,
                                      **sample_kw))
        if inner_state.get('token') == eid:
            # Auto Thinking OFF (<|think|><|end|> answer)
            yield from _gen_ans(open_ids + [eid], total_n)
            return ans_ids, '', len(ans_ids)
        if not inner:
            if stop_out is not None and inner_state.get('token') in stop:
                stop_out.update(token=inner_state['token'], prompt_ids=list(open_ids))
            return ans_ids, '', 0
        self._check_cancel(cancel_event)
        th_ids.append(inner[0])
        yield ('think', inner[0])
        yield from _read_think_after_open(open_ids, already_ids=inner)
        return ans_ids, self.lm.decode(th_ids).strip(), len(th_ids) + len(ans_ids)

    @staticmethod
    def _greedy_args():
        """도구 판단과 호출은 늘 1순위 토큰 — 온도로 뽑으면 같은 질문에 도구를 불렀다 안 불렀다 한다."""
        return dict(temp=1e-4, top_k=1, min_p=0.0, rep=1.0)

    def _hits_relevant(self, hits, rag_min):
        if not hits:
            return False
        checker = getattr(self.search, 'is_relevant', None)
        if callable(checker):
            return bool(checker(hits, rag_min))
        return hits[0][2] >= rag_min

    @staticmethod
    def _compress_hits(q, hits, execution):
        keep = int(execution.get('rag_compress') or 0)
        if keep <= 0 or not hits:
            return hits
        return [(title, compress_passage(q, text, keep), score) for title, text, score in hits]

    def _run_search(self, q, execution):
        if getattr(self.search, 'has_web', False):
            return self.search(
                q, execution['rag_k'],
                rag_min=execution['rag_min'],
                web_enabled=execution.get('web_search', self.web_search),
            )
        return self.search(q, execution['rag_k'])

    def _tool_call_allow_fn(self, execution):
        sp = getattr(self.lm, 'special', None) or {}
        tok = getattr(self.lm, 'tok', None)
        end_id = sp.get('end')
        if tok is None or not isinstance(end_id, int):
            return None
        enabled = [
            name for name in TOOLS
            if execution['tools'].get(name)
            and (name != 'search' or self.search is not None)
            and (name not in ('memo', 'schedule') or self.organizer is not None)
        ]
        if not enabled:
            return None
        paths, seen = [], set()
        for name in enabled:
            if name == 'clock':
                seq = tuple(tok.encode('clock') + [end_id])
                if (seq, True) not in seen:
                    seen.add((seq, True)); paths.append((seq, True))
            else:
                for seq in (tuple(tok.encode(name + ' ')), tuple(tok.encode(name) + tok.encode(' '))):
                    if seq and (seq, False) not in seen:
                        seen.add((seq, False)); paths.append((seq, False))
        if not paths:
            return None

        def allow_fn(step_gen):
            sg = tuple(step_gen)
            for path, is_term in paths:
                if not is_term and path == sg:
                    return None
            allowed = {path[len(sg)] for path, _ in paths if len(path) > len(sg) and path[:len(sg)] == sg}
            return allowed or None

        return allow_fn

    def _prune_oldest_search(self, records):
        """가장 오래된 미압축 search 결과 본문을 1줄 요약 스텁으로 축약한다(원본 비변경)."""
        for i, rec in enumerate(records):
            tlist = self._record_tools(rec)
            if not tlist:
                continue
            for j, t in enumerate(tlist):
                if t.get('name') != 'search' or t.get('_pruned'):
                    continue
                if len(self._result_text('search', t.get('result'))) <= 80:
                    continue
                rows = self._search_rows(t.get('result'))
                titles = ', '.join(title for title, _, _ in rows[:3] if title) or '생략'
                stub = [('이전 검색 요약', titles, 0.0)]
                new_t = dict(t, result=stub, _pruned=True)
                new_tlist = list(tlist)
                new_tlist[j] = new_t
                new_rec = dict(rec, tools=new_tlist, tool=new_tlist[0])
                new_records = list(records)
                new_records[i] = new_rec
                return new_records, True
        return records, False

    def _assist_search(self, msg, execution, cancel_event, records=None):
        """모델이 도구를 안 불렀을 때 (검색어, 검색 결과) 또는 None. 질문 단서 + 검색 관련성 문턱."""
        if not execution.get('search_assist', self.search_assist) or self.search is None or not execution['tools'].get('search'):
            return None
        if route(msg) is not None or not wants_search(msg):
            return None
        self._check_cancel(cancel_event)
        q = resolve_followup_query(msg, records)
        try:
            hits = self._run_search(q, execution)
        except GenerationCancelled:
            raise
        except Exception:
            return None
        return (q, self._compress_hits(q, hits, execution)) if self._hits_relevant(hits, execution['rag_min']) else None

    @staticmethod
    def _prompt_turns(records, msg):
        return [(role, text) for r in records
                for role, text in (('user', r['user']), ('assistant', r['assistant']))] + [('user', msg)]

    def _commit(self, conversation_id, msg, text, tool, tools=None):
        key = self._conversation_id(conversation_id)
        records = self._records_for(key)
        self.history_for(key).extend([('user', msg), ('assistant', text)])
        if tools is not None:
            clean_tools = list(tools)
            first_tool = clean_tools[0] if clean_tools else tool
        else:
            clean_tools = [tool] if tool else []
            first_tool = tool
        records.append(dict(user=msg, assistant=text, tool=first_tool, tools=clean_tools))

    def _remember(self, conversation_id, **values):
        self._last[self._conversation_id(conversation_id)] = values

    # ── run24 이전 체크포인트: 결과를 user 턴 텍스트로 주입
    def _step_legacy(self, msg, conversation_id, cancel_event, execution):
        t0 = time.time()
        self._check_cancel(cancel_event)
        execution, gen, n = self._settings(execution)
        tool, arg, result, decision = self._select_tool(
            msg, execution, cancel_event, records=self._records_for(conversation_id))
        # Legacy 모델은 인자 생성용 tool-token 구간이 없다. 분류기 label만으로 인자 없는
        # calc/memo/schedule을 고른 경우 None을 결과처럼 주입하지 않고 일반 답변으로 되돌린다.
        if tool in ('calc', 'memo', 'schedule') and not arg:
            missing_tool = tool
            tool, arg, result = None, None, None
            if decision is not None:
                decision = dict(decision, reason=(str(decision.get('reason') or '') +
                                                  ' · legacy {} 인자 없음'.format(missing_tool)).strip(' ·'))
        user = self._compose(msg, tool, arg, result)
        sys_text = self._active_system(execution)
        sys_ids = self._system_ids(sys_text)
        history = self.history_for(conversation_id)
        keep = execution['keep_turns']
        turns = history[-2 * keep:] if keep else []
        ids = sys_ids + self.lm.encode_chat(turns + [('user', user)])
        budget = self.lm.block - n
        while len(ids) > budget and turns:
            turns = turns[2:]
            ids = sys_ids + self.lm.encode_chat(turns + [('user', user)])
        if len(ids) > budget and tool == 'search':
            result, user, ids = self._fit_search(msg, arg, result, turns, budget, sys_ids=sys_ids)
        if len(ids) > budget:
            self._budget_error(len(ids), budget, n)
        yield ('tool', tool, arg, result)
        yield ('prompt', len(ids))
        out = []
        for token in self.lm.generate(ids, cancel_event=cancel_event, **gen):
            self._check_cancel(cancel_event)
            out.append(token)
            yield ('token', token)
        self._check_cancel(cancel_event)
        text = self.lm.decode(out).strip()
        sec = time.time() - t0
        shown_turns = ([('system', sys_text)] if sys_text else []) + turns + [('user', user)]
        self._remember(conversation_id, tool=tool, arg=arg, prompt_tokens=len(ids), gen_tokens=len(out),
                       turns_used=len(turns) // 2, user_turn=user, prompt_turns=shown_turns,
                       system_prompt=sys_text, block=self.lm.block, ckpt=getattr(self.lm, 'ckpt', ''),
                       mode=self.mode, decision=decision, sec=sec)
        yield ('done', text, len(out), sec)
        record_tool = dict(name=tool, arg=arg or '', result=result) if tool else None
        self._commit(conversation_id, msg, text, record_tool)

    # ── tool token 체크포인트
    def _step_protocol(self, msg, conversation_id, cancel_event, execution):
        t0 = time.time()
        self._check_cancel(cancel_event)
        execution, gen, _ = self._settings(execution)
        keep = execution['keep_turns']
        records = list(self._records_for(conversation_id)[-keep:] if keep else [])
        sys_text = self._active_system(execution)
        turn = self._auto_turn(records, msg, execution, gen, cancel_event, sys_text) if self.mode == 'auto' \
            else self._forced_turn(records, msg, execution, gen, cancel_event, sys_text)
        records, ids, tool, arg, result, decision, prefix_out, answer_n = turn
        sp = self.lm.special
        executed_tools = [(tool, arg, result)] if tool is not None else []
        defer_empty_tool = (
            self.mode == 'auto' and tool is None and self._think_active(execution)
            and bool(prefix_out) and prefix_out[0] == sp['think']
        )
        emitted_tool_event = False
        if not defer_empty_tool:
            yield ('tool', tool, arg, result)
            emitted_tool_event = True
        yield ('prompt', len(ids))

        max_hops = max(1, int(execution.get('max_tool_hops', self.max_tool_hops)))
        cur_ids, cur_prefix, cur_answer_n = ids, list(prefix_out), answer_n
        think_parts, total_gen, out = [], 0, []
        hop = len(executed_tools)
        while True:
            stop = {sp['eot'], sp['user']}
            if self.mode == 'auto' or executed_tools:
                stop.add(sp['tool'])
            seg_stop = {}
            seg_ans, seg_think, seg_gen = yield from self._generate_with_think(
                cur_ids, cur_answer_n, gen, stop, cancel_event, execution,
                prefix_out=cur_prefix, stop_out=seg_stop)
            if seg_think:
                think_parts.append(seg_think)
            total_gen += seg_gen
            if (self.mode == 'auto' and hop < max_hops
                    and seg_stop.get('token') == sp['tool']
                    and not self.lm.decode(seg_ans).strip()):
                hop_base = seg_stop.get('prompt_ids') or cur_ids
                next_name, next_arg, next_result, call_ids = self._execute_auto_call(
                    hop_base, records, msg, execution, gen, cancel_event, allow_schedule_guard=False)
                next_ids = (hop_base + call_ids + [sp['result']]
                            + self.lm.tok.encode(self._result_text(next_name, next_result)) + [sp['end']])
                if len(next_ids) > self.lm.block - 2:
                    if next_name == 'search':
                        reserve = min(gen['n'], 64)
                        next_result, next_ids = self._fit_protocol_search(
                            hop_base, call_ids, next_result, self.lm.block - reserve)
                    if len(next_ids) > self.lm.block - 2:
                        out = seg_ans
                        break
                yield ('tool', next_name, next_arg, next_result)
                emitted_tool_event = True
                executed_tools.append((next_name, next_arg, next_result))
                hop += 1
                cur_ids = next_ids
                cur_prefix = []
                cur_answer_n = min(gen['n'], max(1, self.lm.block - len(cur_ids)))
                continue
            out = seg_ans
            break

        if not emitted_tool_event and not executed_tools:
            yield ('tool', None, None, None)
        self._check_cancel(cancel_event)
        think_text = '\n\n'.join(p for p in think_parts if p)
        text = self.lm.decode(out)
        if think_text:
            text = text.lstrip('\n')
        text = text.strip()
        sec = time.time() - t0
        record_tools = [dict(name=n, arg=a or '', result=r) for n, a, r in executed_tools]
        last_tool = executed_tools[-1][0] if executed_tools else None
        last_arg = executed_tools[-1][1] if executed_tools else None
        self._remember(conversation_id, tool=last_tool, arg=last_arg, tools=record_tools,
                       prompt_tokens=len(ids), gen_tokens=total_gen,
                       turns_used=len(records), user_turn=msg, prompt_turns=self._prompt_turns(records, msg),
                       prompt_display=self._protocol_display(records, msg, last_tool, last_arg,
                                                             executed_tools[-1][2] if executed_tools else None,
                                                             sys_text, current_tools=executed_tools),
                       system_prompt=sys_text, block=self.lm.block, ckpt=getattr(self.lm, 'ckpt', ''),
                       mode=self.mode, think=think_text, decision=decision, sec=sec)
        yield ('done', text, total_gen, sec)
        record_tool = record_tools[0] if record_tools else None
        self._commit(conversation_id, msg, text, record_tool, tools=record_tools)

    def _forced_turn(self, records, msg, execution, gen, cancel_event, system_text=''):
        tool, arg, result, decision = self._select_tool(msg, execution, cancel_event, records=records)
        if tool is None:
            records, ids = self._fit_plain_protocol(records, msg, gen['n'], system_text)
            return records, ids, None, None, None, decision, [], gen['n']
        budget = self.lm.block - gen['n']
        records, base = self._fit_plain_protocol(records, msg, gen['n'], system_text)
        generated_arg = tool in ('calc', 'memo', 'schedule') and not arg
        if generated_arg:
            call_head = [self.lm.special['tool']] + self.lm.tok.encode(tool)
            room = self.lm.block - len(base + call_head)
            if room <= 0:
                self._budget_error(len(base + call_head), budget, gen['n'])
            stop_state = {}
            arg_ids = list(self.lm.generate(base + call_head, n=min(CALL_TOKEN_LIMIT, room),
                                            stop={self.lm.special['end'], self.lm.special['eot'],
                                                  self.lm.special['user']},
                                            stop_state=stop_state, cancel_event=cancel_event,
                                            **self._greedy_args()))
            if stop_state.get('token') != self.lm.special['end'] or len(arg_ids) >= CALL_TOKEN_LIMIT:
                raise ToolProtocolError('{} 도구 호출이 64토큰 안에 <|end|>로 끝나지 않았다'.format(tool))
            arg = self.lm.decode(arg_ids).strip()
            if not arg:
                raise ToolProtocolError('{} 도구 인자가 비었다'.format(tool))
            call = call_head + arg_ids + [self.lm.special['end']]
            self._check_cancel(cancel_event)
            if tool == 'calc':
                result = calc(arg)
            else:
                try:
                    result = self.organizer(tool, arg)
                except ValueError as e:
                    raise ToolProtocolError(str(e)) from e
        else:
            call = self._encode_call(tool, arg)
        while True:
            base = self._encode_protocol(records, msg, system_text)
            ids = base + call + [self.lm.special['result']] + self.lm.tok.encode(
                self._result_text(tool, result)) + [self.lm.special['end']]
            if len(ids) <= budget:
                break
            records, pruned = self._prune_oldest_search(records)
            if pruned:
                continue
            if records:
                records = records[1:]
                continue
            if tool == 'search':
                result, ids = self._fit_protocol_search(base, call, result, budget)
                if len(ids) <= budget:
                    break
            self._budget_error(len(ids), budget, gen['n'])
        return records, ids, tool, arg, result, decision, [], gen['n']

    def _execute_auto_call(self, call_prefix_ids, records, msg, execution, gen, cancel_event,
                           allow_schedule_guard=False):
        """<|tool|> 직후를 FSM 제약으로 생성·검증·실행하고 (name, arg, result, call_ids)를 돌려준다.

        사전 프로토콜 오류(미종료·64토큰 초과·비활성 도구·빈 인자)는 ToolProtocolError를 유지하고,
        런타임 도구 실행 예외(네트워크 오류·타임아웃 등)는 오류 문자열로 자가복구한다.
        """
        sp = self.lm.special
        call_head = call_prefix_ids + [sp['tool']]
        room = self.lm.block - len(call_head)
        if room <= 0:
            self._budget_error(len(call_head), self.lm.block - gen['n'], gen['n'])
        call_state = {}
        gen_kw = dict(self._greedy_args())
        allow_fn = self._tool_call_allow_fn(execution)
        if allow_fn is not None:
            gen_kw['allow_fn'] = allow_fn
        rest = list(self.lm.generate(call_head, n=min(CALL_TOKEN_LIMIT - 1, room),
                                     stop={sp['end'], sp['eot'], sp['user']},
                                     stop_state=call_state, cancel_event=cancel_event,
                                     **gen_kw))
        if call_state.get('token') != sp['end'] or 1 + len(rest) >= CALL_TOKEN_LIMIT:
            raise ToolProtocolError('도구 호출이 64토큰 안에 <|end|>로 끝나지 않았다')
        decoded = self.lm.decode(rest).strip()
        name, sep, arg = decoded.partition(' ')
        arg = arg.strip() if sep else ''
        if name not in TOOLS:
            raise ToolProtocolError('허용되지 않은 도구 호출: ' + (name or '(빈 이름)'))
        if (not execution['tools'].get(name)
                or (name == 'search' and self.search is None)
                or (name in ('memo', 'schedule') and self.organizer is None)):
            raise ToolProtocolError('비활성화된 도구 호출: ' + name)
        call = [sp['tool']] + rest + [sp['end']]
        if name == 'calc':
            if not arg:
                raise ToolProtocolError('calc 도구 인자가 비었다')
            self._check_cancel(cancel_event)
            try:
                result = calc(arg)
            except GenerationCancelled:
                raise
            except Exception as e:
                result = '오류: ' + str(e)
        elif name == 'clock':
            if arg:
                raise ToolProtocolError('clock 도구에는 인자가 없어야 한다')
            self._check_cancel(cancel_event)
            try:
                result = clock()
            except GenerationCancelled:
                raise
            except Exception as e:
                result = '오류: ' + str(e)
        elif name in ('memo', 'schedule'):
            if allow_schedule_guard and name == 'schedule' and not looks_like_schedule_request(msg):
                return '__blocked_schedule__', arg, None, call
            self._check_cancel(cancel_event)
            try:
                result = self.organizer(name, arg)
            except ValueError as e:
                raise ToolProtocolError(str(e)) from e
            except GenerationCancelled:
                raise
            except Exception as e:
                result = '오류: ' + str(e)
        else:
            if not arg:
                raise ToolProtocolError('search 도구 인자가 비었다')
            self._check_cancel(cancel_event)
            q_arg = resolve_followup_query(arg, records)
            try:
                raw_hits = self._run_search(q_arg, execution)
                result = self._compress_hits(q_arg, raw_hits, execution)
            except GenerationCancelled:
                raise
            except Exception as e:
                result = [('검색 오류', '오류: ' + str(e), 0.0)]
            if q_arg != arg:
                arg = q_arg
                call = self._encode_call('search', arg)
        return name, arg, result, call

    def _auto_turn(self, records, msg, execution, gen, cancel_event, system_text=''):
        records, base = self._fit_plain_protocol(records, msg, gen['n'], system_text)
        stop_state = {}
        first = list(self.lm.generate(base, n=1,
                                      stop={self.lm.special['end'], self.lm.special['eot'],
                                            self.lm.special['user']},
                                      stop_state=stop_state, cancel_event=cancel_event,
                                      **self._greedy_args()))
        if not first or first[0] != self.lm.special['tool']:
            assisted = self._assist_search(msg, execution, cancel_event, records=records)
            if assisted:
                q_arg, hits = assisted
                return self._answer_with_tool(records, msg, 'search', q_arg, hits, self._encode_call('search', q_arg), gen,
                                              {'backend': 'search-assist', 'label': 'search'}, system_text)
            remaining = (gen['n'] - len(first)) if (first and stop_state.get('exhausted') and gen['n'] > len(first)) else 0
            return records, base, None, None, None, None, first, remaining
        name, arg, result, call = self._execute_auto_call(
            base, records, msg, execution, gen, cancel_event, allow_schedule_guard=True)
        if name == '__blocked_schedule__':
            assisted = self._assist_search(msg, execution, cancel_event, records=records)
            if assisted:
                q_arg, hits = assisted
                return self._answer_with_tool(records, msg, 'search', q_arg, hits,
                                              self._encode_call('search', q_arg), gen,
                                              {'backend': 'search-assist', 'label': 'search', 'blocked_tool': 'schedule'},
                                              system_text)
            fb_state = {}
            fb_first = list(self.lm.generate(base, n=1,
                                             stop={self.lm.special['end'], self.lm.special['eot'],
                                                   self.lm.special['user'], self.lm.special['tool']},
                                             ban={self.lm.special['tool']},
                                             stop_state=fb_state, cancel_event=cancel_event,
                                             **self._greedy_args()))
            fb_rem = (gen['n'] - len(fb_first)) if (fb_first and fb_state.get('exhausted') and gen['n'] > len(fb_first)) else 0
            return records, base, None, None, None, {'label': 'none', 'backend': 'guard', 'blocked_tool': 'schedule'}, fb_first, fb_rem
        return self._answer_with_tool(records, msg, name, arg, result, call, gen, None, system_text)

    def _answer_with_tool(self, records, msg, name, arg, result, call, gen, decision, system_text=''):
        budget = self.lm.block - gen['n']
        while True:
            base = self._encode_protocol(records, msg, system_text)
            ids = base + call + [self.lm.special['result']] + self.lm.tok.encode(
                self._result_text(name, result)) + [self.lm.special['end']]
            if len(ids) <= budget:
                return records, ids, name, arg, result, decision, [], gen['n']
            records, pruned = self._prune_oldest_search(records)
            if pruned:
                continue
            if records:
                records = records[1:]
                continue
            if name == 'search':
                result, ids = self._fit_protocol_search(base, call, result, budget)
                if len(ids) <= budget:
                    return records, ids, name, arg, result, decision, [], gen['n']
            self._budget_error(len(ids), budget, gen['n'])

    def _fit_plain_protocol(self, records, msg, n, system_text=''):
        ids = self._encode_protocol(records, msg, system_text)
        budget = self.lm.block - n
        while len(ids) > budget and records:
            records, pruned = self._prune_oldest_search(records)
            if not pruned:
                records = records[1:]
            ids = self._encode_protocol(records, msg, system_text)
        if len(ids) > budget:
            self._budget_error(len(ids), budget, n)
        return records, ids

    def _encode_protocol(self, records, msg, system_text=''):
        sp, tok = self.lm.special, self.lm.tok
        ids = self._system_ids(system_text)
        for record in records:
            ids += [sp['user']] + tok.encode(record['user']) + [sp['assistant']]
            for tool in self._record_tools(record):
                ids += self._encode_call(tool['name'], tool.get('arg') or '')
                ids += [sp['result']] + tok.encode(self._result_text(tool['name'], tool.get('result'))) + [sp['end']]
            ids += tok.encode(record['assistant']) + [sp['eot']]
        return ids + [sp['user']] + tok.encode(msg) + [sp['assistant']]

    def _encode_call(self, name, arg):
        ids = [self.lm.special['tool']] + self.lm.tok.encode(name)
        if arg:
            ids += self.lm.tok.encode(' ' + arg)
        return ids + [self.lm.special['end']]

    def _protocol_display(self, records, msg, tool, arg, result, system_text='', current_tools=None):
        parts = []
        if system_text:
            parts.append('<|system|>' + system_text)
        for record in records:
            parts += ['<|user|>' + record['user'], '<|assistant|>']
            for old_tool in self._record_tools(record):
                call = old_tool['name'] + ((' ' + old_tool.get('arg', '')) if old_tool.get('arg') else '')
                parts += ['<|tool|>' + call + '<|end|>',
                          '<|result|>' + self._result_text(old_tool['name'], old_tool.get('result')) + '<|end|>']
            parts += [record['assistant'] + '<|endoftext|>']
        parts += ['<|user|>' + msg, '<|assistant|>']
        cur = list(current_tools) if current_tools is not None else ([(tool, arg, result)] if tool else [])
        for c_tool, c_arg, c_result in cur:
            call = c_tool + ((' ' + c_arg) if c_arg else '')
            parts += ['<|tool|>' + call + '<|end|>',
                      '<|result|>' + self._result_text(c_tool, c_result) + '<|end|>']
        return ''.join(parts)

    @staticmethod
    def _search_rows(result):
        rows = []
        for hit in result or []:
            if isinstance(hit, dict):
                rows.append((str(hit.get('title') or ''), str(hit.get('text') or ''), hit.get('score', 0)))
            else:
                title, text, score = hit
                rows.append((str(title), str(text), score))
        return rows

    def _result_text(self, tool, result):
        if tool != 'search':
            return str(result)
        rows = self._search_rows(result)
        return '\n'.join('《{}》 {}'.format(title, text) for title, text, _ in rows) \
            if rows else '(검색 결과 없음)'

    def _fit_protocol_search(self, base, call, result, budget):
        rows = self._search_rows(result)
        empty = [(title, '', score) for title, _, score in rows]

        def build(fitted):
            ids = base + call + [self.lm.special['result']] + self.lm.tok.encode(
                self._result_text('search', fitted)) + [self.lm.special['end']]
            return fitted, ids

        best = build(empty)
        tokenized = [self.lm.tok.encode(text) for _, text, _ in rows]
        lo, hi = 0, sum(map(len, tokenized))
        while lo <= hi:
            limit = (lo + hi) // 2
            q, rem = divmod(limit, max(1, len(rows)))
            fitted = []
            for i, ((title, _, score), toks) in enumerate(zip(rows, tokenized)):
                take = min(len(toks), q + (1 if i < rem else 0))
                text = self.lm.tok.decode(toks[:take])
                while take and text.endswith('\ufffd'):
                    take -= 1
                    text = self.lm.tok.decode(toks[:take])
                fitted.append((title, text, score))
            candidate = build(fitted)
            if len(candidate[1]) <= budget:
                best, lo = candidate, limit + 1
            else:
                hi = limit - 1
        return best

    # ── 라우팅
    @staticmethod
    def _decision_meta(decision):
        if decision is None:
            return None
        if hasattr(decision, 'to_dict'):
            value = decision.to_dict()
        else:
            keys = ('label', 'scores', 'abstained', 'backend', 'calibrated', 'reason', 'fallback')
            value = {key: getattr(decision, key) for key in keys if hasattr(decision, key)}
        try:
            return json.loads(json.dumps(value, ensure_ascii=False))
        except (TypeError, ValueError):
            return {'backend': 'router', 'reason': str(value)}

    def _default_choice(self, msg, execution):
        r = route(msg)
        if r:
            return r[0], r[1]
        if wants_search(msg):
            return 'search', msg
        return None, None

    def _select_tool(self, msg, execution, cancel_event=None, records=None):
        decision, name, arg, fallback = None, None, None, self.router is None
        meta, search_cache = None, {}

        def search_once(query, k):
            self._check_cancel(cancel_event)
            key = (str(query), int(k))
            if key not in search_cache:
                if getattr(self.search, 'has_web', False):
                    search_cache[key] = self.search(
                        query, k,
                        rag_min=execution['rag_min'],
                        web_enabled=execution.get('web_search', self.web_search),
                    )
                else:
                    search_cache[key] = self.search(query, k)
            return search_cache[key]

        if self.router is not None:
            try:
                self._check_cancel(cancel_event)
                decision = self.router(msg, search=search_once if self.search is not None else None,
                                       execution=execution)
                self._check_cancel(cancel_event)
                meta = self._decision_meta(decision)
                if hasattr(decision, 'label'):
                    if getattr(decision, 'abstained', False):
                        fallback = True
                    else:
                        name, fallback = getattr(decision, 'label'), False
                elif isinstance(decision, str):
                    name, fallback = decision, False
                elif isinstance(decision, (list, tuple)) and decision:
                    name = decision[0]
                    arg = decision[1] if len(decision) > 1 else None
                    fallback = False
                else:
                    fallback = True
            except GenerationCancelled:
                raise
            except Exception as error:
                meta = {'backend': 'router-error', 'abstained': True, 'reason': str(error)}
                fallback = True
        if fallback:
            name, arg = self._default_choice(msg, execution)
            if meta is None:
                meta = {'label': name or 'none', 'backend': 'rules', 'abstained': False,
                        'calibrated': False, 'reason': '기본 규칙'}
        elif name == 'none':
            name, arg = None, None
        elif name == 'calc' and not arg:
            routed = route(msg)
            arg = routed[1] if routed and routed[0] == 'calc' else None
        elif name == 'clock':
            arg = ''
        elif name == 'search':
            arg = msg
        if name not in TOOLS or not execution['tools'].get(name):
            return None, None, None, meta
        if name == 'search':
            if self.search is None:
                return None, None, None, meta
            q_arg = resolve_followup_query(arg or msg, records)
            hits = search_once(q_arg, execution['rag_k'])
            if not self._hits_relevant(hits, execution['rag_min']):
                return None, None, None, meta
            return name, q_arg, self._compress_hits(q_arg, hits, execution), meta
        if name == 'calc':
            self._check_cancel(cancel_event)
            return name, arg, calc(arg) if arg else None, meta
        if name == 'clock':
            self._check_cancel(cancel_event)
            return name, '', clock(), meta
        if name in ('memo', 'schedule'):
            if self.organizer is None:
                return None, None, None, meta
            self._check_cancel(cancel_event)
            if arg:
                try:
                    return name, arg, self.organizer(name, arg), meta
                except ValueError as e:
                    raise ToolProtocolError(str(e)) from e
            return name, None, None, meta
        return None, None, None, meta

    def _route(self, msg, execution=None):
        return self._select_tool(msg, execution or self.execution_settings())[:3]

    # ── legacy 검색 지문 맞춤
    def _fit_search(self, msg, arg, result, turns, budget, sys_ids=()):
        sys_ids = list(sys_ids or ())
        empty = [(t, '', s) for t, _, s in result]
        base_user = self._compose(msg, 'search', arg, empty)
        base_ids = sys_ids + self.lm.encode_chat(turns + [('user', base_user)])
        if len(base_ids) > budget:
            return empty, base_user, base_ids
        tokenized = [self.lm.tok.encode(x) for _, x, _ in result]

        def with_limit(limit):
            q, rem = divmod(max(0, limit), max(1, len(result)))
            fitted = []
            for i, ((title, _, score), toks) in enumerate(zip(result, tokenized)):
                take = min(len(toks), q + (1 if i < rem else 0))
                text = self.lm.tok.decode(toks[:take])
                while take and text.endswith('\ufffd'):
                    take -= 1
                    text = self.lm.tok.decode(toks[:take])
                fitted.append((title, text, score))
            user = self._compose(msg, 'search', arg, fitted)
            return fitted, user, sys_ids + self.lm.encode_chat(turns + [('user', user)])

        lo, hi, best = 0, sum(map(len, tokenized)), (empty, base_user, base_ids)
        while lo <= hi:
            mid = (lo + hi) // 2
            candidate = with_limit(mid)
            if len(candidate[2]) <= budget:
                best, lo = candidate, mid + 1
            else:
                hi = mid - 1
        return best

    @staticmethod
    def _compose(msg, tool, arg, result):
        if tool == 'search':
            return '{}\n\n질문: {}'.format('\n'.join(x for _, x, _ in result), msg)
        if tool == 'calc':
            return '계산: {} = {}\n\n질문: {}'.format(arg, result, msg)
        if tool == 'clock':
            return '지금: {}\n\n질문: {}'.format(result, msg)
        return msg

    def _budget_error(self, length, budget, n):
        raise ContextBudgetError(
            '질문이 너무 길다: 프롬프트 {}토큰, 허용 {}토큰 '
            '(문맥 {} - 생성 {})'.format(length, budget, self.lm.block, n))

    def clear(self, conversation_id=None):
        key = self._conversation_id(conversation_id)
        self._histories[key] = []
        self._records[key] = []
        self._last.pop(key, None)
