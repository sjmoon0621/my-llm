"""하네스 Phase 1 오프라인 단위 테스트 — 웹 검색 · FSM 디코딩 · 2-hop think-tool · Pruning · MLX UI."""
import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'harness' / 'src'))
sys.path.insert(0, str(ROOT / 'src'))

import commands
import retrieve
import server
import web_search
from gen import LM
from loop import Session, ToolProtocolError
from store import Store
from tools import wants_fresh_web, wants_search


class _FakeResponse:
    def __init__(self, body, content_type='text/html; charset=utf-8'):
        self._body = body.encode('utf-8') if isinstance(body, str) else body
        self.headers = {'Content-Type': content_type}

    def read(self, n=-1):
        return self._body if n is None or n < 0 else self._body[:n]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _CharTok:
    byte_fallback = False
    vocab = [chr(i) for i in range(128)]
    _byte_val = {}

    def encode(self, text):
        return [ord(c) for c in text]

    def decode(self, ids):
        return ''.join(chr(i) for i in ids)


class _ScriptedThinkToolLM:
    def __init__(self, outputs, block=512, supports_system=True):
        self.tool_mode = 'auto'
        self.think_mode = 'adaptive'
        self.supports_think = True
        self.outputs = list(outputs)
        self.calls = []
        self.block = block
        self.ckpt = 'mock.pt'
        self.dev = 'cpu'
        self.tok = _CharTok()
        self.special = {
            'user': 1001, 'assistant': 1002, 'eot': 1003,
            'tool': 1004, 'end': 1005, 'result': 1006, 'think': 1007,
        }
        if supports_system:
            self.special['system'] = 1008

    def info(self):
        return 'scripted-think-tool'

    def generate(self, ids, n, stop=None, stop_state=None, cancel_event=None, ban=None, allow_fn=None, **kwargs):
        output, terminal = self.outputs.pop(0)
        self.calls.append(dict(
            ids=list(ids), n=n, stop=set(stop or ()),
            ban=set(ban or ()), allow_fn=allow_fn, kwargs=dict(kwargs),
        ))
        if stop_state is not None:
            stop_state.clear()
            stop_state.update(token=None, exhausted=False)
        emitted = list(output[:n])
        yield from emitted
        if stop_state is not None:
            if len(output) < n and terminal in set(stop or ()):
                stop_state['token'] = terminal
            elif len(emitted) == n:
                stop_state['exhausted'] = True

    def decode(self, ids):
        return self.tok.decode(ids)


class WebSearchTests(unittest.TestCase):
    def test_web_fetch_cleans_html_and_blocks_unsafe_urls(self):
        called = []

        def opener(req, timeout=5.0):
            called.append(req.full_url)
            return _FakeResponse(
                '<html><head><style>.x{}</style><script>bad()</script></head>'
                '<body><nav>메뉴</nav><p>서울 <b>오늘</b> 맑음 &amp; 12도</p><footer>하단</footer></body></html>'
            )

        self.assertEqual(web_search.web_fetch('file:///etc/passwd', opener=opener), '')
        self.assertEqual(web_search.web_fetch('http://127.0.0.1:8000/x', opener=opener), '')
        self.assertEqual(web_search.web_fetch('http://localhost/x', opener=opener), '')
        self.assertEqual(called, [])
        text = web_search.web_fetch('https://example.com/news', max_chars=40, opener=opener)
        self.assertEqual(text, '서울 오늘 맑음 & 12도')

    def test_priority_keys_429_cooldown_and_zero_config_fallback(self):
        now = [100.0]
        seen = []

        def opener(req, timeout=5.0):
            url = req.full_url
            seen.append(url)
            if 'openapi.naver.com' in url:
                raise urllib.error.HTTPError(url, 429, 'Too Many Requests', {}, None)
            if 'news.google.com/rss' in url:
                rss = (
                    '<rss><channel><item>'
                    '<title>테스트 <b>속보</b></title>'
                    '<description>한국어 RSS 본문 요약</description>'
                    '<link>https://example.com/rss1</link>'
                    '<pubDate>Sat, 02 Jan 2027 00:00:00 GMT</pubDate>'
                    '</item></channel></rss>'
                )
                return _FakeResponse(rss, 'application/xml; charset=utf-8')
            if 'html.duckduckgo.com' in url:
                ddg = (
                    '<div class="result"><a class="result__a" '
                    'href="https://duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fddg1">'
                    '덕덕고 제목</a><a class="result__snippet">덕덕고 스니펫 설명</a></div>'
                )
                return _FakeResponse(ddg)
            if 'ko.wikipedia.org/w/api.php' in url:
                wiki = json.dumps({
                    'query': {'search': [{'title': '인공지능', 'snippet': '<b>기계</b> 지능',
                                          'timestamp': '2027-01-01T12:00:00Z'}]}
                })
                return _FakeResponse(wiki, 'application/json')
            raise AssertionError('unexpected url: ' + url)

        ws = web_search.WebSearch(
            env={'NAVER_CLIENT_ID': 'id', 'NAVER_CLIENT_SECRET': 'sec'},
            opener=opener,
            clock_fn=lambda: now[0],
        )
        hits = ws('최신 인공지능 뉴스', k=3)
        self.assertEqual(len(hits), 3)
        self.assertTrue(any('openapi.naver.com' in u for u in seen))
        self.assertEqual(hits[0][0], '[2027-01-02] 테스트 속보')
        self.assertTrue(any('덕덕고 제목' in t for t, _, _ in hits))
        self.assertTrue(any('인공지능' in t for t, _, _ in hits))

        # 쿨다운 중에는 Naver를 재호출하지 않고 즉시 무키 폴백으로 간다.
        seen.clear()
        now[0] = 110.0
        hits2 = ws('최신 뉴스', k=2)
        self.assertEqual(len(hits2), 2)
        self.assertFalse(any('openapi.naver.com' in u for u in seen))

    def test_priority1_brave_tavily_searxng_parsers(self):
        def opener(req, timeout=5.0):
            url = req.full_url
            if 'api.search.brave.com' in url:
                return _FakeResponse(json.dumps({
                    'web': {'results': [{'title': 'Brave', 'description': 'B desc',
                                         'url': 'https://b.example', 'page_age': '2027-01-01T00:00:00Z'}]}
                }), 'application/json')
            if 'api.tavily.com' in url:
                return _FakeResponse(json.dumps({
                    'results': [{'title': 'Tavily', 'content': 'T desc',
                                 'url': 'https://t.example', 'published_date': '2027-01-02', 'score': 0.9}]
                }), 'application/json')
            if 'searx.local' in url:
                return _FakeResponse(json.dumps({
                    'results': [{'title': 'SearX', 'content': 'S desc',
                                 'url': 'https://s.example', 'publishedDate': '2026-12-30'}]
                }), 'application/json')
            raise AssertionError('unexpected url: ' + url)

        ws = web_search.WebSearch(
            env={'BRAVE_API_KEY': 'bk', 'TAVILY_API_KEY': 'tk', 'SEARXNG_URL': 'https://searx.local'},
            opener=opener,
        )
        raw = ws.search_raw('테스트', limit=5)
        self.assertEqual({r['source'] for r in raw}, {'brave', 'tavily', 'searxng'})


class FreshAndHybridWebTests(unittest.TestCase):
    def test_wants_fresh_web_and_wants_search_guards(self):
        self.assertTrue(wants_fresh_web('오늘 서울 날씨 어때?'))
        self.assertTrue(wants_fresh_web('최근 AI 뉴스 알려줘'))
        self.assertTrue(wants_fresh_web('2027년 노벨상 일정'))
        self.assertFalse(wants_fresh_web('지금 몇 시야?'))
        self.assertFalse(wants_fresh_web('오늘 점심 메뉴 추천해줘'))
        self.assertFalse(wants_fresh_web('오늘 저녁 뉴스 9시 톱기사 제목을 방송 전에 미리 정확히 적어 줘.'))
        self.assertFalse(wants_fresh_web('한글은 누가 만들었어?'))
        self.assertFalse(wants_search('로또 1등 번호 찍어줘'))
        self.assertTrue(wants_search('최신 AI 뉴스'))

    def test_hybrid_web_routing_rerank_cap_and_disable(self):
        class Local:
            def __init__(self, rel):
                self.rel = rel
                self.calls = 0

            def __call__(self, q, k):
                self.calls += 1
                return [('로컬 문서', '로컬 본문', 30.0 if self.rel else 5.0)]

            def is_relevant(self, hits, rag_min):
                return self.rel

            def _score(self, q, pairs):
                return [10.0 if '정답' in x else 1.0 for _, x in pairs]

        class Web:
            has_web = True

            def __init__(self):
                self.calls = 0

            def __call__(self, q, k):
                self.calls += 1
                return [
                    ('[2027-01-01] 오답', '관련 없는 긴 설명. ' * 40, 2.0),
                    ('[2027-01-02] 정답 기사', '정답 핵심 문장입니다. ' * 40, 1.0),
                ]

            def is_relevant(self, hits, rag_min):
                return bool(hits)

        local_ok, web = Local(True), Web()
        hw, label = retrieve.build_retriever(None, web_search=web, enable_web=True)
        self.assertEqual(label, 'web')
        self.assertTrue(hw.has_web)

        hw = retrieve.HybridWebSearch(local_ok, web=web, web_enabled=True, max_total_chars=200)
        # 일반 질문 + 로컬 관련성 충분 → 웹 미호출
        hits = hw('한글은 누가 만들었어?', k=2)
        self.assertEqual((hits[0][0], local_ok.calls, web.calls), ('로컬 문서', 1, 0))
        # 최신성 질문 → 웹 직행 + CrossRerank._score 재정렬 + 총 글자수 상한
        hits = hw('오늘 최신 뉴스', k=2)
        self.assertEqual((local_ok.calls, web.calls), (1, 1))
        self.assertEqual(hits[0][0], '[2027-01-02] 정답 기사')
        self.assertLessEqual(sum(len(t) + len(x) for t, x, _ in hits), 200)
        # web_enabled=False → 최신성 질문도 로컬만
        hits = hw('오늘 최신 뉴스', k=2, web_enabled=False)
        self.assertEqual((hits[0][0], local_ok.calls, web.calls), ('로컬 문서', 2, 1))
        # 로컬 관련성 미달 + web_enabled=True → 웹 폴백
        local_low, web2 = Local(False), Web()
        hw_fb = retrieve.HybridWebSearch(local_low, web=web2, web_enabled=True)
        hits = hw_fb('희귀 주제 설명해줘', k=2)
        self.assertEqual((local_low.calls, web2.calls), (1, 1))
        self.assertEqual(hits[0][0], '[2027-01-02] 정답 기사')


class FSMDecodingTests(unittest.TestCase):
    def test_pytorch_lm_allow_fn_masks_stepwise(self):
        vocab = ['a', 'b', 'c', 'd', 'e']
        lm = object.__new__(LM)
        lm.cfg = {'vocab_size': len(vocab)}
        lm.block = 16
        lm.tdev = 'cpu'
        lm.dev = 'cpu'
        lm.special = {'eot': 4, 'user': 3}
        lm.ban = []
        lm._start = lambda: {}
        # 매 스텝 logit이 토큰 0('a')를 선호하지만 allow_fn이 [1, 2]만 순서대로 허용한다.
        logits = torch.tensor([10.0, 1.0, 2.0, -1.0, 0.5])
        lm._step = lambda st, cur: logits.clone()

        def allow_fn(step_gen):
            if step_gen == []:
                return {1}
            if step_gen == [1]:
                return {2}
            return {4}

        stop_state = {}
        out = list(lm.generate([0], n=5, temp=1e-4, top_k=1, rep=1.0,
                               stop={4}, stop_state=stop_state, allow_fn=allow_fn))
        self.assertEqual(out, [1, 2])
        self.assertEqual(stop_state['token'], 4)

    def test_mlx_lm_allow_fn_masks_stepwise(self):
        try:
            import mlx.core as mx
            import gen_mlx
        except Exception as e:
            self.skipTest('MLX unavailable: ' + str(e))

        class _FakeMLXModel:
            def __init__(self, vs):
                self.vs = vs

            def new_caches(self):
                return []

            def forward(self, x, caches=None, pos=0):
                return mx.array([[[10.0, 1.0, 2.0, -1.0, 0.5]]], dtype=mx.float32), caches

        lm = object.__new__(gen_mlx.MLXLM)
        lm.cfg = {'vocab_size': 5}
        lm.block = 16
        lm.special = {'eot': 4, 'user': 3}
        lm.ban = []
        lm.use_mtp = False
        lm._kv_ids = []
        lm._kv_caches = None
        lm.model = _FakeMLXModel(5)

        def allow_fn(step_gen):
            if step_gen == []:
                return {1}
            if step_gen == [1]:
                return {2}
            return {4}

        stop_state = {}
        out = list(lm.generate([0], n=5, temp=1e-4, top_k=1, rep=1.0,
                               stop={4}, stop_state=stop_state, allow_fn=allow_fn))
        self.assertEqual(out, [1, 2])
        self.assertEqual(stop_state['token'], 4)


class LoopPhase1Tests(unittest.TestCase):
    def test_think_before_tool_and_two_hop_preserves_intraturn_think_and_caps_at_2(self):
        sp = {'eot': 1003, 'tool': 1004, 'end': 1005, 'result': 1006, 'think': 1007}
        lm = _ScriptedThinkToolLM([
            ([sp['think']], None),                       # hop0 probe -> <|think|>
            ([ord('1')], None),                          # inner peek -> think token '1'
            ([ord('차')], sp['end']),                    # think ends with <|end|>
            ([ord('\n')], sp['tool']),                   # '\n' then <|tool|> (hop 1)
            (list(map(ord, 'search 인구')), sp['end']),  # tool call 1
            ([sp['think']], None),                       # hop1 peek -> <|think|>
            ([ord('계')], None),                         # inner peek
            ([ord('산')], sp['end']),                    # think ends
            ([], sp['tool']),                            # immediate <|tool|> (hop 2)
            (list(map(ord, 'calc 2+3')), sp['end']),     # tool call 2
            ([], sp['tool']),                            # 3rd tool attempt -> blocked by max_tool_hops=2
        ], block=512)
        search = mock.Mock(return_value=[('인구 문서', '서울 인구', 40.0)])
        search.has_web = True
        search.is_relevant = lambda hits, rag_min: True
        sess = Session(lm, search=search)
        sess.gen['n'] = 32
        events = list(sess.step('인구 계산해줘', 'c'))

        tool_evs = [e for e in events if e[0] == 'tool']
        self.assertEqual([t[1] for t in tool_evs], ['search', 'calc'])
        self.assertEqual(tool_evs[1][3], '5')
        # 1st hop tool call은 턴 내부 <|think|>1차<|end|>를 포함한 prompt 위에서 생성된다.
        hop1_ids = lm.calls[4]['ids']
        self.assertIn(sp['think'], hop1_ids)
        self.assertIn(ord('1'), hop1_ids)
        self.assertIn(ord('차'), hop1_ids)
        self.assertIsNotNone(lm.calls[4]['allow_fn'])
        # allow_fn FSM은 잘못된 도구명 토큰을 차단한다.
        self.assertIsNone(lm.calls[4]['allow_fn'](list(map(ord, 'search '))))
        self.assertNotIn(ord('z'), lm.calls[4]['allow_fn']([]))
        # 2nd hop tool call은 1차 검색 결과와 2차 <|think|>계산<|end|>를 모두 보존한다.
        hop2_ids = lm.calls[9]['ids']
        self.assertIn(sp['result'], hop2_ids)
        self.assertIn(ord('계'), hop2_ids)
        self.assertIn(ord('산'), hop2_ids)
        # 이력에는 <|think|> 없이 최종 답변과 두 도구가 모두 커밋된다.
        rec = sess._records_for('c')[0]
        self.assertEqual([t['name'] for t in rec['tools']], ['search', 'calc'])
        self.assertEqual(rec['tool']['name'], 'search')
        self.assertNotIn('1차', sess.history_for('c')[1][1])

    def test_runtime_search_error_recovers_while_protocol_errors_still_raise(self):
        sp = {'eot': 1003, 'tool': 1004, 'end': 1005}
        lm = _ScriptedThinkToolLM([
            ([sp['tool']], None),
            (list(map(ord, 'search 테스트')), sp['end']),
            ([ord('실'), ord('패')], sp['eot']),
        ], block=256)
        lm.think_mode = 'off'
        lm.supports_think = False
        broken = mock.Mock(side_effect=RuntimeError('timeout'))
        broken.has_web = True
        sess = Session(lm, search=broken)
        sess.gen['n'] = 24
        events = list(sess.step('테스트 검색', 'err'))
        tool_ev = next(e for e in events if e[0] == 'tool')
        self.assertEqual(tool_ev[1], 'search')
        self.assertIn('오류: timeout', tool_ev[3][0][1])
        self.assertEqual(next(e for e in events if e[0] == 'done')[1], '실패')

        # 사전 프로토콜 위반(비활성 도구)은 기존처럼 ToolProtocolError
        lm_bad = _ScriptedThinkToolLM([
            ([sp['tool']], None),
            (list(map(ord, 'calc 1+1')), sp['end']),
        ], block=256)
        lm_bad.think_mode = 'off'
        lm_bad.supports_think = False
        sess_bad = Session(lm_bad)
        sess_bad.gen['n'] = 24
        sess_bad.tools['calc'] = False
        with self.assertRaisesRegex(ToolProtocolError, '비활성화'):
            list(sess_bad.step('계산', 'bad'))

    def test_tool_output_pruning_compacts_oldest_search_before_dropping_turns(self):
        lm = _ScriptedThinkToolLM([([ord('답')], 1003)], block=180)
        lm.think_mode = 'off'
        lm.supports_think = False
        sess = Session(lm)
        sess.keep_turns = 2
        sess.gen['n'] = 20
        long_text = '가나다라마바사아자차카타파하' * 8  # > 80 chars
        sess.set_history('p', [
            {'user': '질문1', 'assistant': '답1',
             'tool': {'name': 'search', 'arg': '가', 'result': [('옛문서제목', long_text, 40.0)]}},
        ])
        records, ids = sess._fit_plain_protocol(list(sess._records_for('p')), '새 질문', 20)
        self.assertEqual(len(records), 1, '턴을 통째로 버리기 전에 오래된 검색 본문을 축약한다')
        self.assertIn('옛문서제목', sess._result_text('search', records[0]['tools'][0]['result']))
        self.assertLess(len(ids), 160)
        # 원본 self._records는 변경되지 않는다.
        self.assertEqual(sess._records_for('p')[0]['tool']['result'][0][1], long_text)

    def test_today_date_injected_only_when_web_enabled_and_system_supported(self):
        lm = _ScriptedThinkToolLM([([ord('응')], None), ([], 1003)], block=256, supports_system=True)
        lm.think_mode = 'off'
        lm.supports_think = False
        ws = mock.Mock(return_value=[])
        ws.has_web = True
        sess = Session(lm, search=ws)
        sess.gen['n'] = 10
        sess.search_assist = False
        list(sess.step('안녕', 'd1'))
        self.assertIn('<|system|>오늘 날짜:', sess.last_for('d1')['prompt_display'])

        lm2 = _ScriptedThinkToolLM([([ord('응')], None), ([], 1003)], block=256, supports_system=True)
        lm2.think_mode = 'off'
        lm2.supports_think = False
        sess2 = Session(lm2, search=ws)
        sess2.web_search = False
        sess2.search_assist = False
        sess2.gen['n'] = 10
        list(sess2.step('안녕', 'd2'))
        self.assertNotIn('오늘 날짜:', sess2.last_for('d2')['prompt_display'])


class StoreCommandsServerTests(unittest.TestCase):
    def test_store_context_records_preserves_multihop_tools(self):
        with tempfile.TemporaryDirectory() as tmp:
            st = Store(os.path.join(tmp, 's.sqlite3'), dict(server.DEFAULTS))
            try:
                st.start_request('c', 'r1', '인구 계산')
                st.add_tool('r1', 'search', '서울 인구', [{'title': '서울', 'text': '940만', 'score': 30}])
                st.add_tool('r1', 'calc', '940*2', '1880')
                st.finish_request('r1', 'completed', '1880만')
                recs = st.context_records('c')
                self.assertEqual(len(recs), 1)
                self.assertEqual([t['name'] for t in recs[0]['tools']], ['search', 'calc'])
                self.assertEqual(recs[0]['tool']['name'], 'search')
            finally:
                st.close()

    def test_mlx_bundle_discovery_and_web_command_and_server_default_on(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / '20_270102_sft_2B' / 'model_q6.mlx'
            bundle.mkdir(parents=True)
            (bundle / 'meta.json').write_text('{}', encoding='utf-8')
            (bundle / 'weights.safetensors').write_bytes(b'stub')
            found = commands.models(tmp)
            self.assertIn(str(bundle), found)
            self.assertEqual(commands.resolve_model('model_q6.mlx', tmp), str(bundle))
            self.assertTrue(commands.is_model_path(str(bundle)))

            ws = retrieve.HybridWebSearch(None, web=mock.Mock(has_web=True), web_enabled=True)
            lm = _ScriptedThinkToolLM([], block=256)
            sess = Session(lm, search=ws)
            self.assertTrue(sess.web_search)
            _, msg = commands.apply('/web off', sess, lm)
            self.assertEqual(msg, '웹 검색 off')
            self.assertFalse(sess.web_search)
            self.assertFalse(ws.web_enabled)
            _, msg = commands.apply('/web on', sess, lm)
            self.assertEqual(msg, '웹 검색 on')
            self.assertTrue(ws.web_enabled)

            # server.py 기본값 on + /api/settings 토글
            st = Store(os.path.join(tmp, 'srv.sqlite3'), dict(server.DEFAULTS, models_dir=tmp, index_dir=tmp))
            old = dict(server.S)
            server.S.update(store=st, cfg={'models_dir': tmp, 'index_dir': tmp, 'db_path': st.path},
                            lm=None, sess=None, tasks={}, stopping=False,
                            status='준비 필요', loading=False, load_error=None)
            try:
                self.assertTrue(server.state()['web_search'])
                raw = json.dumps({'settings': {'web_search': False}}).encode()
                resp = {}
                h = object.__new__(server.H)
                h.path, h.headers, h.rfile = '/api/settings', {'Content-Length': str(len(raw))}, io.BytesIO(raw)
                h._json = lambda obj, code=200: resp.update(obj=obj, code=code)
                h.do_POST()
                self.assertEqual(resp['code'], 200)
                self.assertFalse(resp['obj']['state']['web_search'])
                self.assertFalse(st.setting('web_search'))
            finally:
                st.close()
                server.S.clear()
                server.S.update(old)


if __name__ == '__main__':
    unittest.main()
