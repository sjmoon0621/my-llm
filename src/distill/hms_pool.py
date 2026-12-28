"""100milionseek (deepseek-v4.1-flash-free) 공용 9칸 HTTP 워커 + 가상 omo 세션 로거 (notes/49).

    .venv/bin/python -u src/distill/hms_pool.py --smoke          # 9칸(k1=4, k2=5) 라이브 스모크 테스트

설계 원칙:
  1. 동시 칸 상한 엄수: 키1(hms) 전용 스레드 최대 4개 + 키2(hms2) 전용 스레드 최대 5개 = 총 9칸.
     (다른 세션이 키1 1칸을 점유하므로 k1은 절대 4칸을 넘지 않는다.)
  2. 경량 순수 HTTP: omo -p 서브프로세스 대신 stdlib urllib.request 직접 호출 → M1 RAM ~30MB.
  3. 가상 omo 세션 로거: 응답 JSON의 usage를
       ~/.omo/agent/sessions/--my-llm-hms-batch--/<YYYY-MM-DD>_virtual-hms-<tag>.jsonl
     에 OmO v3 포맷(1행 cwd=/Users/munseongjin/Desktop/Claude/my-llm)으로 줄 단위 append.
     → TokenTracker(parseOmoIncremental)가 source=omo, 프로젝트 sjmoon0621/my-llm으로 증분 집계.
  4. 평가 누수 차단기(load_eval_exclusions): wiki_gold_eval_v2 · Set B · rag_eval · KoSimpleQA의
     정답 제목·질문을 한곳에서 불러와 모든 Phase 1~3 데이터 생성기가 공유한다.
"""
import argparse
import collections
import datetime
import json
import os
import queue
import random
import ssl
import threading
import time
import urllib.error
import urllib.request
import uuid

import certifi

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HMS_URL = 'https://100milionseek.top/v1/chat/completions'
MODEL_ID = 'deepseek-v4.1-flash-free'
OPENGATEWAY_URL = 'https://apis.opengateway.ai/v1/chat/completions'
OPENGATEWAY_MODEL = 'deepseek/deepseek-v4.1-flash-eco'
KEY_PATHS = {
    'hms': os.path.expanduser('~/.config/my-llm/hms_key'),
    'hms2': os.path.expanduser('~/.config/my-llm/hms_key2'),
    'opengateway': os.path.expanduser('~/.config/my-llm/opengateway_key'),
}
PROVIDER_PRICING = {
    'hms': {'input': 0.0, 'cacheRead': 0.0, 'cacheWrite': 0.0, 'output': 0.0},
    'hms2': {'input': 0.0, 'cacheRead': 0.0, 'cacheWrite': 0.0, 'output': 0.0},
    # OpenGateway DeepSeek V4.1 Flash Eco 90% 프로모션 단가 ($ / 1M tok)
    'opengateway': {'input': 0.03, 'cacheRead': 0.006, 'cacheWrite': 0.0, 'output': 0.12},
}
MODEL_PRICING = {
    'deepseek/deepseek-v4.1-flash-santa': {'input': 0.003, 'cacheRead': 0.00006, 'cacheWrite': 0.0, 'output': 0.012},
    'deepseek/deepseek-v4.1-flash-eco': {'input': 0.03, 'cacheRead': 0.0006, 'cacheWrite': 0.0, 'output': 0.12},
    # Amazon Ergo 1.0 UltraFast 99% 프로모션 단가 (~2026-12-11T00:00Z, 이후 98% $0.02/$0.06)
    'amazon/ergo-1.0-ultrafast': {'input': 0.01, 'cacheRead': 0.0003, 'cacheWrite': 0.0, 'output': 0.03},
}
DEFAULT_SLOTS = {'hms': 5, 'hms2': 0}   # 단일 계정 정책: 키1 최대 5칸, 키2 미사용(0)
DEFAULT_OMO_SESS_DIR = os.path.expanduser('~/.omo/agent/sessions/--my-llm-hms-batch--')
SSL_CTX = ssl.create_default_context(cafile=certifi.where())


def load_api_key(provider):
    env_map = {
        'hms': 'HMS_API_KEY',
        'hms2': 'HMS_API_KEY2',
        'opengateway': 'OPENGATEWAY_API_KEY',
    }
    env_name = env_map.get(provider, '')
    val = os.environ.get(env_name, '').strip() if env_name else ''
    if val:
        return val
    p = KEY_PATHS[provider]
    if os.path.isfile(p):
        return open(p, encoding='utf-8').read().strip()
    return ''


def calc_cost(provider, inp_tok, out_tok, cached_tok=0, cache_write_tok=0, model=None):
    rates = MODEL_PRICING.get(model) if model else None
    if rates is None:
        rates = PROVIDER_PRICING.get(provider, PROVIDER_PRICING['hms'])
    c_in = inp_tok * rates['input'] / 1e6
    c_out = out_tok * rates['output'] / 1e6
    c_cr = cached_tok * rates['cacheRead'] / 1e6
    c_cw = cache_write_tok * rates['cacheWrite'] / 1e6
    return {
        'input': c_in,
        'output': c_out,
        'cacheRead': c_cr,
        'cacheWrite': c_cw,
        'total': c_in + c_out + c_cr + c_cw,
    }


def load_eval_exclusions():
    """평가셋(wiki_gold_eval_v2 · Set B · rag_eval · KoSimpleQA)의 모든 정답 제목과 질문을 반환."""
    titles, qs = set(), set()
    v2 = os.path.join(ROOT, 'data/sft/wiki_gold_eval_v2.jsonl')
    if os.path.isfile(v2):
        for line in open(v2, encoding='utf-8'):
            r = json.loads(line)
            titles.update(r.get('gold') or [])
            if r.get('q'):
                qs.add(r['q'].strip())
    for fn in ('v2_setB_S.jsonl', 'v2_setB_L.jsonl', 'v2_candidates.jsonl'):
        p = os.path.join(ROOT, 'data/bench', fn)
        if not os.path.isfile(p):
            continue
        for line in open(p, encoding='utf-8'):
            r = json.loads(line)
            if r.get('title'):
                titles.add(r['title'])
            titles.update(r.get('gold') or [])
            if r.get('q'):
                qs.add(r['q'].strip())
    reval = os.path.join(ROOT, 'data/sft/rag_eval.jsonl')
    if os.path.isfile(reval):
        for line in open(reval, encoding='utf-8'):
            r = json.loads(line)
            if r.get('title'):
                titles.add(r['title'])
            if r.get('q'):
                qs.add(r['q'].strip())
    ksqa = os.path.join(ROOT, 'data/bench_pub/kosimpleqa.jsonl')
    if os.path.isfile(ksqa):
        for line in open(ksqa, encoding='utf-8'):
            r = json.loads(line)
            q = (r.get('question') or r.get('q') or '').strip()
            if q:
                qs.add(q)
    return titles, qs


class VirtualOmoLogger:
    """OmO v3 세션 포맷 가상 로거 — 하루 1파일(태그별)에 줄 단위로 append."""

    def __init__(self, tag='batch', sess_dir=DEFAULT_OMO_SESS_DIR, cwd=ROOT, enabled=True,
                 default_provider='hms', default_model=MODEL_ID):
        self.tag = tag
        self.sess_dir = sess_dir
        self.cwd = cwd
        self.enabled = enabled
        self.default_provider = default_provider
        self.default_model = default_model
        self._lock = threading.Lock()
        self._cur_date = None
        self._path = None
        self._last_id = None

    def _ensure_file(self, now_dt):
        day = now_dt.strftime('%Y-%m-%d')
        if self._path and self._cur_date == day and os.path.isfile(self._path):
            return self._path
        os.makedirs(self.sess_dir, exist_ok=True)
        pfx = 'og' if self.default_provider == 'opengateway' else 'hms'
        sess_id = f'virtual-{pfx}-{self.tag}-{day}'
        path = os.path.join(self.sess_dir, f'{day}T00-00-00-000Z_{sess_id}.jsonl')
        if not os.path.isfile(path) or os.path.getsize(path) == 0:
            iso = now_dt.strftime('%Y-%m-%dT%H:%M:%S.%f')[:-3] + 'Z'
            hdr = {
                'type': 'session',
                'version': 3,
                'id': sess_id,
                'timestamp': iso,
                'cwd': self.cwd,
            }
            mc_id = uuid.uuid4().hex[:8]
            mc = {
                'type': 'model_change',
                'id': mc_id,
                'parentId': None,
                'timestamp': iso,
                'provider': self.default_provider,
                'modelId': self.default_model,
            }
            with open(path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(hdr, ensure_ascii=False) + '\n')
                f.write(json.dumps(mc, ensure_ascii=False) + '\n')
            self._last_id = mc_id
        self._cur_date = day
        self._path = path
        return path

    def log_call(self, provider, model, usage, content_preview='', response_id='', elapsed_ms=0):
        if not self.enabled or not usage:
            return
        raw_in = int(usage.get('prompt_tokens') or 0)
        out_tok = int(usage.get('completion_tokens') or 0)
        cached = int((usage.get('prompt_tokens_details') or {}).get('cached_tokens') or 0)
        reasoning = int((usage.get('completion_tokens_details') or {}).get('reasoning_tokens')
                        or usage.get('reasoning_tokens') or 0)
        # OmO 규약: input + output + cacheRead + cacheWrite === totalTokens (reasoning은 output 하위 집합)
        inp_tok = max(0, raw_in - cached)
        tot_tok = int(usage.get('total_tokens') or (inp_tok + out_tok + cached))
        if inp_tok == 0 and out_tok == 0 and cached == 0 and tot_tok == 0:
            return
        cost = calc_cost(provider, inp_tok, out_tok, cached, 0, model=model or self.default_model)

        now_dt = datetime.datetime.now(datetime.timezone.utc)
        ts_ms = int(now_dt.timestamp() * 1000)
        iso = now_dt.strftime('%Y-%m-%dT%H:%M:%S.%f')[:-3] + 'Z'
        entry_id = uuid.uuid4().hex[:16]
        with self._lock:
            path = self._ensure_file(now_dt)
            rec = {
                'type': 'message',
                'id': entry_id,
                'parentId': self._last_id,
                'timestamp': iso,
                'message': {
                    'role': 'assistant',
                    'content': [{'type': 'text', 'text': (content_preview or '')[:160]}],
                    'api': 'openai-completions',
                    'provider': provider,
                    'model': model or self.default_model,
                    'usage': {
                        'input': inp_tok,
                        'output': out_tok,
                        'cacheRead': cached,
                        'cacheWrite': 0,
                        'reasoning': reasoning,
                        'totalTokens': tot_tok,
                        'cost': cost,
                    },
                    'stopReason': 'stop',
                    'timestamp': ts_ms,
                    'responseId': response_id or '',
                    'timing': {'generationMs': int(elapsed_ms)},
                },
            }
            with open(path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
                f.flush()
            self._last_id = entry_id


def call_hms_http(prompt, key, system=None, model=MODEL_ID, temperature=0.3, max_tokens=None,
                  timeout=180, url=HMS_URL, extra_body=None):
    """단일 OpenAI-호환 HTTP 호출(100milionseek · OpenGateway 공용). (content, usage, meta, err) 반환."""
    msgs = []
    if system:
        msgs.append({'role': 'system', 'content': system})
    msgs.append({'role': 'user', 'content': prompt})
    payload = {'model': model, 'messages': msgs}
    if temperature is not None:
        payload['temperature'] = temperature
    if max_tokens is not None:
        payload['max_tokens'] = max_tokens
    if extra_body:
        payload.update(extra_body)
    body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(
        url,
        body,
        {
            'Authorization': 'Bearer ' + key,
            'Content-Type': 'application/json',
            'User-Agent': 'my-llm-sft/1.0',
        },
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=SSL_CTX) as r:
            raw = json.loads(r.read().decode('utf-8'))
        dt_ms = (time.time() - t0) * 1000
        choice = (raw.get('choices') or [{}])[0]
        msg = choice.get('message') or {}
        content = msg.get('content') or ''
        usage = raw.get('usage') or {}
        meta = {
            'id': raw.get('id', ''),
            'model': raw.get('model', model),
            'elapsed_ms': dt_ms,
            'reasoning_chars': len(msg.get('reasoning_content') or ''),
            'reasoning_content': msg.get('reasoning_content') or '',
        }
        return content, usage, meta, None
    except urllib.error.HTTPError as e:
        dt_ms = (time.time() - t0) * 1000
        err_body = ''
        try:
            err_body = e.read().decode('utf-8', 'replace')[:200]
        except Exception:
            pass
        if e.code == 429:
            return '', {}, {'elapsed_ms': dt_ms, 'err_body': err_body}, 'rate'
        return '', {}, {'elapsed_ms': dt_ms, 'err_body': err_body}, f'http{e.code}'
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError) as e:
        dt_ms = (time.time() - t0) * 1000
        return '', {}, {'elapsed_ms': dt_ms}, f'net:{type(e).__name__}'


def is_transient_err(err):
    """서버 일시 장애(5xx·408)나 네트워크 끊김·타임아웃인지 판별한다."""
    if not err:
        return False
    return err.startswith(('http5', 'http408', 'net:'))


class HMSPool:
    """OpenAI-호환 배치 워커 풀(100milionseek · OpenGateway 공용) + 가상 omo 세션·비용 로거."""

    def __init__(self, k1_slots=5, k2_slots=0, tag='batch', log_omo=True,
                 omo_dir=DEFAULT_OMO_SESS_DIR, timeout=180, max_retries=3,
                 max_transient_retries=40, rpm=None, provider='hms',
                 workers=None, extra_body=None, max_budget_usd=None, model=None):
        self.provider = provider
        self.extra_body = dict(extra_body) if extra_body else None
        self.max_budget_usd = float(max_budget_usd) if max_budget_usd is not None else None
        if provider == 'opengateway':
            w = max(1, min(32, int(workers if workers is not None else max(1, k1_slots))))
            self.url = OPENGATEWAY_URL
            self.model = model or OPENGATEWAY_MODEL
            self.slots = {'opengateway': w}
            self.keys = {'opengateway': load_api_key('opengateway')}
            if not self.keys['opengateway']:
                self.slots['opengateway'] = 0
            assert self.slots['opengateway'] > 0, 'OpenGateway API 키(~/.config/my-llm/opengateway_key)가 없습니다'
            self.rpm = max(0, int(rpm)) if rpm is not None else 0
        else:
            # 안전 상한: 단일 계정 키1 최대 5칸 (키2 기본 0)
            self.url = HMS_URL
            self.model = model or MODEL_ID
            self.slots = {
                'hms': max(0, min(5, int(k1_slots))),
                'hms2': max(0, min(5, int(k2_slots))),
            }
            self.keys = {p: load_api_key(p) for p in ('hms', 'hms2')}
            for p in ('hms', 'hms2'):
                if self.slots[p] > 0 and not self.keys[p]:
                    print(f'[warn] {p} 키 없음 → 슬롯 0으로 비활성화', flush=True)
                    self.slots[p] = 0
            assert sum(self.slots.values()) > 0, '사용 가능한 HMS API 키가 없습니다'
            self.rpm = max(0, int(rpm)) if rpm is not None else 5
        self.timeout = timeout
        self.max_retries = max_retries
        self.max_transient_retries = max_transient_retries
        self._min_gap = (60.0 / self.rpm + 0.5) if self.rpm > 0 else 0.0
        self._pacer_lock = threading.Lock()
        self._req_times = collections.deque()
        self.logger = VirtualOmoLogger(
            tag=tag, sess_dir=omo_dir, enabled=log_omo,
            default_provider=self.provider, default_model=self.model,
        )
        self.stats_lock = threading.Lock()
        self.stats = {
            'ok': 0, 'err': 0, 'rate_hits': 0, 'transient_hits': 0,
            'in_tok': 0, 'cache_tok': 0, 'out_tok': 0, 'reas_tok': 0, 'tot_tok': 0,
            'cost_usd': 0.0,
            'by_provider': {p: 0 for p in self.slots},
        }
        self._key_cooldown_until = {p: 0.0 for p in self.slots}
        self._key_rate_streak = {p: 0 for p in self.slots}
        self._global_cooldown_until = 0.0
        self._outage_streak = 0

    def _acquire_rate_slot(self, provider, stop_evt):
        """쿨다운과 계정 합산 RPM 한도(62초 슬라이딩 창 + 최소 출발 간격)를 모두 통과할 때까지 대기한다."""
        while not stop_evt.is_set():
            now = time.time()
            cd = max(self._key_cooldown_until[provider], self._global_cooldown_until) - now
            if cd > 0:
                time.sleep(min(cd, 2.0))
                continue
            if self.rpm <= 0:
                return True
            with self._pacer_lock:
                now = time.time()
                # 쿨다운이 방금 다시 걸렸는지 재확인
                if max(self._key_cooldown_until[provider], self._global_cooldown_until) > now:
                    wait = 1.0
                else:
                    while self._req_times and now - self._req_times[0] >= 62.0:
                        self._req_times.popleft()
                    wait_win = (self._req_times[0] + 62.0 - now) if len(self._req_times) >= self.rpm else 0.0
                    wait_gap = (self._req_times[-1] + self._min_gap - now) if self._req_times else 0.0
                    wait = max(wait_win, wait_gap)
                    if wait <= 0.0:
                        self._req_times.append(now)
                        return True
            time.sleep(min(wait, 2.0))
        return False

    def run(self, items, make_prompt_fn, on_result_fn, system=None, temperature=0.3,
            max_tokens=None, progress_every=20, stop_when_fn=None):
        """items 리스트를 키1(≤5칸, 합산 rpm 준수) 스레드로 병렬 실행한다.

        make_prompt_fn(item) -> str
        on_result_fn(item, content, usage, meta, err) -> None
        stop_when_fn() -> bool (True가 되면 남은 큐를 비우지 않고 즉시 안전 종료)
        """
        q = queue.Queue()
        for it in items:
            q.put((it, 0))
        total = len(items)
        done = [0]
        t0 = time.time()
        stop_evt = threading.Event()

        def worker(provider, wid):
            key = self.keys[provider]
            while not stop_evt.is_set():
                if stop_when_fn is not None and stop_when_fn():
                    stop_evt.set()
                    return
                try:
                    item, attempt = q.get(timeout=0.5)
                except queue.Empty:
                    if done[0] >= total or (stop_when_fn is not None and stop_when_fn()):
                        return
                    continue
                if stop_when_fn is not None and stop_when_fn():
                    stop_evt.set()
                    q.task_done()
                    return
                if not self._acquire_rate_slot(provider, stop_evt):
                    q.put((item, attempt))
                    q.task_done()
                    return
                prompt = make_prompt_fn(item)
                content, usage, meta, err = call_hms_http(
                    prompt, key, system=system, model=self.model, temperature=temperature,
                    max_tokens=max_tokens, timeout=self.timeout,
                    url=self.url, extra_body=self.extra_body,
                )
                if err == 'rate':
                    with self.stats_lock:
                        self.stats['rate_hits'] += 1
                        now = time.time()
                        if now >= self._key_cooldown_until[provider]:
                            self._key_rate_streak[provider] += 1
                            streak = self._key_rate_streak[provider]
                            if provider == 'opengateway':
                                wait_s = min(60, 3 * (2 ** min(streak - 1, 4)))
                            else:
                                wait_s = min(300, 15 * (2 ** min(streak - 1, 4)))
                            self._key_cooldown_until[provider] = now + wait_s
                            extra = f" ({meta.get('err_body', '')[:120]})" if (provider == 'opengateway' and streak == 1 and self.stats['rate_hits'] <= 3) else ''
                            print(
                                f'[cooldown] provider={provider} rate streak={streak} → {wait_s}s 대기{extra}',
                                flush=True,
                            )
                    if attempt < self.max_transient_retries:
                        q.put((item, attempt + 1))
                        q.task_done()
                        continue
                elif is_transient_err(err):
                    with self.stats_lock:
                        self.stats['transient_hits'] += 1
                        now = time.time()
                        if now >= self._global_cooldown_until:
                            self._outage_streak += 1
                            streak = self._outage_streak
                            wait_s = min(60, 15 * (2 ** min(streak - 1, 2)))
                            self._global_cooldown_until = now + wait_s
                            print(
                                f'[cooldown] transient err={err} streak={streak} → '
                                f'전역 {wait_s}s 대기 (재시도 {attempt + 1}/{self.max_transient_retries})',
                                flush=True,
                            )
                    if attempt < self.max_transient_retries:
                        q.put((item, attempt + 1))
                        q.task_done()
                        continue
                elif err is not None and attempt < self.max_retries:
                    time.sleep(min(15, 2 * (attempt + 1)))
                    q.put((item, attempt + 1))
                    q.task_done()
                    continue

                if err is None:
                    with self.stats_lock:
                        self._key_rate_streak[provider] = 0
                        self._outage_streak = 0
                    self.logger.log_call(
                        provider=provider,
                        model=meta.get('model', self.model),
                        usage=usage,
                        content_preview=content,
                        response_id=meta.get('id', ''),
                        elapsed_ms=meta.get('elapsed_ms', 0),
                    )

                on_result_fn(item, content, usage, meta, err)
                with self.stats_lock:
                    done[0] += 1
                    if err is None:
                        raw_in = int(usage.get('prompt_tokens') or 0)
                        cached = int((usage.get('prompt_tokens_details') or {}).get('cached_tokens') or 0)
                        inp = max(0, raw_in - cached)
                        out_t = int(usage.get('completion_tokens') or 0)
                        reas_t = int((usage.get('completion_tokens_details') or {}).get('reasoning_tokens')
                                     or usage.get('reasoning_tokens') or 0)
                        c = calc_cost(provider, inp, out_t, cached, 0, model=self.model)['total']
                        self.stats['ok'] += 1
                        self.stats['by_provider'][provider] += 1
                        self.stats['in_tok'] += inp
                        self.stats['cache_tok'] += cached
                        self.stats['out_tok'] += out_t
                        self.stats['reas_tok'] += reas_t
                        self.stats['tot_tok'] += int(usage.get('total_tokens') or (inp + out_t + cached))
                        self.stats['cost_usd'] += c
                        if self.max_budget_usd is not None and self.stats['cost_usd'] >= self.max_budget_usd:
                            print(f'[budget] 상한 ${self.max_budget_usd:.2f} 도달 (${self.stats["cost_usd"]:.4f}) → 안전 중단', flush=True)
                            stop_evt.set()
                    else:
                        self.stats['err'] += 1
                    cur_done = done[0]
                    if progress_every and (cur_done % progress_every == 0 or cur_done == total):
                        el = max(0.01, time.time() - t0)
                        otps = self.stats['out_tok'] / el
                        ttps = self.stats['tot_tok'] / el
                        reas_pct = (self.stats['reas_tok'] / self.stats['out_tok'] * 100) if self.stats['out_tok'] else 0.0
                        cost_str = f' | ${self.stats["cost_usd"]:.4f}' if self.provider == 'opengateway' else ''
                        print(
                            f'[{cur_done}/{total}] ok={self.stats["ok"]} err={self.stats["err"]} '
                            f'rate={self.stats["rate_hits"]} ({self.stats["by_provider"]}) | '
                            f'in={self.stats["in_tok"]:,} cache={self.stats["cache_tok"]:,} '
                            f'out={self.stats["out_tok"]:,} (reas {reas_pct:.0f}%) '
                            f'({otps:.1f} out-tok/s, {ttps:.0f} tot-tok/s){cost_str} | {el:.1f}s',
                            flush=True,
                        )
                q.task_done()

        threads = []
        for prov, cnt in self.slots.items():
            for i in range(cnt):
                t = threading.Thread(target=worker, args=(prov, i), daemon=True)
                t.start()
                threads.append(t)
        while not stop_evt.is_set() and q.unfinished_tasks > 0:
            if stop_when_fn is not None and stop_when_fn():
                stop_evt.set()
                break
            time.sleep(0.2)
        if not stop_evt.is_set():
            q.join()
        stop_evt.set()
        for t in threads:
            t.join(timeout=5.0)
        return dict(self.stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true', help='키1 5칸(k1=5, k2=0) 라이브 스모크 테스트')
    ap.add_argument('--k1', type=int, default=5, help='키1 동시 칸 수 (최대 5)')
    ap.add_argument('--k2', type=int, default=0, help='키2 동시 칸 수 (기본 0, 미사용)')
    ap.add_argument('--n', type=int, default=5, help='스모크 테스트 요청 수')
    ap.add_argument('--no-omo', action='store_true', help='가상 omo 세션 로깅 끄기')
    a = ap.parse_args()

    if a.smoke:
        titles, qs = load_eval_exclusions()
        print(f'평가 누수 차단 목록 로드: 제목 {len(titles):,}개 · 질문 {len(qs):,}개', flush=True)
        pool = HMSPool(k1_slots=a.k1, k2_slots=a.k2, tag='smoke', log_omo=not a.no_omo)
        print(f'워커 시작: slots={pool.slots} (총 {sum(pool.slots.values())}칸)', flush=True)
        items = list(range(1, a.n + 1))
        results = []
        lock = threading.Lock()

        def on_res(it, content, usage, meta, err):
            with lock:
                results.append((it, content.strip(), usage, meta.get('elapsed_ms', 0), err))

        t0 = time.time()
        st = pool.run(
            items,
            make_prompt_fn=lambda i: f'{i} + {i} = ? 숫자만 한 줄로 답해.',
            on_result_fn=on_res,
            system='숫자만 간결히 답하라.',
            temperature=0.0,
            progress_every=3,
        )
        el = time.time() - t0
        results.sort(key=lambda x: x[0])
        for it, txt, u, ms, err in results:
            print(f'  #{it}: ans={txt!r} (expected {it*2}) | {ms:.0f}ms | tok={u.get("total_tokens", 0)} | err={err}')
        print(f'완료: {el:.2f}s | omo_log={pool.logger._path} | stats={st}')


if __name__ == '__main__':
    main()
