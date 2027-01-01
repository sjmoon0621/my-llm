"""무설정 폴백 + 멀티 프로바이더 웹 검색 백엔드 (stdlib 전용).

환경변수 키가 있으면 우선 사용(Naver · Brave · Tavily · SearXNG)하고,
키가 없거나 모든 1순위 백엔드가 429/타임아웃 쿨다운 중이면 무키 폴백
(Google News RSS · DuckDuckGo HTML · 한국어 위키백과 MediaWiki API)으로 자동 전환한다.

Search · Hybrid · CrossRerank와 동일한 `(q, k) -> [(title, text, score)]`,
`is_relevant(hits, rag_min)`, `close()` 덕타이핑 인터페이스를 제공한다.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import email.utils
import html
import ipaddress
import json
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET


DEFAULT_TIMEOUT = 5.0
COOLDOWN_SEC = 120.0
USER_AGENT = 'SJ-Ko-Harness/1.0 (Local Research Assistant)'
_MAX_FETCH_BYTES = 512 * 1024
_COOLDOWN_CODES = frozenset((403, 429, 500, 502, 503, 504))
_NOISE_BLOCK_RE = re.compile(
    r'<(script|style|noscript|nav|footer|header)\b[^>]*>.*?</\1>',
    re.IGNORECASE | re.DOTALL,
)
_TAG_RE = re.compile(r'<[^>]+>')
_WS_RE = re.compile(r'\s+')
_CHARSET_RE = re.compile(r'charset=([A-Za-z0-9._-]+)', re.IGNORECASE)
_ISO_DATE_RE = re.compile(r'^(\d{4}-\d{2}-\d{2})')
_COMPACT_DATE_RE = re.compile(r'^(\d{4})(\d{2})(\d{2})$')
_DDG_LINK_RE = re.compile(
    r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
    re.IGNORECASE | re.DOTALL,
)
_DDG_SNIP_RE = re.compile(
    r'<(?:a|div)[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</(?:a|div)>',
    re.IGNORECASE | re.DOTALL,
)
_DDG_BLOCK_RE = re.compile(
    r'<div[^>]*class="[^"]*\bresult\b[^"]*"[^>]*>(.*?)(?=<div[^>]*class="[^"]*\bresult\b[^"]*"|$)',
    re.IGNORECASE | re.DOTALL,
)


def _strip_tags(text):
    if not text:
        return ''
    cleaned = _TAG_RE.sub(' ', text)
    return _WS_RE.sub(' ', html.unescape(cleaned)).strip()


def _clean_html(raw):
    if not raw:
        return ''
    stripped = _NOISE_BLOCK_RE.sub(' ', raw)
    return _strip_tags(stripped)


def _fmt_date(raw):
    """RFC-2822 · ISO-8601 · YYYYMMDD 날짜 문자열을 YYYY-MM-DD로 정규화한다."""
    text = str(raw or '').strip()
    if not text:
        return ''
    m = _ISO_DATE_RE.match(text)
    if m:
        return m.group(1)
    m = _COMPACT_DATE_RE.match(text)
    if m:
        return '{}-{}-{}'.format(m.group(1), m.group(2), m.group(3))
    try:
        dt = email.utils.parsedate_to_datetime(text)
        if dt.tzinfo is not None:
            dt = dt.astimezone(datetime.timezone.utc)
        return dt.strftime('%Y-%m-%d')
    except Exception:
        return ''


def _is_safe_http_url(url):
    try:
        parsed = urllib.parse.urlparse(str(url or '').strip())
    except Exception:
        return False
    if parsed.scheme not in ('http', 'https') or not parsed.netloc:
        return False
    host = (parsed.hostname or '').strip().lower().rstrip('.')
    if not host or host == 'localhost' or host.endswith('.localhost'):
        return False
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_loopback or ip.is_unspecified or ip.is_link_local:
            return False
    except ValueError:
        pass
    return True


def _decode_response_bytes(data, content_type=''):
    charset = ''
    m = _CHARSET_RE.search(str(content_type or ''))
    if m:
        charset = m.group(1).strip()
    for enc in ([charset] if charset else []) + ['utf-8', 'cp949', 'latin-1']:
        try:
            return data.decode(enc)
        except Exception:
            continue
    return data.decode('utf-8', errors='replace')


def _unwrap_ddg_url(href):
    href = html.unescape(str(href or '').strip())
    if href.startswith('//'):
        href = 'https:' + href
    parsed = urllib.parse.urlparse(href)
    if 'duckduckgo.com' in (parsed.hostname or '') and parsed.path.startswith('/l/'):
        qs = urllib.parse.parse_qs(parsed.query)
        target = (qs.get('uddg') or [''])[0]
        if target:
            return target
    return href


def _norm_key(title, url=''):
    t = re.sub(r'[\s\W_]+', '', str(title or '').lower())
    if t:
        return 't:' + t
    return 'u:' + str(url or '').strip().lower()


def web_fetch(url, timeout=DEFAULT_TIMEOUT, max_chars=1500, opener=None):
    """외부 HTTP(S) 페이지를 읽어 잡음 태그를 제거한 본문 앞부분을 돌려준다. 실패 시 ''."""
    if not _is_safe_http_url(url):
        return ''
    req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    open_fn = opener or urllib.request.urlopen
    try:
        with open_fn(req, timeout=timeout) as resp:
            ctype = ''
            headers = getattr(resp, 'headers', None)
            if headers is not None:
                ctype = headers.get('Content-Type', '') if hasattr(headers, 'get') else ''
            if ctype and not any(tok in ctype.lower() for tok in ('text/', 'html', 'xml', 'json')):
                return ''
            raw = resp.read(_MAX_FETCH_BYTES)
    except Exception:
        return ''
    text = _clean_html(_decode_response_bytes(raw, ctype))
    return text[:max(0, int(max_chars))]


class WebSearch:
    """멀티 프로바이더 + 429 쿨다운 폴백 웹 검색기 (초기화 시 네트워크 I/O 없음)."""
    has_web = True

    def __init__(self, timeout=DEFAULT_TIMEOUT, cooldown_sec=COOLDOWN_SEC,
                 fetch_thin=False, env=None, opener=None, clock_fn=time.monotonic):
        self.timeout = float(timeout)
        self.cooldown_sec = float(cooldown_sec)
        self.fetch_thin = bool(fetch_thin)
        self._env = dict(os.environ if env is None else env)
        self._opener = opener
        self._clock = clock_fn
        self._cooldown_until = {}
        self._lock = threading.Lock()

    def _priority1_providers(self):
        out = []
        if self._env.get('NAVER_CLIENT_ID') and self._env.get('NAVER_CLIENT_SECRET'):
            out.append('naver')
        if self._env.get('BRAVE_API_KEY'):
            out.append('brave')
        if self._env.get('TAVILY_API_KEY'):
            out.append('tavily')
        if self._env.get('SEARXNG_URL'):
            out.append('searxng')
        return out

    def _priority2_providers(self):
        return ['gnews', 'ddg', 'wiki_live']

    def _in_cooldown(self, name):
        with self._lock:
            return self._clock() < self._cooldown_until.get(name, 0.0)

    def _mark_cooldown(self, name):
        with self._lock:
            self._cooldown_until[name] = self._clock() + self.cooldown_sec

    def _http_get(self, url, headers=None, data=None):
        hdrs = {'User-Agent': USER_AGENT}
        if headers:
            hdrs.update(headers)
        req = urllib.request.Request(url, data=data, headers=hdrs)
        open_fn = self._opener or urllib.request.urlopen
        with open_fn(req, timeout=self.timeout) as resp:
            ctype = ''
            r_hdrs = getattr(resp, 'headers', None)
            if r_hdrs is not None and hasattr(r_hdrs, 'get'):
                ctype = r_hdrs.get('Content-Type', '')
            raw = resp.read(_MAX_FETCH_BYTES)
        return _decode_response_bytes(raw, ctype)

    def _run_provider(self, name, q, limit):
        if self._in_cooldown(name):
            return []
        try:
            fn = getattr(self, '_search_' + name)
            return fn(q, limit)
        except urllib.error.HTTPError as e:
            if e.code in _COOLDOWN_CODES:
                self._mark_cooldown(name)
            return []
        except (TimeoutError, socket.timeout):
            self._mark_cooldown(name)
            return []
        except urllib.error.URLError as e:
            if isinstance(getattr(e, 'reason', None), (TimeoutError, socket.timeout)):
                self._mark_cooldown(name)
            return []
        except Exception:
            return []

    def _search_naver(self, q, limit):
        hdrs = {
            'X-Naver-Client-Id': self._env['NAVER_CLIENT_ID'],
            'X-Naver-Client-Secret': self._env['NAVER_CLIENT_SECRET'],
        }
        enc_q = urllib.parse.quote(q)
        items = []
        for idx, kind in enumerate(('news', 'webkr', 'encyc')):
            url = 'https://openapi.naver.com/v1/search/{}.json?query={}&display={}'.format(
                kind, enc_q, max(1, min(limit, 5)))
            data = json.loads(self._http_get(url, headers=hdrs))
            for rank, row in enumerate(data.get('items') or []):
                title = _strip_tags(row.get('title', ''))
                text = _strip_tags(row.get('description', ''))
                link = row.get('originallink') or row.get('link') or ''
                date = _fmt_date(row.get('pubDate', ''))
                if title or text:
                    items.append(dict(title=title, text=text, url=link, date=date,
                                      source='naver:' + kind, score=3.2 - 0.1 * idx - 0.05 * rank))
        return items

    def _search_brave(self, q, limit):
        url = 'https://api.search.brave.com/res/v1/web/search?q={}&count={}'.format(
            urllib.parse.quote(q), max(1, min(limit, 10)))
        hdrs = {
            'Accept': 'application/json',
            'X-Subscription-Token': self._env['BRAVE_API_KEY'],
        }
        data = json.loads(self._http_get(url, headers=hdrs))
        rows = (data.get('web') or {}).get('results') or []
        out = []
        for rank, row in enumerate(rows):
            title = _strip_tags(row.get('title', ''))
            text = _strip_tags(row.get('description', ''))
            date = _fmt_date(row.get('page_age') or row.get('age') or '')
            if title or text:
                out.append(dict(title=title, text=text, url=row.get('url', ''), date=date,
                                source='brave', score=3.0 - 0.05 * rank))
        return out

    def _search_tavily(self, q, limit):
        payload = json.dumps({
            'api_key': self._env['TAVILY_API_KEY'],
            'query': q,
            'max_results': max(1, min(limit, 10)),
        }).encode('utf-8')
        data = json.loads(self._http_get(
            'https://api.tavily.com/search',
            headers={'Content-Type': 'application/json'},
            data=payload,
        ))
        out = []
        for rank, row in enumerate(data.get('results') or []):
            title = _strip_tags(row.get('title', ''))
            text = _strip_tags(row.get('content', ''))
            date = _fmt_date(row.get('published_date', ''))
            score = float(row.get('score', 3.0 - 0.05 * rank))
            if title or text:
                out.append(dict(title=title, text=text, url=row.get('url', ''), date=date,
                                source='tavily', score=score))
        return out

    def _search_searxng(self, q, limit):
        base = self._env['SEARXNG_URL'].rstrip('/')
        url = '{}/search?q={}&format=json'.format(base, urllib.parse.quote(q))
        data = json.loads(self._http_get(url, headers={'Accept': 'application/json'}))
        out = []
        for rank, row in enumerate((data.get('results') or [])[:limit]):
            title = _strip_tags(row.get('title', ''))
            text = _strip_tags(row.get('content', ''))
            date = _fmt_date(row.get('publishedDate', ''))
            if title or text:
                out.append(dict(title=title, text=text, url=row.get('url', ''), date=date,
                                source='searxng', score=2.8 - 0.05 * rank))
        return out

    @staticmethod
    def _xml_text(item, tag):
        child = item.find(tag)
        if child is None:
            return ''
        return ''.join(child.itertext())

    def _search_gnews(self, q, limit):
        url = 'https://news.google.com/rss/search?q={}&hl=ko&gl=KR&ceid=KR:ko'.format(
            urllib.parse.quote(q))
        xml_text = self._http_get(url)
        root = ET.fromstring(xml_text)
        out = []
        for rank, item in enumerate(root.findall('.//item')[:limit]):
            title = _strip_tags(self._xml_text(item, 'title'))
            desc = _strip_tags(self._xml_text(item, 'description'))
            link = self._xml_text(item, 'link').strip()
            date = _fmt_date(self._xml_text(item, 'pubDate'))
            if not title and not desc:
                continue
            out.append(dict(title=title, text=desc or title, url=link, date=date,
                            source='gnews', score=2.2 - 0.05 * rank))
        return out

    def _search_ddg(self, q, limit):
        url = 'https://html.duckduckgo.com/html/?q={}'.format(urllib.parse.quote(q))
        body = self._http_get(url)
        out = []
        blocks = _DDG_BLOCK_RE.findall(body)
        if not blocks:
            blocks = [body]
        for block in blocks:
            lm = _DDG_LINK_RE.search(block)
            if not lm:
                continue
            link = _unwrap_ddg_url(lm.group(1))
            title = _strip_tags(lm.group(2))
            sm = _DDG_SNIP_RE.search(block)
            text = _strip_tags(sm.group(1)) if sm else ''
            if title or text:
                out.append(dict(title=title, text=text or title, url=link, date='',
                                source='ddg', score=2.0 - 0.05 * len(out)))
            if len(out) >= limit:
                break
        return out

    def _search_wiki_live(self, q, limit):
        url = (
            'https://ko.wikipedia.org/w/api.php?action=query&list=search'
            '&srsearch={}&utf8=1&format=json&srlimit={}'
        ).format(urllib.parse.quote(q), max(1, min(limit, 5)))
        data = json.loads(self._http_get(url))
        rows = (data.get('query') or {}).get('search') or []
        out = []
        for rank, row in enumerate(rows):
            title = _strip_tags(row.get('title', ''))
            text = _strip_tags(row.get('snippet', ''))
            date = _fmt_date(row.get('timestamp', ''))
            link = 'https://ko.wikipedia.org/wiki/' + urllib.parse.quote(title.replace(' ', '_'))
            if title or text:
                out.append(dict(title=title, text=text, url=link, date=date,
                                source='wiki_live', score=1.8 - 0.05 * rank))
        return out

    def _run_group(self, providers, q, limit):
        active = [name for name in providers if not self._in_cooldown(name)]
        if not active:
            return []
        collected = []
        with ThreadPoolExecutor(max_workers=min(3, len(active))) as ex:
            futs = [ex.submit(self._run_provider, name, q, limit) for name in active]
            for fut in as_completed(futs):
                try:
                    collected.extend(fut.result() or [])
                except Exception:
                    continue
        return collected

    def search_raw(self, q, limit=6):
        query = str(q or '').strip()
        if not query:
            return []
        limit = max(1, int(limit))
        p1 = self._priority1_providers()
        results = self._run_group(p1, query, limit) if p1 else []
        if not results:
            results = self._run_group(self._priority2_providers(), query, limit)
        results.sort(key=lambda r: -float(r.get('score', 0.0)))
        deduped, seen = [], set()
        for row in results:
            key = _norm_key(row.get('title'), row.get('url'))
            if key in seen:
                continue
            seen.add(key)
            deduped.append(row)
            if len(deduped) >= limit:
                break
        if self.fetch_thin and deduped:
            thin = [r for r in deduped if len(str(r.get('text') or '')) < 80 and r.get('url')][:2]
            if thin:
                with ThreadPoolExecutor(max_workers=len(thin)) as ex:
                    fut_map = {ex.submit(web_fetch, r['url'], self.timeout, 1500, self._opener): r for r in thin}
                    for fut in as_completed(fut_map):
                        fetched = fut.result()
                        if fetched and len(fetched) > len(str(fut_map[fut].get('text') or '')):
                            fut_map[fut]['text'] = fetched
        return deduped

    def __call__(self, q, k=3):
        rows = self.search_raw(q, limit=max(1, int(k)) * 2)[:max(1, int(k))]
        out = []
        for row in rows:
            date = str(row.get('date') or '').strip()
            title = str(row.get('title') or '웹 문서').strip()
            header = '[{}] {}'.format(date, title) if date else title
            text = str(row.get('text') or '').strip()[:450]
            out.append((header, text, float(row.get('score', 0.0))))
        return out

    def is_relevant(self, hits, rag_min):
        return bool(hits)

    def close(self):
        pass
