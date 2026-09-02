"""크롤러 공용 계층 — 네트워크 세션 + PII 마스킹.

clien/dcinside 크롤러가 PoliteSession과 PII 정규식을 각자 복사해 쓰고 있었다.
하나로 합치면서 2026-08-23 야간 실행에서 드러난 결함 4개를 수정한다.
상세: notes/09-crawler-postmortem.md
"""
import random
import re
import time

import requests

UA = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
    )
}

# ─────────────────────────────────────────────────────────── PII 마스킹
PHONE_RE = re.compile(r"(?:010|01[16789]|0\d{1,2})[-\s]?\d{3,4}[-\s]?\d{4}")
RRN_RE = re.compile(r"\d{6}[-\s][1234]\d{6}|\d{6}[-\s]\d{7}")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
MASKED_IP_RE = re.compile(r"\b\d{1,3}\.♡\.\d{1,3}\.\d{1,3}\b")
IPV4_RE = re.compile(r"\b(?:1[0-9]{2}|2[0-4]\d|25[0-5])\.(?:\d{1,3}\.){2}\d{1,3}\b")


def mask_pii(text: str) -> str:
    text = PHONE_RE.sub("[전화번호]", text)
    text = RRN_RE.sub("[주민번호]", text)
    text = EMAIL_RE.sub("[이메일]", text)
    text = MASKED_IP_RE.sub("[IP]", text)
    text = IPV4_RE.sub("[IP]", text)
    return text


# ─────────────────────────────────────────────────────────── 차단 판정
class Blocked(Exception):
    """차단이 확실할 때. 해당 게시판 수집을 중단해야 한다."""


class FetchFailed(Exception):
    """재시도해도 못 받았을 때. 그 URL만 건너뛴다."""


# 차단을 뜻하는 HTTP 상태
BLOCK_STATUS = {401, 403, 429}
# 일시적 서버 오류 — 재시도 대상
RETRY_STATUS = {500, 502, 503, 504}

# 정상 페이지는 클리앙 80KB+, 디시 50KB+. 차단/에러 페이지는 훨씬 짧다.
MIN_HTML_LEN = 5_000

# 문자열 마커는 "정상 본문에 절대 안 나올 것"만 남긴다.
#
# ⚠️ 제거된 마커와 이유 (2026-08-23):
#   "비상적인" / "비정상적인 접근" — 게시글 제목·meta에 흔함. 실제로 850건 손실 유발
#   "차단되었습니다"              — "계정이 차단되었습니다" 같은 글 제목이 흔함
#   "access denied"              — 프로그래밍 갤러리 본문에 등장 가능
# 차단 판정의 1차 근거는 문자열이 아니라 HTTP 상태 코드다.
BLOCK_MARKERS = ("kcaptcha",)

# 파싱이 연속으로 이만큼 실패하면 차단으로 본다
PARSE_FAIL_LIMIT = 5


class PoliteSession:
    def __init__(self, min_delay=1.5, max_delay=2.8, batch_limit=150,
                 cooldown_s=600, retries=3):
        self.sess = requests.Session()
        self.sess.headers.update(UA)
        self.min_delay = min_delay
        self.max_delay = max_delay
        self.batch_limit = batch_limit
        self.cooldown_s = cooldown_s
        self.retries = retries
        self.batch_count = 0
        self.total = 0
        self.parse_fails = 0

    def _cooldown_if_needed(self):
        if self.batch_count >= self.batch_limit:
            wait = self.cooldown_s + random.uniform(0, 30)
            print(f"[cooldown] {self.batch_limit}건 도달, {wait:.0f}초 대기", flush=True)
            time.sleep(wait)
            self.batch_count = 0

    def get(self, url: str) -> requests.Response:
        self._cooldown_if_needed()

        last_err = None
        for attempt in range(1, self.retries + 1):
            time.sleep(random.uniform(self.min_delay, self.max_delay))
            try:
                resp = self.sess.get(url, timeout=15)
            except (requests.Timeout, requests.ConnectionError) as e:
                # [수정 2] 네트워크 예외를 잡는다. 예전엔 여기서 프로세스가 죽었다.
                last_err = f"{type(e).__name__}"
                wait = 5 * (2 ** (attempt - 1))
                print(f"[retry {attempt}/{self.retries}] {last_err} → {wait}초 후 재시도: {url}",
                      flush=True)
                time.sleep(wait)
                continue

            self.batch_count += 1
            self.total += 1

            # [수정 1] HTTP 상태 코드가 1차 차단 신호다.
            if resp.status_code in BLOCK_STATUS:
                raise Blocked(f"HTTP {resp.status_code} (요청 {self.total}건째): {url}")
            if resp.status_code in RETRY_STATUS:
                last_err = f"HTTP {resp.status_code}"
                wait = 10 * attempt
                print(f"[retry {attempt}/{self.retries}] {last_err} → {wait}초 후: {url}",
                      flush=True)
                time.sleep(wait)
                continue
            if resp.status_code != 200:
                raise FetchFailed(f"HTTP {resp.status_code}: {url}")

            # 차단 페이지는 대체로 짧다
            if len(resp.text) < MIN_HTML_LEN:
                raise Blocked(f"응답이 비정상적으로 짧음 ({len(resp.text)}자): {url}")

            # [수정 3] 문자열 마커는 최후 수단. <head> 밖만 본다.
            body_start = resp.text.lower().find("<body")
            if body_start != -1:
                hay = resp.text[body_start:body_start + 4000].lower()
                if any(m in hay for m in BLOCK_MARKERS):
                    raise Blocked(f"차단 마커 발견: {url}")

            return resp

        raise FetchFailed(f"{self.retries}회 재시도 실패 ({last_err}): {url}")

    def note_parse(self, ok: bool):
        """파싱 성공 여부를 알린다. 연속 실패가 쌓이면 차단으로 판정한다.

        차단 페이지가 HTTP 200으로 오는 경우를 잡기 위한 마지막 안전망.
        """
        if ok:
            self.parse_fails = 0
            return
        self.parse_fails += 1
        if self.parse_fails >= PARSE_FAIL_LIMIT:
            raise Blocked(f"연속 {PARSE_FAIL_LIMIT}건 파싱 실패 — 차단 의심")
