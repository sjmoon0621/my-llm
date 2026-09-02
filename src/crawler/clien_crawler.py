import argparse
import json
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "raw" / "clien"

from crawler.common import Blocked, FetchFailed, PoliteSession, mask_pii

BOARDS = ["park", "lecture", "use", "kin"]
DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")

# 정제기(clean_corpus.py)의 하한과 맞춘다. 예전엔 100자라
# 100~300자 글을 저장했다가 정제 단계에서 전부 버리고 있었다.
MIN_BODY_CHARS = 300

def list_url(board: str, page: int) -> str:
    return f"https://www.clien.net/service/board/{board}?po={(page - 1) * 30}"


def view_url(board: str, no: int) -> str:
    return f"https://www.clien.net/service/board/{board}/{no}"


def parse_list(html_text: str, board: str) -> list[int]:
    soup = BeautifulSoup(html_text, "lxml")
    nums = []
    for item in soup.select("div.list_item"):
        cls = item.get("class") or []
        if "notice" in cls or "hongbo" in cls or "blocked" in cls:
            continue
        a = item.select_one("a.list_subject")
        if not a:
            continue
        m = re.search(rf"/service/board/{board}/(\d+)", a["href"])
        if m:
            nums.append(int(m.group(1)))
    return sorted(set(nums))


def parse_view(html_text: str) -> dict | None:
    soup = BeautifulSoup(html_text, "lxml")
    title_el = soup.select_one(".post_subject")
    body_el = soup.select_one(".post_article")
    if not title_el or not body_el:
        return None
    for tag in title_el.select(".post_category, .post_reply, .post_symph"):
        tag.decompose()
    title = title_el.get_text(strip=True)
    date_el = soup.select_one(".view_count.date")
    date_m = DATE_RE.search(date_el.get_text()) if date_el else None
    date_txt = date_m.group(0) if date_m else ""
    for tag in body_el(["script", "style", "img", "iframe", "video"]):
        tag.decompose()
    body = body_el.get_text("\n", strip=True)
    return {"title": title, "body": body, "date": date_txt}


def crawl_board(ps: PoliteSession, board: str, max_posts: int, out_path: Path,
                seen: set[int], start_page: int = 1, max_pages: int = 200) -> int:
    saved = 0
    stale_pages = 0
    for page in range(start_page, start_page + max_pages):
        if saved >= max_posts:
            break
        try:
            resp = ps.get(list_url(board, page))
        except Blocked as e:
            print(f"[차단] {board} p{page}: {e}", file=sys.stderr, flush=True)
            break
        except FetchFailed as e:
            print(f"[건너뜀] {board} p{page}: {e}", file=sys.stderr, flush=True)
            continue
        post_nums = parse_list(resp.text, board)
        fresh = [n for n in post_nums if n not in seen]
        if not fresh:
            stale_pages += 1
            if stale_pages >= 2:
                print(f"[종료] {board}: p{page}에 새 글 없음", flush=True)
                break
            continue
        stale_pages = 0
        # 페이지마다 "요청 대비 산출"을 남긴다.
        # 2026-08-23 페이지네이션 버그(221 reqs / 21 posts)는 이 비율로만 드러났다.
        # 사후 분석이 아니라 실시간으로 보이게 하는 것이 목적.
        print(f"[p{page}] {board}: 신규 {len(fresh)}/{len(post_nums)} · "
              f"누적 {saved}/{max_posts} · 요청 {ps.total}", flush=True)
        for no in fresh[: max_posts - saved]:
            try:
                vresp = ps.get(view_url(board, no))
            except Blocked as e:
                print(f"[차단] {board}: {e}", file=sys.stderr, flush=True)
                return saved
            except FetchFailed as e:
                print(f"[건너뜀] {board}/{no}: {e}", file=sys.stderr, flush=True)
                seen.add(no)
                continue
            parsed = parse_view(vresp.text)
            seen.add(no)
            try:
                ps.note_parse(parsed is not None)
            except Blocked as e:
                print(f"[차단] {board}: {e}", file=sys.stderr, flush=True)
                return saved
            if not parsed or len(parsed["body"]) < MIN_BODY_CHARS:
                continue
            rec = {
                "source": "clien",
                "board": board,
                "post_no": no,
                "url": view_url(board, no),
                "title": mask_pii(parsed["title"]),
                "body": mask_pii(parsed["body"]),
                "date": parsed["date"],
                "crawled_at": datetime.now(timezone.utc).isoformat(),
            }
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            saved += 1
    return saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boards", default=",".join(BOARDS))
    ap.add_argument("--max-posts", type=int, default=10)
    ap.add_argument("--min-delay", type=float, default=1.5)
    ap.add_argument("--max-delay", type=float, default=2.8)
    ap.add_argument("--batch-limit", type=int, default=150)
    ap.add_argument("--cooldown", type=int, default=600)
    ap.add_argument("--start-page", type=int, default=1,
                    help="이어받기용. 이미 N페이지까지 긁었으면 N+1부터 시작")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ps = PoliteSession(args.min_delay, args.max_delay, args.batch_limit, args.cooldown)

    for board in [b.strip() for b in args.boards.split(",")]:
        out_path = OUT_DIR / f"{board}.jsonl"
        seen: set[int] = set()
        if out_path.exists():
            for line in out_path.read_text(encoding="utf-8").splitlines():
                try:
                    seen.add(json.loads(line)["post_no"])
                except Exception:
                    pass
        n_before = len(seen)
        t0 = time.time()
        saved = crawl_board(ps, board, args.max_posts, out_path, seen, args.start_page)
        print(f"[done] clien/{board}: +{saved} posts ({n_before}->{len(seen)} known), "
              f"{ps.total} reqs total, {time.time()-t0:.0f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
