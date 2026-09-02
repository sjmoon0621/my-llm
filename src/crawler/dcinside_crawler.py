import argparse
import hashlib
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
OUT_DIR = ROOT / "data" / "raw" / "dcinside"

UA = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
    )
}

GALLERIES = {
    "programming": "major",
    "physics": "minor",
    "chemistry": "minor",
    "science": "major",
    "history": "major",
    "cook": "minor",
    "travel": "major",
    "book": "major",
    "music": "major",
}

BLOCKED_GALLERIES = {
    "47", "cat", "dog", "stock_new", "stock_new2", "baseball_new8",
    "m_entertainer1", "ib_new", "d_fighter_new1", "produce48",
    "sportsseoul", "metakr", "salgoonews", "singo", "rezero",
}

from crawler.common import Blocked, FetchFailed, PoliteSession, mask_pii

# 정제기 하한과 일치시킨다 (예전 100자 → 정제 단계에서 전부 버려짐)
MIN_BODY_CHARS = 300


def list_url(gid: str, kind: str, page: int) -> str:
    base = "board" if kind == "major" else "mgallery/board"
    return f"https://gall.dcinside.com/{base}/lists/?id={gid}&page={page}"


def view_url(gid: str, kind: str, no: int) -> str:
    base = "board" if kind == "major" else "mgallery/board"
    return f"https://gall.dcinside.com/{base}/view/?id={gid}&no={no}"


def parse_list(html: str, gid: str) -> list[int]:
    soup = BeautifulSoup(html, "lxml")
    nums = []
    for tr in soup.select("table.gall_list tbody tr.us-post"):
        if "notice" in (tr.get("class") or []):
            continue
        num_cell = tr.select_one("td.gall_num")
        if num_cell and "공지" in num_cell.get_text():
            continue
        a = tr.select_one('a[href*="no="]')
        if not a:
            continue
        m = re.search(r"[?&]no=(\d+)", a["href"])
        if m:
            nums.append(int(m.group(1)))
    return sorted(set(nums))


def parse_view(html: str) -> dict | None:
    soup = BeautifulSoup(html, "lxml")
    title_el = soup.select_one(".title_subject") or soup.select_one(".view_title")
    body_el = soup.select_one("div.write_div") or soup.select_one("#news_write")
    if not title_el or not body_el:
        return None
    for tag in body_el(["script", "style", "img", "iframe", "video", "ad_div"]):
        tag.decompose()
    body = body_el.get_text("\n", strip=True)
    date_el = soup.select_one(".fl.date") or soup.select_one(".gall_date")
    date_txt = date_el.get_text(strip=True) if date_el else ""
    return {"title": title_el.get_text(strip=True), "body": body, "date": date_txt}


def crawl_gallery(ps: PoliteSession, gid: str, kind: str, max_posts: int, out_path: Path,
                  seen: set[int], start_page: int = 1, max_pages: int = 200) -> int:
    saved = 0
    stale_pages = 0
    for page in range(start_page, start_page + max_pages):
        if saved >= max_posts:
            break
        try:
            resp = ps.get(list_url(gid, kind, page))
        except Blocked as e:
            print(f"[차단] {gid} p{page}: {e}", file=sys.stderr, flush=True)
            break
        except FetchFailed as e:
            print(f"[건너뜀] {gid} p{page}: {e}", file=sys.stderr, flush=True)
            continue
        post_nums = parse_list(resp.text, gid)
        fresh = [n for n in post_nums if n not in seen]
        if not fresh:
            stale_pages += 1
            if stale_pages >= 2:
                print(f"[종료] {gid}: p{page}에 새 글 없음", flush=True)
                break
            continue
        stale_pages = 0
        # 페이지마다 "요청 대비 산출"을 남긴다.
        # 2026-08-23 페이지네이션 버그(221 reqs / 21 posts)는 이 비율로만 드러났다.
        # 사후 분석이 아니라 실시간으로 보이게 하는 것이 목적.
        print(f"[p{page}] {gid}: 신규 {len(fresh)}/{len(post_nums)} · "
              f"누적 {saved}/{max_posts} · 요청 {ps.total}", flush=True)
        for no in fresh[: max_posts - saved]:
            try:
                vresp = ps.get(view_url(gid, kind, no))
            except Blocked as e:
                print(f"[차단] {gid}: {e}", file=sys.stderr, flush=True)
                return saved
            except FetchFailed as e:
                print(f"[건너뜀] {gid}/{no}: {e}", file=sys.stderr, flush=True)
                seen.add(no)
                continue
            parsed = parse_view(vresp.text)
            seen.add(no)
            try:
                ps.note_parse(parsed is not None)
            except Blocked as e:
                print(f"[차단] {gid}: {e}", file=sys.stderr, flush=True)
                return saved
            if not parsed or len(parsed["body"]) < MIN_BODY_CHARS:
                continue
            rec = {
                "source": "dcinside",
                "board": gid,
                "post_no": no,
                "url": view_url(gid, kind, no),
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
    ap.add_argument("--galleries", default="programming,science,history,cook")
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

    gids = [g.strip() for g in args.galleries.split(",")]
    for gid in gids:
        if gid in BLOCKED_GALLERIES:
            print(f"[skip] {gid}: robots.txt blocked")
            continue
        kind = GALLERIES.get(gid)
        if not kind:
            print(f"[skip] {gid}: unknown gallery id")
            continue
        out_path = OUT_DIR / f"{gid}.jsonl"
        seen: set[int] = set()
        if out_path.exists():
            for line in out_path.read_text(encoding="utf-8").splitlines():
                try:
                    seen.add(json.loads(line)["post_no"])
                except Exception:
                    pass
        n_before = len(seen)
        t0 = time.time()
        saved = crawl_gallery(ps, gid, kind, args.max_posts, out_path, seen, args.start_page)
        dt = time.time() - t0
        print(f"[done] {gid}: +{saved} posts ({n_before}->{len(seen)} known), "
              f"{ps.total} reqs, {dt:.0f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
