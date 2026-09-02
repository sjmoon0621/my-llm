"""SFT용 질문-답변 쌍 생성 (Self-Instruct / Alpaca 방식).

opencode CLI를 통해 모델을 호출한다.

    .venv/bin/python src/sft/gen_qa.py --target 500

동작:
  1. seed 풀에서 질문 5개를 랜덤 샘플 → few-shot 예시로 사용
  2. 주제 축을 하나 지정해 신규 질문 N개 생성 요청
  3. SimHash로 중복 검사 → 통과분만 풀에 추가
  4. 각 질문에 답변 생성 → JSONL 저장
  5. 목표량까지 반복

풀이 커질수록 샘플 조합이 다양해져 질문 다양성이 유지된다.
(한 번에 "질문 500개 만들어"라고 하면 비슷한 것만 쏟아진다)

중단해도 안전하다. 재실행하면 기존 풀과 결과를 읽어 이어서 진행한다.
"""
import argparse
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "sft"
POOL_PATH = OUT_DIR / "question_pool.json"
QA_PATH = OUT_DIR / "qa_pairs.jsonl"

MODEL = "opencode/x-preview-f-free"   # 인증 불필요·cost 0 (실측). --model로 변경 가능

# 주제 축 — 매번 하나를 지정해 커버리지를 넓힌다
TOPICS = [
    "일상 대화", "고민 상담", "물리·과학", "수학", "프로그래밍",
    "요리·음식", "학교·공부", "취미·문화", "건강·운동", "돈·생활",
    "인간관계", "감정 표현", "여행", "뉴스·시사", "잡담",
]

# ─────────────────────────────────────────── SimHash (clean_corpus.py와 동일)
SIMHASH_BITS = 64
SIMHASH_MAX_DIST = 6      # 질문은 짧아서 본문(3)보다 느슨하게
SHINGLE = 3


def simhash(text: str) -> int:
    grams = [text[i:i + SHINGLE] for i in range(max(1, len(text) - SHINGLE + 1))]
    if not grams:
        return 0
    v = [0] * SIMHASH_BITS
    for g in grams:
        h = hash(g) & ((1 << SIMHASH_BITS) - 1)
        for b in range(SIMHASH_BITS):
            v[b] += 1 if (h >> b) & 1 else -1
    out = 0
    for b in range(SIMHASH_BITS):
        if v[b] > 0:
            out |= 1 << b
    return out


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


# ─────────────────────────────────────────── 모델 호출
def call_model(prompt: str, timeout: int = 180, model: str | None = None,
               retries: int = 3) -> str:
    """opencode run으로 모델을 호출하고 텍스트 응답만 돌려준다.

    무료 게이트웨이 모델은 `network_error`를 자주 뱉는다(실측).
    에러에 isRetryable:true가 붙으므로 호출 단위로 재시도한다.
    """
    last = None
    for attempt in range(1, retries + 1):
        try:
            return _call_once(prompt, timeout, model)
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            last = e
            if attempt < retries:
                wait = 5 * attempt
                print(f"  [재시도 {attempt}/{retries}] {str(e)[:80]} → {wait}초", flush=True)
                time.sleep(wait)
    raise RuntimeError(f"{retries}회 재시도 실패: {str(last)[:200]}")


def _call_once(prompt: str, timeout: int, model: str | None) -> str:
    proc = subprocess.run(
        ["opencode", "run", "-m", model or MODEL, "--format", "json", prompt],
        capture_output=True, text=True, timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"opencode 실패 (rc={proc.returncode}): {proc.stderr[:300]}")

    # --format json은 이벤트를 줄 단위 JSON으로 흘린다.
    # 텍스트 파트만 모으고, 에러 이벤트가 있으면 즉시 알린다.
    chunks = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "error":
            raise RuntimeError(f"모델 오류: {json.dumps(ev.get('error', {}), ensure_ascii=False)[:300]}")
        # 실측 구조: {"type":"text","part":{"type":"text","text":"..."}}
        if ev.get("type") == "text":
            part = ev.get("part") or {}
            txt = part.get("text")
            if isinstance(txt, str):
                chunks.append(txt)
    text = "".join(chunks).strip()
    return text or proc.stdout.strip()


def extract_json_array(text: str) -> list[str]:
    """모델 출력에서 JSON 배열을 건져낸다. 설명을 덧붙여도 견딘다."""
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return []
    try:
        arr = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    return [str(x).strip() for x in arr if isinstance(x, (str, int, float)) and str(x).strip()]


# ─────────────────────────────────────────── 프롬프트
def build_question_prompt(samples: list[str], topic: str, n: int) -> str:
    ex = "\n".join(f"- {s}" for s in samples)
    return f"""아래는 한국어 질문 예시다.

{ex}

위와 같은 자연스러운 한국어 구어체로, **{topic}** 주제의 새로운 질문 {n}개를 만들어라.

조건:
- 위 예시와 주제·표현이 겹치지 않을 것
- 실제 사람이 물어볼 법한 자연스러운 문장
- 서로 다른 상황·관점을 다룰 것

JSON 배열만 출력해라. 설명·머리말·코드펜스 금지.
["질문1", "질문2", ...]"""


def build_answer_prompt(question: str) -> str:
    return f"""다음 질문에 한국어로 답해라.

질문: {question}

조건:
- 자연스러운 한국어 구어체
- 3~6문장
- 목록·헤더·마크다운 기호 쓰지 말 것
- 답변 본문만 출력. 머리말이나 "답변:" 같은 접두어 금지"""


# ─────────────────────────────────────────── 메인
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=500, help="목표 QA 쌍 수")
    ap.add_argument("--batch", type=int, default=20, help="한 번에 생성할 질문 수")
    ap.add_argument("--samples", type=int, default=5, help="few-shot에 넣을 seed 수")
    ap.add_argument("--sleep", type=float, default=1.0, help="호출 간 대기(초)")
    ap.add_argument("--model", default=MODEL, help="opencode 모델 ID")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 이어받기: 기존 풀·결과 로드
    pool = json.loads(POOL_PATH.read_text(encoding="utf-8")) if POOL_PATH.exists() else []
    if not pool:
        print("❌ seed 풀이 비어 있다. data/sft/question_pool.json에 질문 30~50개를 먼저 넣어라.",
              file=sys.stderr)
        print("   (직접 쓰거나, 크롤링한 kin 게시판 제목에서 뽑으면 된다)", file=sys.stderr)
        sys.exit(1)

    done_qs = set()
    if QA_PATH.exists():
        for line in QA_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_qs.add(json.loads(line)["question"])
    print(f"시작: seed 풀 {len(pool)}개 · 기존 QA {len(done_qs)}쌍 · 목표 {args.target}쌍", flush=True)

    hashes = [simhash(q) for q in pool]
    n_saved = len(done_qs)
    n_dup = n_fail = 0

    while n_saved < args.target:
        topic = random.choice(TOPICS)
        samples = random.sample(pool, min(args.samples, len(pool)))

        try:
            raw = call_model(build_question_prompt(samples, topic, args.batch), model=args.model)
        except Exception as e:
            n_fail += 1
            print(f"[질문생성 실패 {n_fail}] {e}", file=sys.stderr, flush=True)
            if n_fail >= 5:
                print("연속 실패 5회 — 중단", file=sys.stderr)
                break
            time.sleep(10)
            continue
        n_fail = 0

        new_qs = []
        for q in extract_json_array(raw):
            h = simhash(q)
            if any(hamming(h, prev) <= SIMHASH_MAX_DIST for prev in hashes):
                n_dup += 1
                continue
            hashes.append(h)
            pool.append(q)
            new_qs.append(q)

        print(f"[{topic}] 신규 질문 {len(new_qs)}/{args.batch} · 누적풀 {len(pool)} · 중복누적 {n_dup}",
              flush=True)
        POOL_PATH.write_text(json.dumps(pool, ensure_ascii=False, indent=1), encoding="utf-8")

        # 답변 생성
        for q in new_qs:
            if n_saved >= args.target:
                break
            if q in done_qs:
                continue
            try:
                ans = call_model(build_answer_prompt(q), model=args.model)
            except Exception as e:
                print(f"  [답변실패] {q[:30]}… {e}", file=sys.stderr, flush=True)
                time.sleep(5)
                continue
            if len(ans) < 10:
                continue
            with QA_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"question": q, "answer": ans, "topic": topic,
                                    "model": args.model}, ensure_ascii=False) + "\n")
            done_qs.add(q)
            n_saved += 1
            if n_saved % 10 == 0:
                print(f"  → 저장 {n_saved}/{args.target}", flush=True)
            time.sleep(args.sleep)

    print(f"\n완료: QA {n_saved}쌍 · 질문풀 {len(pool)}개 · 중복 걸러냄 {n_dup}개")
    print(f"  {QA_PATH}")


if __name__ == "__main__":
    main()
