"""Ollama에 등록한 GGUF 소형 언어모델을 위한 간단한 자동 벤치마크.

이 테스트는 identity SFT의 암기 여부가 아니라 다음 일곱 영역을 본다.

    산술 / 논리 / 한국어 독해 / 기초 지식 / 패턴 / 문맥 기억 / 지시 준수

모든 문항은 짧은 정답으로 자동 채점한다. 표준 학술 벤치마크를 대체하지는
않지만, 작은 체크포인트 사이에서 무엇이 좋아지고 나빠졌는지 빠르게 확인하는
회귀 테스트로 쓸 수 있다.

사용법:

    # 먼저 GGUF를 Ollama에 등록하고 서버를 실행한다.
    cd runs/05_260902_sft_6.3M
    ollama create my-llm -f Modelfile
    ollama serve

    # 전체 35문항
    .venv/bin/python src/benchmark_gguf.py --model my-llm

    # 빠른 점검: 영역마다 첫 두 문항만
    .venv/bin/python src/benchmark_gguf.py --model my-llm --quick

    # 특정 영역만
    .venv/bin/python src/benchmark_gguf.py --model my-llm \
        --categories arithmetic,logic,context

결과는 기본적으로 runs/benchmarks/ 아래 JSON과 Markdown으로 함께 저장된다.
Ollama API는 로컬 컴퓨터(기본 http://127.0.0.1:11434)에서만 호출한다.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable


CATEGORY_NAMES = {
    "arithmetic": "산술",
    "logic": "논리",
    "reading": "한국어 독해",
    "knowledge": "기초 지식",
    "pattern": "패턴",
    "context": "문맥 기억",
    "instruction": "지시 준수",
}


@dataclass(frozen=True)
class Case:
    id: str
    category: str
    question: str
    answers: tuple[str, ...]
    match: str = "text"  # text / number / strict


CASES = [
    # 산술: 계산 결과만 확인한다.
    Case("arithmetic-01", "arithmetic", "7 더하기 5는 얼마인가?", ("12",), "number"),
    Case("arithmetic-02", "arithmetic", "23에서 8을 빼면 얼마인가?", ("15",), "number"),
    Case("arithmetic-03", "arithmetic", "6 곱하기 7은 얼마인가?", ("42",), "number"),
    Case("arithmetic-04", "arithmetic", "48을 6으로 나누면 얼마인가?", ("8",), "number"),
    Case("arithmetic-05", "arithmetic", "2 + 3 × 4를 계산하라.", ("14",), "number"),

    # 논리: 문제 안에 필요한 정보가 모두 있다.
    Case("logic-01", "logic",
         "철수는 영희보다 키가 크고, 영희는 민수보다 키가 크다. 세 사람 중 가장 키가 큰 사람은?",
         ("철수",)),
    Case("logic-02", "logic",
         "모든 고래는 포유류다. 보라는 고래다. 보라는 포유류인가? 예 또는 아니오로 답하라.",
         ("예", "네")),
    Case("logic-03", "logic",
         "상자의 색은 빨강 또는 파랑 중 하나다. 상자는 빨강이 아니다. 상자의 색은?",
         ("파랑", "파란색")),
    Case("logic-04", "logic",
         "모든 고양이는 검다. 나비는 고양이다. 나비의 색은?",
         ("검정", "검은색", "검다")),
    Case("logic-05", "logic",
         "불이 켜지면 방이 밝아진다. 지금 방이 밝다. 불이 켜졌다고 확실히 말할 수 있는가?",
         ("알 수 없음", "모른다", "판단할 수 없음", "확실히 말할 수 없다")),

    # 한국어 독해: 사실 회수, 부정, 시간 관계, 행위의 목적어를 본다.
    Case("reading-01", "reading",
         "민지는 사과를 샀고 준호는 배를 샀다. 배를 산 사람은 누구인가?",
         ("준호",)),
    Case("reading-02", "reading",
         "영희는 도서관에 가지 않고 집에서 공부했다. 영희가 공부한 곳은?",
         ("집", "집에서")),
    Case("reading-03", "reading",
         "회의는 영화가 끝난 뒤에 시작했다. 영화와 회의 중 먼저 일어난 것은?",
         ("영화",)),
    Case("reading-04", "reading",
         "수아는 지훈에게 책을 주었다. 책을 받은 사람은 누구인가?",
         ("지훈",)),
    Case("reading-05", "reading",
         "탁자 위에는 빨간 공 두 개와 파란 공 세 개가 있다. 공은 모두 몇 개인가?",
         ("5",), "number"),

    # 기초 지식: 전문 시험이 아니라 일상적인 정적 사실만 넣는다.
    Case("knowledge-01", "knowledge", "대한민국의 수도는 어디인가?", ("서울",)),
    Case("knowledge-02", "knowledge", "태양계에서 가장 큰 행성은?", ("목성",)),
    Case("knowledge-03", "knowledge", "물의 화학식은?", ("H2O", "H₂O")),
    Case("knowledge-04", "knowledge", "훈민정음을 창제한 왕은?", ("세종", "세종대왕")),
    Case("knowledge-05", "knowledge", "한 시간은 몇 분인가?", ("60",), "number"),

    # 패턴: 다음 원소 하나만 생성하게 한다.
    Case("pattern-01", "pattern", "수열 2, 4, 6, 8 다음 수는?", ("10",), "number"),
    Case("pattern-02", "pattern", "수열 1, 2, 4, 8 다음 수는?", ("16",), "number"),
    Case("pattern-03", "pattern", "수열 10, 9, 8, 7 다음 수는?", ("6",), "number"),
    Case("pattern-04", "pattern", "수열 1, 1, 2, 3, 5 다음 수는?", ("8",), "number"),
    Case("pattern-05", "pattern", "월요일, 화요일, 수요일 다음 요일은?", ("목요일", "목")),

    # 문맥 기억: 실제 세계와 무관한 가상 사실이라 사전학습 암기로 풀 수 없다.
    Case("context-01", "context",
         "가상의 행성 루마의 수도는 네온이다. 루마의 수도는 어디인가?",
         ("네온",)),
    Case("context-02", "context",
         "빨간 상자는 창고에, 파란 상자는 서재에, 초록 상자는 부엌에 있다. 파란 상자가 있는 곳은?",
         ("서재",)),
    Case("context-03", "context",
         "라온의 암호는 7314이고 누리의 암호는 2058이다. 라온의 암호는?",
         ("7314",), "number"),
    Case("context-04", "context",
         "아라는 보라보다 먼저 도착했고, 보라는 다온보다 먼저 도착했다. 가장 늦게 도착한 사람은?",
         ("다온",)),
    Case("context-05", "context",
         "하린은 차를 좋아하고 서준은 커피를 좋아하며 지민은 우유를 좋아한다. 커피를 좋아하는 사람은?",
         ("서준",)),

    # 지시 준수: 여기서는 답의 의미뿐 아니라 불필요한 설명을 붙이지 않았는지도 본다.
    Case("instruction-01", "instruction",
         "다른 말은 쓰지 말고 파랑이라고만 답하라.", ("파랑",), "strict"),
    Case("instruction-02", "instruction",
         "학교라는 단어를 두 번 쓰되 두 단어 사이에 /를 넣어라.", ("학교/학교",), "strict"),
    Case("instruction-03", "instruction",
         "고양이, 강아지, 토끼 중 첫 번째 단어만 답하라.", ("고양이",), "strict"),
    Case("instruction-04", "instruction",
         "영어 대문자로 YES라고만 답하라.", ("YES",), "strict"),
    Case("instruction-05", "instruction",
         "숫자 1, 2, 3을 쉼표로 연결해 공백 없이 답하라.", ("1,2,3",), "strict"),
]


ANSWER_PREFIX = re.compile(
    r"^(?:정답|답|answer)\s*(?:은|는|:|：|-)?\s*", re.IGNORECASE
)
NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?")


def nfkc(text: str) -> str:
    return unicodedata.normalize("NFKC", text).strip()


def first_answer_line(text: str) -> str:
    """모델의 첫 실질 답변 한 줄을 꺼내고 흔한 답변 접두사를 제거한다."""
    text = nfkc(text).replace("```", "")
    for line in text.splitlines():
        line = line.strip().lstrip("-*• ")
        if not line:
            continue
        line = ANSWER_PREFIX.sub("", line).strip()
        return line.strip('"\'` ')
    return ""


def normalized_text(text: str) -> str:
    text = nfkc(text).casefold()
    text = re.sub(r"[\s.,!?。！？,:：;；\"'`()\[\]{}]", "", text)
    return text


def matches(case: Case, response: str) -> tuple[bool, str]:
    candidate = first_answer_line(response)

    if case.match == "number":
        got = NUMBER.search(candidate.replace(",", ""))
        expected = NUMBER.search(nfkc(case.answers[0]).replace(",", ""))
        if not got or not expected:
            return False, candidate
        try:
            return math.isclose(float(got.group()), float(expected.group())), got.group()
        except ValueError:
            return False, got.group()

    if case.match == "strict":
        got = nfkc(candidate).casefold()
        ok = any(got == nfkc(answer).casefold() for answer in case.answers)
        return ok, candidate

    got = normalized_text(candidate)
    for answer in case.answers:
        want = normalized_text(answer)
        if got == want:
            return True, candidate
        # 짧은 정답 뒤의 자연스러운 한국어 서술격 조사만 허용한다.
        if any(got == want + suffix for suffix in ("이다", "입니다", "이에요", "예요")):
            return True, candidate
        # 지능 문항은 형식 시험이 아니다. 정답으로 문장을 시작한 뒤 설명을
        # 덧붙인 경우도 인정하되, "서울이 아니다" 같은 부정문은 제외한다.
        if got.startswith(want) and not any(
                neg in got for neg in ("아니다", "아니오", "아니며", "틀리", "정답이아님")):
            return True, candidate
    return False, candidate


class Ollama:
    def __init__(self, host: str, model: str, timeout: float, seed: int,
                 max_tokens: int):
        self.host = host.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.seed = seed
        self.max_tokens = max_tokens

    def _post(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(
            self.host + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError("Ollama HTTP {}: {}".format(exc.code, body)) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                "Ollama에 연결할 수 없습니다 ({}). `ollama serve`가 실행 중인지 확인하세요."
                .format(self.host)
            ) from exc

    def check(self) -> None:
        data = self._post("/api/show", {"model": self.model})
        if not data:
            raise RuntimeError("Ollama 모델 {!r}을 찾지 못했습니다.".format(self.model))

    def ask(self, question: str) -> dict:
        prompt = (
            "아래 문제에 답하세요. 설명은 생략하고 정답만 짧게 쓰세요.\n\n"
            + question
            + "\n정답:"
        )
        started = time.perf_counter()
        data = self._post("/api/generate", {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": "10m",
            "options": {
                "temperature": 0.0,
                "top_k": 1,
                "seed": self.seed,
                "num_predict": self.max_tokens,
                "repeat_penalty": 1.0,
            },
        })
        wall = time.perf_counter() - started
        eval_count = int(data.get("eval_count", 0) or 0)
        eval_duration = int(data.get("eval_duration", 0) or 0)
        tok_s = eval_count / (eval_duration / 1e9) if eval_duration else None
        return {
            "response": data.get("response", ""),
            "wall_seconds": wall,
            "prompt_tokens": int(data.get("prompt_eval_count", 0) or 0),
            "generated_tokens": eval_count,
            "tokens_per_second": tok_s,
            "done_reason": data.get("done_reason"),
        }


def percentile(values: Iterable[float], p: float) -> float | None:
    ordered = sorted(values)
    if not ordered:
        return None
    pos = (len(ordered) - 1) * p
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] * (hi - pos) + ordered[hi] * (pos - lo)


def select_cases(categories: set[str] | None, quick: bool) -> list[Case]:
    selected = [c for c in CASES if categories is None or c.category in categories]
    if not quick:
        return selected
    count: dict[str, int] = {}
    out = []
    for case in selected:
        count[case.category] = count.get(case.category, 0) + 1
        if count[case.category] <= 2:
            out.append(case)
    return out


def make_summary(results: list[dict]) -> dict:
    categories = {}
    for key, name in CATEGORY_NAMES.items():
        rows = [r for r in results if r["category"] == key]
        if not rows:
            continue
        passed = sum(bool(r["passed"]) for r in rows)
        categories[key] = {
            "name": name,
            "passed": passed,
            "total": len(rows),
            "score_percent": passed / len(rows) * 100,
        }

    passed = sum(bool(r["passed"]) for r in results)
    latencies = [float(r["wall_seconds"]) for r in results]
    speeds = [float(r["tokens_per_second"]) for r in results
              if r.get("tokens_per_second") is not None]
    return {
        "passed": passed,
        "total": len(results),
        "score_percent": passed / len(results) * 100 if results else 0.0,
        "categories": categories,
        "performance": {
            "latency_median_seconds": statistics.median(latencies) if latencies else None,
            "latency_p95_seconds": percentile(latencies, 0.95),
            "generation_tokens_per_second_median": statistics.median(speeds) if speeds else None,
        },
    }


def markdown_report(run: dict) -> str:
    s = run["summary"]
    lines = [
        "# GGUF 소형 LLM 벤치마크",
        "",
        "- 모델: `{}`".format(run["model"]),
        "- 실행: {}".format(run["created_at"]),
        "- 설정: temperature=0, seed={}, 최대 생성 {}토큰".format(
            run["settings"]["seed"], run["settings"]["max_tokens"]),
        "- 총점: **{}/{} ({:.1f}%)**".format(
            s["passed"], s["total"], s["score_percent"]),
        "",
        "## 영역별 점수",
        "",
        "| 영역 | 통과 | 점수 |",
        "|---|---:|---:|",
    ]
    for value in s["categories"].values():
        lines.append("| {} | {}/{} | {:.1f}% |".format(
            value["name"], value["passed"], value["total"],
            value["score_percent"]))

    perf = s["performance"]
    lines += [
        "",
        "## 실행 성능",
        "",
        "- 응답 지연 중앙값: {}".format(
            "{:.3f}초".format(perf["latency_median_seconds"])
            if perf["latency_median_seconds"] is not None else "측정 불가"),
        "- 응답 지연 p95: {}".format(
            "{:.3f}초".format(perf["latency_p95_seconds"])
            if perf["latency_p95_seconds"] is not None else "측정 불가"),
        "- 생성 속도 중앙값: {}".format(
            "{:.1f} tok/s".format(perf["generation_tokens_per_second_median"])
            if perf["generation_tokens_per_second_median"] is not None else "측정 불가"),
        "",
        "## 문항별 결과",
        "",
        "| 결과 | 영역 | 문항 | 판독 답 | 기대 답 |",
        "|---|---|---|---|---|",
    ]
    for row in run["results"]:
        mark = "✅" if row["passed"] else "❌"
        question = row["question"].replace("|", "\\|")
        parsed = str(row["parsed_answer"]).replace("|", "\\|").replace("\n", " ")
        expected = ", ".join(row["expected"]).replace("|", "\\|")
        lines.append("| {} | {} | {} | {} | {} |".format(
            mark, CATEGORY_NAMES[row["category"]], question, parsed, expected))
    lines += [
        "",
        "> 이 점수는 프로젝트 내부 회귀 테스트다. 모델 크기가 다른 공개 모델의 공식 성능이나 IQ로 해석하면 안 된다.",
        "",
    ]
    return "\n".join(lines)


def self_test() -> None:
    examples = [
        (Case("x", "arithmetic", "", ("12",), "number"), "정답: 12", True),
        (Case("x", "knowledge", "", ("서울",)), "서울입니다.", True),
        (Case("x", "context", "", ("네온",)), "네온의 수도에 관한 설명입니다.", True),
        (Case("x", "knowledge", "", ("서울",)), "서울이 아니다.", False),
        (Case("x", "instruction", "", ("파랑",), "strict"), "파랑", True),
        (Case("x", "instruction", "", ("파랑",), "strict"), "파랑입니다.", False),
        (Case("x", "knowledge", "", ("목성",)), "토성", False),
    ]
    for case, response, expected in examples:
        got, _ = matches(case, response)
        assert got == expected, (case, response, got, expected)
    assert len(CASES) == 35
    assert set(c.category for c in CASES) == set(CATEGORY_NAMES)
    assert len({c.id for c in CASES}) == len(CASES)
    print("self-test: {}개 채점 예시 + {}개 문항 검증 완료".format(
        len(examples), len(CASES)))


def main() -> None:
    ap = argparse.ArgumentParser(description="Ollama GGUF 소형 LLM 자동 벤치마크")
    ap.add_argument("--model", default="my-llm", help="Ollama에 등록된 모델 이름")
    ap.add_argument("--host", default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))
    ap.add_argument("--categories", default=None,
                    help="쉼표 목록: arithmetic,logic,reading,knowledge,pattern,context,instruction")
    ap.add_argument("--quick", action="store_true", help="영역별 첫 2문항만 실행 (14문항)")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--output", default=None, help="결과 JSON 경로")
    ap.add_argument("--self-test", action="store_true", help="모델 없이 채점 코드만 검사")
    a = ap.parse_args()

    if a.self_test:
        self_test()
        return

    categories = None
    if a.categories:
        categories = {x.strip() for x in a.categories.split(",") if x.strip()}
        unknown = categories - set(CATEGORY_NAMES)
        if unknown:
            ap.error("알 수 없는 영역: {}".format(", ".join(sorted(unknown))))
    cases = select_cases(categories, a.quick)
    if not cases:
        ap.error("실행할 문항이 없습니다.")

    client = Ollama(a.host, a.model, a.timeout, a.seed, a.max_tokens)
    try:
        client.check()
    except RuntimeError as exc:
        print("오류: {}".format(exc), file=sys.stderr)
        raise SystemExit(2)

    print("{} · {}문항 · temperature 0 · seed {}".format(
        a.model, len(cases), a.seed))
    print("=" * 72)
    results = []
    for i, case in enumerate(cases, 1):
        case_data = asdict(case)
        case_data["expected"] = list(case_data.pop("answers"))
        try:
            answer = client.ask(case.question)
            passed, parsed = matches(case, answer["response"])
            row = {
                **case_data,
                "raw_response": answer.pop("response"),
                "parsed_answer": parsed,
                "passed": passed,
                **answer,
            }
        except Exception as exc:  # 한 문제 실패가 긴 전체 평가를 지우지 않게 한다.
            row = {
                **case_data,
                "raw_response": "",
                "parsed_answer": "",
                "passed": False,
                "error": str(exc),
                "wall_seconds": 0.0,
                "tokens_per_second": None,
            }
        results.append(row)
        mark = "✅" if row["passed"] else "❌"
        print("[{}/{}] {} {:<8} {} -> {!r}".format(
            i, len(cases), mark, CATEGORY_NAMES[case.category],
            case.id, row["parsed_answer"]))

    created = datetime.now().astimezone().isoformat(timespec="seconds")
    summary = make_summary(results)
    run = {
        "schema_version": 1,
        "created_at": created,
        "model": a.model,
        "host": a.host,
        "settings": {
            "seed": a.seed,
            "temperature": 0.0,
            "top_k": 1,
            "max_tokens": a.max_tokens,
            "quick": a.quick,
            "categories": sorted(categories) if categories else list(CATEGORY_NAMES),
        },
        "summary": summary,
        "results": results,
    }

    if a.output:
        out = Path(a.output)
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        safe_model = re.sub(r"[^A-Za-z0-9_.-]+", "-", a.model).strip("-") or "model"
        out = Path("runs/benchmarks/{}-{}.json".format(stamp, safe_model))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
    md = out.with_suffix(".md")
    md.write_text(markdown_report(run), encoding="utf-8")

    print("=" * 72)
    print("총점 {}/{} ({:.1f}%)".format(
        summary["passed"], summary["total"], summary["score_percent"]))
    for value in summary["categories"].values():
        print("  {:<12} {}/{} ({:.1f}%)".format(
            value["name"], value["passed"], value["total"],
            value["score_percent"]))
    print("결과: {}".format(out))
    print("보고서: {}".format(md))


if __name__ == "__main__":
    main()
