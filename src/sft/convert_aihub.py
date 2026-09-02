"""AI Hub RLHF 데이터 → SFT / DPO 학습 형식 변환.

「한국어 성능이 개선된 초거대AI 언어모델 개발 및 데이터」의
SFT·RM·PPO 데이터를 표준 학습 형식으로 바꾼다.

    .venv/bin/python src/sft/convert_aihub.py --src data/sample

입력 구조 (AI Hub 원본):
    01.원천데이터/02.RLHF데이터/{SFTdata,RMdata,PPOdata}.json
    02.라벨링데이터/02.RLHF데이터/{SFTlabel,RMlabel}.json

출력:
    data/sft/aihub_sft.jsonl   {question, answer, style, domain}
    data/sft/aihub_dpo.jsonl   {prompt, chosen, rejected, style, domain}
    data/sft/aihub_questions.jsonl  (PPO 질문 — 내 모델에 던질 프롬프트 풀)

핵심: RM 라벨은 answer01/answer02에 ranking 1|2가 붙어 있다.
      ranking 1 → chosen, ranking 2 → rejected. DPO 형식에 그대로 대응된다.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "sft"


def load(path: Path):
    if not path.exists():
        print(f"  [건너뜀] 없음: {path}")
        return []
    return json.load(open(path, encoding="utf-8")).get("data_info", [])


def meta(rec: dict) -> dict:
    cat = rec.get("data_category") or {}
    return {"style": cat.get("main", ""), "domain": cat.get("middle", "")}


def write_jsonl(path: Path, rows: list[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/sample", help="AI Hub 데이터 루트")
    ap.add_argument("--style", default=None,
                    help="문체 필터: 구어체 | 문어체 (미지정 시 전부)")
    args = ap.parse_args()

    src = ROOT / args.src
    raw = src / "01.원천데이터" / "02.RLHF데이터"
    lab = src / "02.라벨링데이터" / "02.RLHF데이터"

    # ── SFT: 라벨 파일에 question + answer가 함께 있다 (원천은 question만)
    sft_rows = []
    for rec in load(lab / "SFTlabel.json"):
        ans = (rec.get("answer") or {}).get("contents", "").strip()
        q = rec.get("question", "").strip()
        if not (q and ans):
            continue
        m = meta(rec)
        if args.style and m["style"] != args.style:
            continue
        sft_rows.append({"question": q, "answer": ans, **m,
                         "source": "aihub", "data_id": rec.get("data_id")})

    # ── DPO: ranking 1 = chosen, 2 = rejected
    dpo_rows, skipped = [], 0
    for rec in load(lab / "RMlabel.json"):
        q = rec.get("question", "").strip()
        cands = []
        for key in ("answer01", "answer02", "answer03", "answer04"):
            a = rec.get(key)
            if isinstance(a, dict) and a.get("contents") and a.get("ranking") is not None:
                cands.append((a["ranking"], a["contents"].strip()))
        if not q or len(cands) < 2:
            skipped += 1
            continue
        cands.sort(key=lambda x: x[0])          # ranking 오름차순 = 선호 순
        m = meta(rec)
        if args.style and m["style"] != args.style:
            continue
        dpo_rows.append({"prompt": q, "chosen": cands[0][1], "rejected": cands[-1][1],
                         **m, "source": "aihub", "data_id": rec.get("data_id")})

    # ── PPO 질문 풀 (답변 없음 — 내 모델에 던질 프롬프트로 쓴다)
    q_rows = []
    for rec in load(raw / "PPOdata.json"):
        q = rec.get("question", "").strip()
        if q:
            q_rows.append({"question": q, **meta(rec), "source": "aihub-ppo"})

    n1 = write_jsonl(OUT_DIR / "aihub_sft.jsonl", sft_rows)
    n2 = write_jsonl(OUT_DIR / "aihub_dpo.jsonl", dpo_rows)
    n3 = write_jsonl(OUT_DIR / "aihub_questions.jsonl", q_rows)

    print(f"\nSFT  {n1:>7,}쌍  -> data/sft/aihub_sft.jsonl")
    print(f"DPO  {n2:>7,}쌍  -> data/sft/aihub_dpo.jsonl" +
          (f"  (순위 결측 {skipped}건 제외)" if skipped else ""))
    print(f"질문 {n3:>7,}개  -> data/sft/aihub_questions.jsonl")

    # 문체 분포 — 데이터 단에서 문체를 통제할 수 있는지 확인용
    from collections import Counter
    for name, rows in [("SFT", sft_rows), ("DPO", dpo_rows), ("질문", q_rows)]:
        if rows:
            c = Counter(r["style"] for r in rows)
            print(f"  {name} 문체 분포: {dict(c)}")


if __name__ == "__main__":
    main()
