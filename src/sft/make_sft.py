"""AI Hub 121 RLHF 데이터 -> SFT / DPO 쌍

    .venv/bin/python -u src/sft/make_sft.py

출력:
  data/sft/sft_pairs.jsonl   {source, question, answer}
  data/sft/dpo_pairs.jsonl   {question, chosen, rejected}   (RM의 1위/최하위)

────────────────────────────────────────────────────────────────
원본 구조
────────────────────────────────────────────────────────────────
  SFTlabel.json  10,580건  question + answer
  RMlabel.json   26,408건  question + answer01~05 (각 ranking 1~5)
                           -> ranking 1을 SFT로, (1위, 최하위)를 DPO로

**옛 convert_aihub.py는 answer04까지만 읽었다.** answer05가 통째로 누락됐고,
그래서 DPO의 '최하위' 후보도 틀렸다. 이 스크립트가 그것을 대체한다.

────────────────────────────────────────────────────────────────
거르는 것
────────────────────────────────────────────────────────────────
  1. 답변 20자 미만                       — 내용이 없다
  2. 거절·메타 답변("죄송", "저는 인공지능") — 6M 모델이 배우면 계속 거절한다
  3. **<unk> 비율이 높은 것**              — 아래
  4. 중복 질문

3번이 중요하다. 사전학습 말뭉치(AI Hub 029)에는 **라틴 문자가 아예 없어서**
`bpe_books.json`의 기본 문자 1,364종에 알파벳이 없다. 영문이 든 답변은
전부 <unk>가 되므로, "영문 비중" 같은 어림이 아니라
**실제 토크나이저로 인코딩해 <unk> 비율을 재서** 거른다.

data_category.main 오염(RM 754건)은 **거르지 않는다.**
그 필드를 훈련에 쓰지 않으므로 무해하다. 데이터 신뢰도의 경고 신호일 뿐이다.
"""
import collections
import glob
import json
import os
import re
import statistics
import sys
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from bpe import BPE, UNK                                       # noqa: E402

# run 08부터 bpe_v2 (라틴 52자 + 기호 포함).
# bpe_books(알파벳 0자)로 거르면 영어·콜론·괄호가 든 답변이 전부 탈락해
# 원본 36,988쌍 중 22,955쌍만 남았다. bpe_v2로는 34,228쌍 (+49%).
TOKENIZER = "data/tokenizer/bpe_v2.json"
DST_DIR = "data/sft"
MIN_ANS = 20
MAX_UNK_RATE = 0.01                 # 답변 글자의 1% 초과가 <unk>면 버린다
REFUSAL = re.compile(r'^\s*(죄송|저는 인공지능|저는 AI|답변할 수 없|답변드릴 수 없|'
                     r'이 질문은|해당 질문에 대한 답변은 제공)')


def find_zip():
    z = glob.glob("data/ai hub/121*/**/TL_02.RLHF데이터.zip", recursive=True)
    if not z:
        sys.exit("RLHF zip을 찾을 수 없다")
    return z[0]


def main():
    os.makedirs(DST_DIR, exist_ok=True)
    tok = BPE.load(TOKENIZER)
    known = set(t for t in tok.vocab if len(t) == 1)
    print("토크나이저 {} · 기본 문자 {:,}종".format(TOKENIZER, len(known)))

    def unk_rate(s):
        if not s:
            return 1.0
        return sum(1 for c in s if c not in known) / len(s)

    with zipfile.ZipFile(find_zip()) as z:
        sft = json.loads(z.read('/SFTlabel.json').decode('utf-8-sig'))['data_info']
        rm = json.loads(z.read('/RMlabel.json').decode('utf-8-sig'))['data_info']
    print("원본: SFT {:,} · RM {:,}\n".format(len(sft), len(rm)))

    drop = collections.Counter()
    seen = set()
    pairs, dpo = [], []

    def accept(q, a):
        if not q or not a:
            drop['빈 값'] += 1; return False
        if len(a) < MIN_ANS:
            drop['답변 20자 미만'] += 1; return False
        if REFUSAL.match(a):
            drop['거절·메타'] += 1; return False
        if unk_rate(a) > MAX_UNK_RATE or unk_rate(q) > MAX_UNK_RATE:
            drop['<unk> 과다'] += 1; return False
        # 답변이 질문의 복사본인 것 — AI Hub rm 출처에 1,466쌍(4.3%) 있었다.
        # 질문을 되받아치는 법을 가르치는 셈이라 반향(echo) 답변의 원인이 된다.
        # (답변이 질문으로 '시작'하는 것은 정상적인 한국어 문체이므로 남긴다:
        #  "2022 FIFA 월드컵의 우승 팀은 아르헨티나입니다")
        if a.strip() == q.strip():
            drop['답변=질문'] += 1; return False
        if q in seen:
            drop['중복 질문'] += 1; return False
        seen.add(q)
        return True

    for r in sft:
        q, a = r.get('question', '').strip(), r.get('answer', {}).get('contents', '').strip()
        if accept(q, a):
            pairs.append({"source": "sft", "question": q, "answer": a})

    for r in rm:
        q = r.get('question', '').strip()
        cands = []
        for i in range(1, 6):                        # answer01~05 (옛 코드는 04까지)
            d = r.get('answer{:02d}'.format(i))
            if isinstance(d, dict) and d.get('contents'):
                cands.append((d.get('ranking', 99), d['contents'].strip()))
        if not cands:
            drop['답변 없음'] += 1; continue
        cands.sort(key=lambda x: x[0])
        best = cands[0][1]
        if accept(q, best):
            pairs.append({"source": "rm", "question": q, "answer": best})
            worst = cands[-1][1]
            if len(cands) >= 2 and worst != best and unk_rate(worst) <= MAX_UNK_RATE:
                dpo.append({"question": q, "chosen": best, "rejected": worst})

    with open(os.path.join(DST_DIR, "sft_pairs.jsonl"), "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with open(os.path.join(DST_DIR, "dpo_pairs.jsonl"), "w", encoding="utf-8") as f:
        for p in dpo:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    # ── 보고
    print("{:<20}{:>8}".format("제외 사유", "건수"))
    print("-" * 30)
    for k, v in drop.most_common():
        print("{:<20}{:>8,}".format(k, v))
    print("-" * 30)
    print("{:<20}{:>8,}".format("합계 제외", sum(drop.values())))
    print("\nSFT 쌍 {:,}개 · DPO 쌍 {:,}개".format(len(pairs), len(dpo)))
    src = collections.Counter(p['source'] for p in pairs)
    print("  출처: {}".format(dict(src)))

    # ── 길이 분포 (block_size 결정용)
    print("\n토크나이징 중...", flush=True)
    lens = []
    for p in pairs:
        nq = len(tok.encode(p['question']))
        na = len(tok.encode(p['answer']))
        lens.append((nq, na, nq + na + 3))            # +3 = 특수 토큰 3개
    q, a, t = [x[0] for x in lens], [x[1] for x in lens], [x[2] for x in lens]
    print("{:<10}{:>9}{:>9}{:>9}{:>9}".format("", "중앙값", "평균", "90%", "최대"))
    for nm, v in [("질문", q), ("답변", a), ("합계", t)]:
        s = sorted(v)
        print("{:<10}{:>9,}{:>9,.0f}{:>9,}{:>9,}".format(
            nm, s[len(s) // 2], sum(s) / len(s), s[int(len(s) * .9)], s[-1]))

    print("\nblock_size별 온전히 담기는 비율")
    print("{:>10}{:>9}{:>10}".format("block", "글자", "담기는 쌍"))
    print("-" * 30)
    for bs in [128, 256, 512, 768, 1024]:
        ok = sum(1 for x in t if x <= bs)
        print("{:>10,}{:>8,.0f}자{:>9.1f}%".format(bs, bs * 1.898, ok / len(t) * 100))

    print("\n-> {}/sft_pairs.jsonl  ({:.1f} MB)".format(
        DST_DIR, os.path.getsize(os.path.join(DST_DIR, "sft_pairs.jsonl")) / 1e6))
    print("-> {}/dpo_pairs.jsonl  ({:.1f} MB)".format(
        DST_DIR, os.path.getsize(os.path.join(DST_DIR, "dpo_pairs.jsonl")) / 1e6))
    print("\n=== 샘플 ===")
    for p in pairs[:2]:
        print("Q: {}\nA: {}\n".format(p['question'][:80], p['answer'][:160]))


if __name__ == '__main__':
    main()
