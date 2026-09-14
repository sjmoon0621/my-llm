"""RAG 오라클 테스트 — 지문을 주면 거기서 답을 읽어오는가

    .venv/bin/python src/test_rag_oracle.py --model sj-0.6.1simf

────────────────────────────────────────────────────────────────
왜 지어낸 사실인가
────────────────────────────────────────────────────────────────
notes/17의 오라클 테스트(진단 3)는 facts_eval의 사실을 썼는데, 그건 이미
facts_train으로 모델에 새겨져 있어서 "지문 없이도 0.40"으로 시작했다.
지문이 보태 줄 여지가 없으니 증거가 약했다.

여기서는 **세상에 없는 사실**을 쓴다. 카렌티아 공화국, 오르비스 7호 탐사선 —
어느 코퍼스에도 없다. 모델이 맞히면 지문에서 읽었다는 것 말고는 설명이 없다.

────────────────────────────────────────────────────────────────
세 조건 · 두 단계
────────────────────────────────────────────────────────────────
  A  질문만                      → 못 맞혀야 정상 (모르는 사실)
  B  정답이 든 지문 + 질문        → 맞히면 RAG가 된다
  C  무관한 지문 + 질문           → B와 같이 오르면 지문이 아니라 형식 효과다

  1단계  지문 = 사실 한 문장 (짧음, 거리 ~30토큰)
  2단계  같은 문장을 위키 400토큰 속에 파묻음 (거리 ~400)
         run22 복사 테스트에서 거리 512까지 확인됐지만, 그건 그대로 베끼기였다.
         "읽고 답하기"가 그 거리에서도 되는지는 여기서 본다.

지문은 사용자 턴 안에 넣는다. SFT가 <|user|>q<|assistant|>a 만 배웠으니
지문을 넣을 자리는 질문 앞뿐이다. 형식은 훈련에 없던 것이라 결과가 나쁘면
"문맥을 못 쓴다"와 "형식을 모른다"가 갈리지 않는데, 그 분리는 1단계 B와 C의
차이로 본다 — 형식 효과라면 C도 같이 오른다.
"""
import argparse
import json
import random
import re
import urllib.request

FACTS = [
    ("카렌티아 공화국의 수도는 벨모라이다.",            "카렌티아 공화국의 수도는 어디야?",      ["벨모라"]),
    ("오르비스 7호 탐사선은 2041년에 발사되었다.",       "오르비스 7호 탐사선은 몇 년에 발사됐어?", ["2041"]),
    ("루멘 강의 길이는 1280킬로미터이다.",              "루멘 강의 길이는 얼마야?",              ["1280", "1,280"]),
    ("제노 광물은 섭씨 412도에서 녹는다.",              "제노 광물의 녹는점은 몇 도야?",          ["412"]),
    ("타르시스 대학은 1897년에 설립되었다.",            "타르시스 대학은 언제 설립됐어?",         ["1897"]),
    ("벨렌 산의 높이는 3215미터이다.",                 "벨렌 산의 높이는?",                    ["3215", "3,215"]),
    ("노바리스 회사의 창립자는 이도현이다.",            "노바리스 회사를 만든 사람은 누구야?",     ["이도현"]),
    ("키르케 섬의 인구는 약 4만 명이다.",               "키르케 섬에는 사람이 얼마나 살아?",       ["4만", "40000", "40,000"]),
    ("아젤리아 언어에는 모음이 여섯 개 있다.",           "아젤리아 언어의 모음은 몇 개야?",         ["여섯", "6"]),
    ("판테온 다리는 1962년에 완공되었다.",              "판테온 다리는 언제 완공됐어?",           ["1962"]),
    ("세레스 호수의 최대 수심은 87미터이다.",            "세레스 호수는 얼마나 깊어?",            ["87"]),
    ("미라주 열차는 시속 340킬로미터로 달린다.",         "미라주 열차의 속도는?",                ["340"]),
    ("라니아 왕국의 마지막 왕은 테오도르 4세이다.",       "라니아 왕국의 마지막 왕은 누구야?",       ["테오도르"]),
    ("코럴 은하는 지구에서 2억 광년 떨어져 있다.",        "코럴 은하까지의 거리는?",              ["2억"]),
    ("하벨 협곡의 폭은 640미터이다.",                  "하벨 협곡의 폭은 얼마야?",              ["640"]),
    ("솔라리스 발전소는 1975년에 가동을 시작했다.",       "솔라리스 발전소는 언제부터 가동됐어?",    ["1975"]),
    ("네뷸라 항공의 본사는 파로스 시에 있다.",           "네뷸라 항공 본사는 어디에 있어?",        ["파로스"]),
    ("오리온 운하의 길이는 58킬로미터이다.",             "오리온 운하는 얼마나 길어?",            ["58"]),
    ("베르디 극장은 1200석 규모이다.",                 "베르디 극장의 좌석 수는?",              ["1200", "1,200"]),
    ("칼립소 화산은 1848년에 마지막으로 분화했다.",       "칼립소 화산이 마지막으로 분화한 해는?",   ["1848"]),
]


def ask(host, model, prompt, npred=60, rep=1.0):
    body = json.dumps({"model": model, "stream": False,
                       "messages": [{"role": "user", "content": prompt}],
                       "options": {"num_predict": npred, "temperature": 0.0,
                                   "repeat_penalty": rep}}).encode()
    rq = urllib.request.Request(host + "/api/chat", body,
                                {"Content-Type": "application/json"})
    with urllib.request.urlopen(rq, timeout=180) as r:
        return json.load(r)['message']['content']


def hit(ans, keys):
    a = ans.replace(',', '')
    return any(k.replace(',', '') in a for k in keys)


def filler(n_chars, rng):
    """위키 문단으로 400토큰쯤 되는 배경 지문을 만든다."""
    docs = []
    for l in open('data/cleaned/wiki_v2/wiki.jsonl', encoding='utf-8'):
        d = json.loads(l)
        if d.get('lang') == 'ko' and 2000 < d['n_chars'] < 20000:
            docs.append(d['text'])
        if len(docs) >= 300:
            break
    t = rng.choice(docs)
    s = rng.randint(0, max(0, len(t) - n_chars))
    return t[s:s + n_chars].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--host', default='http://localhost:11434')
    ap.add_argument('--filler-chars', type=int, default=800,
                    help='2단계 배경 지문 글자수 (800자 ≈ 400토큰)')
    ap.add_argument('--show', type=int, default=4)
    ap.add_argument('--rep', type=float, default=1.0,
                    help='repeat_penalty. 배포 Modelfile은 1.2 — 정답 찾은 뒤 루프에 빠지는 실패를 걷어낸다')
    a = ap.parse_args()
    rng = random.Random(7)

    def run(stage, make_prompt):
        A = B = C = 0; ex = []
        for i, (fact, q, keys) in enumerate(FACTS):
            other = FACTS[(i + 7) % len(FACTS)][0]
            ra = ask(a.host, a.model, q, rep=a.rep)
            rb = ask(a.host, a.model, make_prompt(fact, q), rep=a.rep)
            rc = ask(a.host, a.model, make_prompt(other, q), rep=a.rep)
            A += hit(ra, keys); B += hit(rb, keys); C += hit(rc, keys)
            if len(ex) < a.show:
                ex.append((q, keys[0], ra, rb))
        n = len(FACTS)
        print("\n{}".format(stage))
        print("  A 질문만            {:>2}/{}  ({:.0f}%)".format(A, n, A / n * 100))
        print("  B 정답 지문 + 질문   {:>2}/{}  ({:.0f}%)".format(B, n, B / n * 100))
        print("  C 무관 지문 + 질문   {:>2}/{}  ({:.0f}%)".format(C, n, C / n * 100))
        gap = B - C
        print("  → B−C = {:+}  {}".format(gap,
              "✅ 지문 내용을 읽는다" if gap >= n * 0.4 else
              ("△ 약하게 읽는다" if gap >= n * 0.15 else "❌ 못 읽는다")))
        for q, k, ra, rb in ex:
            print("    Q: {}   (정답 {})".format(q, k))
            print("      A: {}".format(ra[:70].replace('\n', ' ')))
            print("      B: {}".format(rb[:70].replace('\n', ' ')))

    run("=== 1단계 · 짧은 지문 (사실 한 문장) ===",
        lambda fact, q: "{}\n\n{}".format(fact, q))

    run("=== 2단계 · 긴 지문 (사실을 위키 {}자 속에 파묻음) ===".format(a.filler_chars),
        lambda fact, q: "{}\n{}\n{}\n\n{}".format(
            filler(a.filler_chars // 2, rng), fact, filler(a.filler_chars // 2, rng), q))


if __name__ == '__main__':
    main()
