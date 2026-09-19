"""터미널 진행 표시줄.

tqdm을 쓰지 않는 이유: 훈련을 백그라운드로 돌리면 stdout이 파일로 가는데,
그때 '\\r'로 덮어쓰는 방식은 로그 파일을 수만 줄로 오염시킨다.
터미널이면 막대, 파일이면 가끔 한 줄 — 이 분기가 필요해서 직접 만든다.

    bar = Progress(total=2500)
    for it in range(2500):
        ...
        bar.update(it, loss=1.234, lr="3.0e-04")
    bar.write("step 500  val 2.10")     # 막대를 지우고 한 줄 출력 후 막대 복원
    bar.close()
"""
import sys
import time


def hms(sec):
    sec = int(max(0, sec))
    h, m, s = sec // 3600, (sec % 3600) // 60, sec % 60
    return "{}:{:02d}:{:02d}".format(h, m, s) if h else "{}:{:02d}".format(m, s)


class Progress:
    def __init__(self, total, width=26, mode="auto", plain_every=100, stream=None, start=0):
        self.total = total
        self.start = start                  # --resume 시작 스텝. ETA는 이번 세션에 실제로 민 스텝으로 계산한다
        self.width = width
        self.stream = stream or sys.stdout
        self.plain_every = plain_every
        self.t0 = time.time()
        self.last_len = 0
        self.it = 0
        if mode == "auto":
            mode = "bar" if self.stream.isatty() else "plain"
        self.mode = mode

    def _line(self, it, fields):
        frac = min(1.0, it / self.total) if self.total else 0.0
        el = time.time() - self.t0
        done = it - self.start              # 재개 전 스텝을 이번 세션 속도에 넣으면 ETA가 엉뚱하게 짧아진다
        eta = (self.total - it) * el / done if done > 0 else 0.0
        extra = "  ".join("{} {}".format(k, v) for k, v in fields.items())
        filled = int(self.width * frac)
        bar = "█" * filled + "·" * (self.width - filled)
        return "{} {:5.1f}%  {}/{}  {}  {}<{}".format(
            bar, frac * 100, it, self.total, extra, hms(el), hms(eta))

    def update(self, it, **fields):
        self.it = it
        if self.mode == "off":
            return
        if self.mode == "plain":
            if it % self.plain_every == 0:
                self.stream.write("  " + self._line(it, fields) + "\n")
                self.stream.flush()
            return
        s = "  " + self._line(it, fields)
        pad = max(0, self.last_len - len(s))
        self.stream.write("\r" + s + " " * pad)
        self.stream.flush()
        self.last_len = len(s)

    def write(self, text):
        """막대를 지우고 한 줄을 출력한다. 막대는 다음 update()에서 다시 그려진다."""
        if self.mode == "bar":
            self.stream.write("\r" + " " * self.last_len + "\r")
            self.last_len = 0
        self.stream.write(text + "\n")
        self.stream.flush()

    def close(self):
        if self.mode == "bar" and self.last_len:
            self.stream.write("\n")
            self.stream.flush()
            self.last_len = 0
