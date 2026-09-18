"""하네스 코드가 리포의 src/(model_v2, bpe)를 가져다 쓰기 위한 경로 설정.

하네스는 harness/ 아래에 격리하되, 모델·토크나이저 코드는 복사하지 않고 원본을 import한다
(한 군데만 고치면 되도록). 각 모듈 첫 줄에 `import _paths`.
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))   # my-llm/
SRC = os.path.join(ROOT, 'src')
HDATA = os.path.join(ROOT, 'harness', 'data')
if SRC not in sys.path:
    sys.path.insert(0, SRC)
