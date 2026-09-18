"""데스크톱 앱 진입점 — 서버를 안에서 띄우고 네이티브 창(pywebview → WKWebView)에 화면을 넣는다.

    .venv/bin/python harness/app.py           # 개발 중 실행
    harness/build.sh                          # .app → dmg (PyInstaller)

포트는 빈 것을 잡는다. 모델·색인은 앱 밖 (_paths.config). 창을 닫으면 끝.
"""
import os
import socket
import sys

sys.path.insert(0, os.path.join(getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__))), 'src'))
import server                                    # noqa: E402


def main():
    import webview
    s = socket.socket(); s.bind(('127.0.0.1', 0)); port = s.getsockname()[1]; s.close()
    server.start('127.0.0.1', port, background=True)
    webview.create_window('my-llm harness', 'http://127.0.0.1:{}'.format(port), width=1120, height=780,
                          min_size=(720, 480))
    webview.start()


if __name__ == '__main__':
    main()
