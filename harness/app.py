"""데스크톱 앱 진입점 — 서버를 안에서 띄우고 네이티브 창(pywebview → WKWebView)에 화면을 넣는다.

    .venv/bin/python harness/app.py           # 개발 중 실행
    harness/build.sh                          # .app → dmg (PyInstaller)

서버가 port 0에 직접 bind해 실제 포트를 얻는다. 모델·색인·SQLite DB는 앱 밖에 둔다.
"""
import os
import sys

sys.path.insert(0, os.path.join(getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__))), 'src'))
import server                                    # noqa: E402


class Bridge:
    def __init__(self):
        self.window = None

    def pick_model_folder(self):
        """네이티브 폴더 선택. 일반 브라우저에서는 UI의 경로 입력을 쓴다."""
        import webview
        if self.window is None:
            return None
        picked = self.window.create_file_dialog(webview.FileDialog.FOLDER, allow_multiple=False)
        if not picked:
            return None
        return picked[0] if isinstance(picked, (list, tuple)) else str(picked)

    def save_export(self, filename, content):
        """대화 내보내기를 네이티브 저장 대화상자로 기록한다."""
        import webview
        if self.window is None:
            return None
        filename = os.path.basename(str(filename or 'conversation.md'))
        content = str(content)
        if len(content.encode('utf-8')) > 32 * 1024 * 1024:
            raise ValueError('내보낼 대화가 너무 크다')
        picked = self.window.create_file_dialog(
            webview.FileDialog.SAVE, allow_multiple=False, save_filename=filename)
        if not picked:
            return None
        path = picked[0] if isinstance(picked, (list, tuple)) else str(picked)
        with open(path, 'w', encoding='utf-8', newline='') as f:
            f.write(content)
        return path


def main():
    import webview
    srv = server.start('127.0.0.1', 0, background=True)
    port = srv.server_address[1]
    bridge = Bridge()
    bridge.window = webview.create_window(
        'my-llm harness', 'http://127.0.0.1:{}'.format(port), js_api=bridge,
        width=1120, height=780, min_size=(720, 480), background_color='#0f1011')
    try:
        # private_mode 여부와 무관하게 앱 상태는 SQLite에 저장된다.
        webview.start(private_mode=True)
    finally:
        server.stop(srv)


if __name__ == '__main__':
    main()
