import importlib.util
import os
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('harness_app', ROOT / 'harness' / 'app.py')
APP = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(APP)


class BridgeTests(unittest.TestCase):
    def test_native_export_uses_save_dialog_and_utf8(self):
        with tempfile.TemporaryDirectory() as directory:
            target = os.path.join(directory, 'saved.md')

            class Window:
                def create_file_dialog(self, *args, **kwargs):
                    self.kwargs = kwargs
                    return (target,)

            bridge = APP.Bridge()
            bridge.window = Window()
            self.assertEqual(bridge.save_export('../unsafe.md', '한글 대화\n'), target)
            self.assertEqual(Path(target).read_text(encoding='utf-8'), '한글 대화\n')
            self.assertEqual(bridge.window.kwargs['save_filename'], 'unsafe.md')

    def test_native_export_cancel_writes_nothing(self):
        class Window:
            def create_file_dialog(self, *args, **kwargs):
                return None

        bridge = APP.Bridge()
        bridge.window = Window()
        self.assertIsNone(bridge.save_export('conversation.md', '내용'))


if __name__ == '__main__':
    unittest.main()
