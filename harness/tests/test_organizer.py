import datetime
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from loop import Session                         # noqa: E402
from organizer import Organizer, parse_when      # noqa: E402
from test_harness import ScriptedLM              # noqa: E402

NOW = datetime.datetime(2026, 11, 25, 10, 0)     # 수요일


class OrganizerTest(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.org = Organizer(os.path.join(d.name, 'x.sqlite3'), now=lambda: NOW)

    def test_when(self):
        for text, want in (('내일 오후 3시', (2026, 11, 26, 15, 0)), ('다음 주 화요일 오전 9시 반', (2026, 12, 1, 9, 30)),
                           ('3일 뒤 오후 12시', (2026, 11, 28, 12, 0)), ('1월 2일 오전 10시', (2027, 1, 2, 10, 0)),
                           ('오늘 15시', (2026, 11, 25, 15, 0)), ('내일 밤 12시', (2026, 11, 26, 0, 0)),
                           ('내일 정오', (2026, 11, 26, 12, 0)), ('내일 자정', (2026, 11, 26, 0, 0)),
                           ('2026-12-01 오후 3시', (2026, 12, 1, 15, 0))):
            self.assertEqual(parse_when(text, NOW), datetime.datetime(*want), text)
        for text in ('그때쯤', '내일', '13월 1일 오후 3시', '2월 30일 오전 9시', '오늘 오후 25시'):
            self.assertIsNone(parse_when(text, NOW), text)

    def test_schedule_roundtrip(self):
        self.assertEqual(self.org('schedule', 'add 내일 오후 3시 | 회의'), '추가함 #1 2026-11-26 (목) 15:00 회의')
        self.assertEqual(self.org('schedule', 'list 이번 주'), '#1 11-26 (목) 15:00 회의')
        self.assertEqual(self.org('schedule', 'list 다음 주'), '일정 없음')
        self.assertEqual(self.org('schedule', 'done #1'), '완료 #1 회의')
        self.assertEqual(self.org('schedule', 'list 내일'), '일정 없음')
        self.assertEqual(self.org('schedule', 'add 언젠가 | 청소'), '날짜를 모르겠음: 언젠가')

    def test_memo_and_bad_action(self):
        self.assertEqual(self.org('memo', 'add 우유 사기'), '저장함 #1 우유 사기')
        self.assertEqual(self.org('memo', 'find 우유'), '#1 우유 사기 (11-25)')
        self.assertEqual(self.org('memo', 'find 100%'), '메모 없음')
        with self.assertRaises(ValueError):
            self.org('memo', 'delete 1')

    def test_result_capped_at_300_chars(self):
        for i in range(5):
            out = self.org('memo', 'add ' + ('가' * 120) + str(i))
            self.assertLessEqual(len(out), 300)
        listed = self.org('memo', 'list')
        self.assertLessEqual(len(listed), 300)
        self.assertTrue(listed.endswith('…'))

    def test_ui_crud_for_memos_and_events(self):
        self.org('memo', 'add 첫 메모')
        self.org('schedule', 'add 내일 오후 3시 | 회의')
        memos = self.org.list_memos()
        events = self.org.list_events()
        self.assertEqual(len(memos), 1)
        self.assertEqual(len(events), 1)
        self.assertFalse(events[0]['done'])
        self.assertTrue(self.org.set_event_done(events[0]['id'], True))
        self.assertTrue(self.org.list_events()[0]['done'])
        self.assertTrue(self.org.delete_event(events[0]['id']))
        self.assertEqual(self.org.list_events(), [])
        self.assertTrue(self.org.delete_memo(memos[0]['id']))
        self.assertEqual(self.org.list_memos(), [])


class SearchAssistTest(unittest.TestCase):
    def run_turn(self, msg, score, first):
        lm = ScriptedLM('auto', [(first, None if first else 1003), ([], 1003), ([ord('답')], 1003)], block=256)
        sess = Session(lm, lambda q, k=1: [('제목', '본문', score)])
        sess.gen['n'] = 40
        return [e for e in sess.step(msg) if e[0] == 'tool'][0]

    def test_assist_only_when_question_and_score(self):
        self.assertEqual(self.run_turn('경복궁은 누가 지었어?', 40, [ord('답')])[1], 'search')
        self.assertIsNone(self.run_turn('경복궁은 누가 지었어?', 10, [ord('답')])[1])
        self.assertIsNone(self.run_turn('요즘 너무 피곤해', 40, [ord('답')])[1])


if __name__ == '__main__':
    unittest.main()
