import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'harness' / 'src'))

from decision_laya import LayaBackend, QUESTION_ID


def laya_result(choice='search', probabilities=None):
    return {
        'model': 'laya-rl-agent',
        'answers': {
            QUESTION_ID: {
                'type': 'choice',
                'choice': choice,
                'probabilities': probabilities or {
                    'calc': 0.05,
                    'clock': 0.05,
                    'search': 0.8,
                    'none': 0.1,
                },
                'confidence': 0.7,
                'action': {'act_probability': 0.9},
            },
        },
        'usage': {'input_tokens': 42, 'output_tokens': 0},
    }


class FakeAgent:
    def __init__(self, result=None):
        self.result = result or laya_result()
        self.calls = []

    def predict(self, state, questions):
        self.calls.append((state, questions))
        return self.result


class LayaBackendTests(unittest.TestCase):
    def test_injected_agent_uses_korean_fixed_choice_and_maps_probabilities(self):
        agent = FakeAgent()
        backend = LayaBackend(agent=agent)

        decision = backend(
            '광합성을 설명해줘', search=lambda *_: [], execution={'rag_k': 1})

        self.assertEqual(decision.label, 'search')
        self.assertEqual(dict(decision.scores), {
            'calc': 0.05, 'clock': 0.05, 'search': 0.8, 'none': 0.1})
        self.assertFalse(decision.abstained)
        self.assertFalse(decision.calibrated)
        self.assertEqual(decision.backend, 'laya:injected')
        self.assertIn('보정되지 않음', decision.reason)

        state, questions = agent.calls[0]
        self.assertEqual(state, '광합성을 설명해줘')
        question = questions[QUESTION_ID]
        self.assertEqual(question['type'], 'choice')
        self.assertIn('사용자 요청', question['instructions'])
        self.assertEqual(tuple(question['criteria']), ('calc', 'clock', 'search', 'none'))
        self.assertIn('서술형 수량 문제', question['criteria']['calc'])
        self.assertIn('현재 시각', question['criteria']['clock'])
        self.assertTrue(all(any('\uac00' <= char <= '\ud7a3' for char in description)
                            for description in question['criteria'].values()))

    def test_local_checkpoint_is_validated_then_loaded_lazily_once(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'rl_agent_config.json').write_text('{}', encoding='utf-8')
            (path / 'model.safetensors').touch()
            (path / 'tokenizer').mkdir()
            (path / 'encoder').mkdir()
            loaded = []
            agent = FakeAgent()

            def load(model_path, device=None):
                loaded.append((model_path, device))
                return agent

            backend = LayaBackend(local_checkpoint=path, device='cpu')
            self.assertEqual(loaded, [], '생성 시 모델을 로드하면 안 된다')
            with mock.patch('decision_laya.importlib.import_module',
                            return_value=SimpleNamespace(load=load)) as imported:
                first = backend('지금 몇 시야?')
                second = backend('한국의 수도는?')

            self.assertEqual(first.label, 'search')
            self.assertEqual(second.label, 'search')
            self.assertEqual(loaded, [(str(path.resolve()), 'cpu')])
            imported.assert_called_once_with('laya')
            self.assertEqual(len(agent.calls), 2)

    def test_local_checkpoint_requires_bundled_tokenizer_and_encoder(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'rl_agent_config.json').write_text('{}', encoding='utf-8')
            (path / 'model.safetensors').touch()
            with self.assertRaisesRegex(FileNotFoundError, 'tokenizer/, encoder/'):
                LayaBackend(local_checkpoint=path)

    def test_constructor_requires_exactly_one_source(self):
        with self.assertRaisesRegex(ValueError, '정확히 하나'):
            LayaBackend()
        with self.assertRaisesRegex(ValueError, '정확히 하나'):
            LayaBackend(agent=FakeAgent(), local_checkpoint='unused')
        with self.assertRaisesRegex(TypeError, 'predict'):
            LayaBackend(agent=object())

    def test_rejects_wrong_output_shape_and_incomplete_probabilities(self):
        wrong_type = laya_result()
        wrong_type['answers'][QUESTION_ID]['type'] = 'score'
        with self.assertRaisesRegex(ValueError, 'type은 choice'):
            LayaBackend(agent=FakeAgent(wrong_type))('질문')

        incomplete = laya_result(probabilities={
            'calc': 0.1, 'clock': 0.1, 'search': 0.8})
        with self.assertRaisesRegex(ValueError, '네 canonical 라벨'):
            LayaBackend(agent=FakeAgent(incomplete))('질문')

    def test_rejects_invalid_distribution_and_choice_mismatch(self):
        invalid_sum = laya_result(probabilities={
            'calc': 0.1, 'clock': 0.1, 'search': 0.4, 'none': 0.1})
        with self.assertRaisesRegex(ValueError, '합은 1'):
            LayaBackend(agent=FakeAgent(invalid_sum))('질문')

        mismatch = laya_result(choice='calc')
        with self.assertRaisesRegex(ValueError, '최고점'):
            LayaBackend(agent=FakeAgent(mismatch))('질문')


if __name__ == '__main__':
    unittest.main()
