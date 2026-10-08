import contextlib
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'harness' / 'src'))

import decisions
import eval_decisions
from decisions import (
    LABELS,
    Decision,
    DecisionConfig,
    DecisionRouter,
    HFSequenceClassifier,
    RuleBackend,
    build_router,
    validate_id2label,
)


def scores(label, top=0.7):
    rest = (1.0 - top) / 3.0
    return {name: top if name == label else rest for name in LABELS}


class FixedBackend:
    name = 'fixed'

    def __init__(self, decision):
        self.decision = decision
        self.call = None

    def __call__(self, text, *, search=None, execution=None):
        self.call = (text, search, execution)
        return self.decision


class DecisionContractTests(unittest.TestCase):
    def test_decision_validates_four_unit_scores_and_returns_json_safe_copy(self):
        decision = Decision('calc', scores('calc'), False, 'test')
        as_dict = decision.to_dict()
        as_dict['scores']['calc'] = 0.0
        self.assertEqual(decision.scores['calc'], 0.7)
        with self.assertRaises(TypeError):
            decision.scores['calc'] = 0.1
        with self.assertRaises(ValueError):
            Decision('calc', {'calc': 1.0}, False, 'test')
        with self.assertRaises(ValueError):
            Decision('calc', {**scores('calc'), 'calc': float('nan')}, False, 'test')
        with self.assertRaises(ValueError):
            Decision('calc', scores('search'), False, 'test')
        with self.assertRaises(ValueError):
            Decision('calc', scores('calc'), True, 'test->rule', fallback=True)

    def test_thresholds_only_apply_when_explicit_and_keywords_are_forwarded(self):
        raw = Decision('search', scores('search', 0.4), False, 'fixed')
        backend = FixedBackend(raw)
        marker = lambda *_: []
        execution = {'rag_min': 25.0}
        self.assertIs(DecisionRouter(backend)('질문', search=marker, execution=execution), raw)
        self.assertEqual(backend.call, ('질문', marker, execution))

        rejected = DecisionRouter(
            backend, DecisionConfig(min_confidence=0.5, fallback='abstain'))('질문')
        self.assertTrue(rejected.abstained)
        self.assertEqual(dict(rejected.scores), dict(raw.scores))
        self.assertIn('min_confidence', rejected.reason)

    def test_rule_fallback_retains_source_scores_and_calibration(self):
        raw = Decision(
            'search', scores('search', 0.8), True, 'model', calibrated=True,
            reason='model abstained',
        )
        final = DecisionRouter(FixedBackend(raw))('지금 몇 시야?')
        self.assertEqual(final.label, 'clock')
        self.assertEqual(dict(final.scores), dict(raw.scores))
        self.assertFalse(final.abstained)
        self.assertTrue(final.fallback)
        self.assertTrue(final.calibrated)
        self.assertEqual(final.backend, 'model->rule')
        self.assertIn('model abstained', final.reason)
        self.assertIn('tools.route', final.reason)

    def test_rule_backend_preserves_routes_and_bm25_default_25(self):
        backend = RuleBackend()
        self.assertEqual(backend('(2+3)*4 계산해줘').label, 'calc')
        self.assertEqual(backend('지금 몇 시야?').label, 'clock')
        self.assertEqual(backend('광합성을 설명해줘').label, 'search')
        self.assertEqual(backend('안녕').label, 'none')

        calls = []

        def search(text, k):
            calls.append((text, k))
            return [('제목', '본문', 24.999)]

        low = backend('광합성을 설명해줘', search=search)
        self.assertEqual(low.label, 'none')
        self.assertEqual(calls, [('광합성을 설명해줘', 1)])
        high = backend(
            '광합성을 설명해줘', search=search,
            execution={'rag_k': 3, 'rag_min': 24.0},
        )
        self.assertEqual(high.label, 'search')
        self.assertEqual(calls[-1], ('광합성을 설명해줘', 3))

    def test_rule_backend_does_not_interpret_disabled_tools(self):
        # Tool enablement is deliberately a Session execution concern.
        got = RuleBackend()('(2+3)*4 계산해줘', execution={'tools': {'calc': False}})
        self.assertEqual(got.label, 'calc')

    def test_config_rejects_implicit_or_invalid_values(self):
        self.assertIsNone(DecisionConfig().min_confidence)
        self.assertIsNone(DecisionConfig().min_margin)
        for kwargs in ({'min_confidence': True}, {'min_margin': -0.1}, {'fallback': 'guess'}):
            with self.assertRaises((TypeError, ValueError)):
                DecisionConfig(**kwargs)


class HFSequenceClassifierTests(unittest.TestCase):
    def test_validate_id2label_requires_exact_canonical_bijection(self):
        valid = types.SimpleNamespace(
            num_labels=4,
            id2label={'0': 'none', '1': 'search', '2': 'calc', '3': 'clock'},
            label2id={'none': 0, 'search': 1, 'calc': 2, 'clock': 3},
        )
        self.assertEqual(validate_id2label(valid)[2], 'calc')
        bad = types.SimpleNamespace(
            num_labels=4,
            id2label={0: 'LABEL_0', 1: 'LABEL_1', 2: 'LABEL_2', 3: 'LABEL_3'},
        )
        with self.assertRaisesRegex(ValueError, 'canonical'):
            validate_id2label(bad)

    def test_missing_local_checkpoint_fails_before_optional_import(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, 'config.json'):
                HFSequenceClassifier(directory)

    def _fake_modules(self, loading_info=None):
        calls = {}
        config = types.SimpleNamespace(
            num_labels=4,
            id2label={0: 'calc', 1: 'clock', 2: 'search', 3: 'none'},
            label2id={'calc': 0, 'clock': 1, 'search': 2, 'none': 3},
        )

        class Value:
            def __init__(self, values):
                self.values = values

            def float(self):
                return self

            def detach(self):
                return self

            def cpu(self):
                return self

            def tolist(self):
                return self.values

        class Logits:
            ndim = 2
            shape = (1, 4)

            def __getitem__(self, index):
                self.index = index
                return Value([0.1, 0.2, 0.6, 0.1])

        class Encoded:
            def to(self, device):
                calls.setdefault('tensor_devices', []).append(device)
                return self

        class Tokenizer:
            def __call__(self, text, **kwargs):
                calls['tokenize'] = (text, kwargs)
                return {'input_ids': Encoded()}

        class Model:
            def eval(self):
                calls['eval'] = True

            def to(self, device):
                calls['model_device'] = device

            def __call__(self, **kwargs):
                calls['model_input'] = kwargs
                return types.SimpleNamespace(logits=Logits())

        class AutoConfig:
            @staticmethod
            def from_pretrained(path, **kwargs):
                calls['config'] = (path, kwargs)
                return config

        class AutoTokenizer:
            @staticmethod
            def from_pretrained(path, **kwargs):
                calls['tokenizer'] = (path, kwargs)
                return Tokenizer()

        class AutoModel:
            @staticmethod
            def from_pretrained(path, **kwargs):
                calls['model'] = (path, kwargs)
                info = loading_info if loading_info is not None else {
                    'missing_keys': [], 'mismatched_keys': [], 'error_msgs': []}
                return Model(), info

        transformers = types.ModuleType('transformers')
        transformers.AutoConfig = AutoConfig
        transformers.AutoTokenizer = AutoTokenizer
        transformers.AutoModelForSequenceClassification = AutoModel
        torch = types.ModuleType('torch')
        torch.inference_mode = contextlib.nullcontext
        torch.softmax = lambda value, dim: value
        return {'torch': torch, 'transformers': transformers}, calls

    def test_hf_is_local_only_no_remote_code_and_scores_are_uncalibrated(self):
        modules, calls = self._fake_modules()
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, 'config.json').write_text('{}', encoding='utf-8')
            Path(directory, 'model.safetensors').touch()
            with mock.patch.dict(sys.modules, modules):
                backend = HFSequenceClassifier(directory, device='cpu', max_length=32)
                decision = backend('누가 만들었어?')

        for key in ('config', 'tokenizer'):
            self.assertEqual(calls[key][1]['local_files_only'], True)
            self.assertEqual(calls[key][1]['trust_remote_code'], False)
        model_options = calls['model'][1]
        self.assertEqual(model_options['local_files_only'], True)
        self.assertEqual(model_options['trust_remote_code'], False)
        self.assertEqual(model_options['output_loading_info'], True)
        self.assertEqual(decision.label, 'search')
        self.assertFalse(decision.calibrated)
        self.assertEqual(calls['tokenize'][1]['max_length'], 32)

    def test_hf_rejects_randomly_initialized_missing_head(self):
        modules, _ = self._fake_modules({
            'missing_keys': ['classifier.weight', 'classifier.bias'],
            'mismatched_keys': [],
            'error_msgs': [],
        })
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, 'config.json').write_text('{}', encoding='utf-8')
            Path(directory, 'pytorch_model.bin').touch()
            with mock.patch.dict(sys.modules, modules):
                with self.assertRaisesRegex(RuntimeError, '임의 초기화 금지'):
                    HFSequenceClassifier(directory)


class FactoryAndEvaluationTests(unittest.TestCase):
    def test_factory_is_optional_and_rejects_unknown_settings(self):
        self.assertIsNone(build_router({}))
        router = build_router({'classifier': {'backend': 'rule'}})
        self.assertIsInstance(router.backend, RuleBackend)
        with self.assertRaisesRegex(ValueError, '알 수 없는'):
            build_router({'classifier': {'backend': 'rule', 'threshold': 0.5}})

    def test_factory_constructs_laya_from_injected_agent_without_importing_package(self):
        class Agent:
            def predict(self, text, questions):
                return {
                    'answers': {'tool_route': {
                        'type': 'choice', 'choice': 'none',
                        'probabilities': {
                            'calc': 0.1, 'clock': 0.1, 'search': 0.1, 'none': 0.7},
                    }},
                }

        import decision_laya
        with mock.patch.object(decision_laya.importlib, 'import_module') as load_package:
            router = build_router({'classifier': {'backend': 'laya', 'laya_agent': Agent()}})
            self.assertEqual(router('안녕').label, 'none')
        load_package.assert_not_called()

    def test_gold_loader_and_metrics_include_abstain_confusion_and_latency(self):
        rows = [
            {'text': 'a', 'label': 'calc'},
            {'text': 'b', 'label': 'clock'},
            {'text': 'c', 'label': 'search'},
            {'text': 'd', 'label': 'none'},
        ]
        outputs = iter([
            Decision('calc', scores('calc'), False, 'fake'),  # warm-up
            Decision('calc', scores('calc'), False, 'fake'),
            Decision('clock', scores('clock'), True, 'fake'),
            Decision('none', scores('none'), False, 'fake'),
            Decision('none', scores('search'), False, 'fake->rule', fallback=True),
        ])
        metrics = eval_decisions.evaluate(rows, lambda text: next(outputs))
        self.assertEqual(metrics['count'], 4)
        self.assertEqual(metrics['accuracy'], 0.5)
        self.assertAlmostEqual(metrics['macro_f1'], 5 / 12)
        self.assertEqual(metrics['final_abstain_count'], 1)
        self.assertEqual(metrics['abstain_count'], 1)
        self.assertEqual(metrics['fallback_count'], 1)
        self.assertEqual(metrics['underlying_rejection_count'], 2)
        self.assertEqual(metrics['confusion']['clock']['abstain'], 1)
        self.assertEqual(metrics['confusion']['search']['none'], 1)
        self.assertGreaterEqual(metrics['latency_ms']['max'], 0.0)
        self.assertGreaterEqual(metrics['latency_ms']['warmup'], 0.0)
        self.assertEqual(metrics['scope'], 'intent-only; no BM25/availability gating')

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, 'gold.jsonl')
            path.write_text('\n'.join(json.dumps(row) for row in rows), encoding='utf-8')
            self.assertEqual(eval_decisions.load_gold(path), rows)

    def test_korean_smoke_fixture_runs_through_cli_but_is_not_a_benchmark_claim(self):
        fixture = ROOT / 'harness' / 'tests' / 'fixtures' / 'decision_smoke_ko.jsonl'
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            self.assertEqual(eval_decisions.main([str(fixture), '--backend', 'rule']), 0)
        report = json.loads(stdout.getvalue())
        self.assertEqual(report['count'], 16)
        self.assertEqual(set(report['confusion']), set(LABELS))
        self.assertEqual(report['metadata']['backend'], 'rule')
        self.assertIsInstance(report['latency_ms']['cold_path_total'], float)
        self.assertIn('성능의 근거가 아니다', report['note'])


if __name__ == '__main__':
    unittest.main()
