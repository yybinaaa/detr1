import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import paired_timing as timing


class TimingTests(unittest.TestCase):
    def test_p95_uses_all_frame_times_and_preserves_round_spread(self):
        rounds = []
        for n in (1, 10):
            rounds.append({'samples': {
                k: {'execute_ms': [n * factor], 'end_to_end_ms': [100 + n]}
                for k, factor in [('fp16', 2), ('int8', 1)]}})
        compared = timing.summarize(rounds)
        self.assertEqual(compared['execute_ms']['int8_over_fp16_p95'], .5)
        self.assertEqual(compared['end_to_end_ms']['int8_over_fp16_p95'], 1)
        self.assertEqual(compared['execute_ms']['p95_by_round']['int8'], [1, 10])
        self.assertAlmostEqual(compared['execute_ms']['pooled']['int8']['p95'], 9.55)

    def test_different_engine_or_incomplete_accuracy_pass_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            q = run / 'quant'
            q.mkdir()
            (q / 'int8.engine').write_bytes(b'engine')
            pred = q / 'tensorrt_int8_predictions.json'
            metrics = q / 'tensorrt_int8_metrics.json'
            metrics.write_text(json.dumps({'predictions': str(pred), 'images': 2,
                                           'annotations_sha256': 'annotations', 'ap50_95': .5}))
            bundle = {'ids': [7, 9], 'precision': 'int8', 'backend': 'tensorrt', 'preprocess': 'default',
                      'engine_sha256': timing.common.sha256(q / 'int8.engine')}
            gate = {'experiment': 'KDG18', 'seed': 43,
                    'bindings': {key: {'sha256': key} for key in ('checkpoint', 'onnx')}}
            with patch.object(timing, 'require_verified_engine', return_value=gate):
                pred.write_text(json.dumps(bundle))
                self.assertEqual(timing.measured_engine(run, 'int8', 'annotations', [7, 9])['seed'], 43)
                for mismatch in ({'engine_sha256': 'stale'}, {'ids': [7, 7]}, {'preprocess': 'cv2_reduced2'}):
                    pred.write_text(json.dumps({**bundle, **mismatch}))
                    with self.assertRaises(ValueError):
                        timing.measured_engine(run, 'int8', 'annotations', [7, 9])
