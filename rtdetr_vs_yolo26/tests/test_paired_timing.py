import json
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import paired_timing as timing


class TimingTests(unittest.TestCase):
    def test_pa18_cli_pairs_two_int8_models_and_preserves_balanced_order(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as patches:
            root = Path(tmp)
            runs = [root / name for name in ('PA18-B0', 'PA18-H1')]
            gt = root / 'val.json'
            gt.write_text(json.dumps({'images': [{'id': 42, 'file_name': 'a.jpg'}]}))
            recipe = {'calibrator': 'IInt8EntropyCalibrator2', 'calibration_images': 500,
                      'calibration_list_sha256': '815b333621611519a157d5ac4e6ec47c00c5c561a878b42247fd52cea0183f39',
                      'tensorrt': '10.13.3.9', 'builder_flags': ['INT8', 'FP16'], 'tf32': True,
                      'profiling_verbosity': 'detailed'}
            for run in runs:
                (run / 'quant').mkdir(parents=True)
                (run / 'quant/int8_build.json').write_text(json.dumps(recipe))
            patches.enter_context(patch.object(timing.common, 'annotation_path', return_value=gt))
            patches.enter_context(patch.object(timing.common, 'environment_record', return_value={}))
            patches.enter_context(patch.object(timing.pipeline, 'preprocess_rtdetr', return_value=(None, None, None)))
            bind = patches.enter_context(patch.object(timing, 'measured_engine', side_effect=lambda r, *_: {
                'engine': str(r), 'seed': 42, 'experiment': r.name, 'sha256': r.name}))
            patches.enter_context(patch.object(timing, 'TensorRTBackend', return_value=lambda x: None))
            patches.enter_context(patch.object(timing, 'timed_pass'))
            patches.enter_context(patch.object(timing, 'run_round', return_value={'execute_ms': [1.], 'end_to_end_ms': [2.]}))
            dest = root / 'paired'
            patches.enter_context(patch.object(sys, 'argv', ['ptq-timing', '--baseline-int8-run', str(runs[0]),
                '--int8-run', str(runs[1]), '--rounds', '2', '--warmup', '1', '--output', str(dest)]))
            timing.main()
            result = json.loads((dest / 'paired_timing.json').read_text())
            self.assertEqual([call.args[1] for call in bind.call_args_list], ['int8', 'int8'])
            self.assertEqual([r['order'] for r in result['rounds']], [['baseline', 'candidate'], ['candidate', 'baseline']])
            self.assertEqual(result['timing']['end_to_end_ms']['candidate_delta_percent'], 0)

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
