import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_steps as gs
from quant.gray_report import verify_evaluation


class StepTests(unittest.TestCase):
    def test_matrix(self):
        self.assertEqual(gs.PAIRS['p30'][2], 'NEUC050-R18A')
        self.assertEqual(gs.PAIRS['p31'][2], 'NEU-KDG18')
        self.assertEqual(gs.PAIRS['p32'][2], 'LW-KDG18')
        seen = set()
        for stq, ft, _ in gs.PAIRS.values():
            self.assertEqual(gs.MODELS[stq], gs.MODELS[ft])
            for exp in (stq, ft):
                for seed in gs.p1.SEEDS:
                    for step in gs.STEPS:
                        for tag in gs.PRECISIONS:
                            seen.add((exp, seed, step, tag))
        self.assertEqual(len(seen), 72)

    def test_test_and_validation_records_cannot_mix(self):
        common = dict(engine_sha256='verified', engine_tag='int8', backend='tensorrt',
                      precision='int8', split='val', preprocess='default', image_domain=None)
        lat = dict(common, execute_only_ms={'runs': 3, 'samples_ms': [2, 4, 1]}, engine_mb=30)
        pred = dict(common, ids=[1, 2])
        build = dict(engine_sha256='verified', split_fingerprint={'instances_val.json': 'val',
                                                                 'instances_test.json': 'test'})
        met = dict(images=2, annotations_sha256='val', split_fingerprint=build['split_fingerprint'],
                   metrics=[.45], ap50_95=.45)
        def run(m=met, p=pred, **kw):
            return verify_evaluation('int8', build, m, lat, p, [1, 2], **kw)
        self.assertEqual(run(split='val')['ap_pp'], 45)
        with self.assertRaises(ValueError):
            run()
        with self.assertRaises(ValueError):
            run(split='train')
        with self.assertRaises(ValueError):
            run(m=dict(met, annotations_sha256='test'), split='val')
        with self.assertRaises(ValueError):
            run(p=dict(pred, split='test'), split='val')

    def test_refuse_looser_gate(self):
        record = dict(experiment='e', seed=42, images=180, tolerance=.001,
                      class_tolerance=.01, recall_tolerance=.002)
        with patch.object(gs, 'require_verified_fp32', return_value=record), \
                patch.object(gs.common, 'sha256', return_value='verified'):
            self.assertEqual(gs.verify_gate(Path('.'), 'e', 42, 180), 'verified')
            for key in ('tolerance', 'class_tolerance', 'recall_tolerance'):
                record[key] *= 2
                with self.assertRaises(ValueError):
                    gs.verify_gate(Path('.'), 'e', 42, 180)
                record[key] /= 2

    def test_no_gpu_on_report_or_partial_records(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(gs.p1, 'invoke') as invoke:
            run = Path(tmp)
            paths = [run / 'a', run / 'b']
            self.assertFalse(gs.ensure(paths, 'check', 'evaluate', {}, run))
            with self.assertRaises(ValueError):
                gs.ensure(paths, 'report', 'evaluate', {}, run)
            paths[0].write_text('a')
            with self.assertRaises(ValueError):
                gs.ensure(paths, 'run', 'evaluate', {}, run)
            paths[1].write_text('b')
            self.assertTrue(gs.ensure(paths, 'run', 'evaluate', {}, run))
            invoke.assert_not_called()


if __name__ == '__main__':
    unittest.main()
