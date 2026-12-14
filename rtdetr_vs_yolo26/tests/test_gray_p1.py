import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_p1 as p1


class P1Tests(unittest.TestCase):
    def test_distinct_files_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            q = Path(tmp)
            groups = [p1.eval_paths(q, tag, domain) for tag in p1.TAGS for domain in p1.DOMAINS]
            self.assertEqual(len({p for group in groups for p in group}), 9 * 4 * 3)
            paths = p1.eval_paths(q, 'fp16', 'neu_det_c030')
            self.assertEqual(paths[0].name, 'test_tensorrt_fp16_img-neu_det_c030_metrics.json')
            self.assertFalse(p1.complete(paths))
            paths[0].write_text('{}')
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                p1.complete(paths)
            for path in paths:
                path.write_text('{}')
            self.assertTrue(p1.complete(paths))
            paths[1].write_text('')
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                p1.complete(paths)

    def test_check_and_report_never_build(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(p1, 'invoke') as invoke:
            run = Path(tmp)
            with self.assertRaisesRegex(ValueError, 'reference'):
                p1.engine(run, 'int8', {}, 'run')
            self.assertIsNone(p1.engine(run, 'int8_gray-integer', {}, 'check'))
            with self.assertRaisesRegex(ValueError, 'Missing'):
                p1.engine(run, 'int8_gray-integer', {}, 'report')
            invoke.assert_not_called()

    def test_variant_rejects_mislabelled_ablation(self):
        variant = dict(record='gray-integer.json', tag='gray-integer', sha256='v')
        build = dict(onnx_variant=variant, onnx_sha256='base')
        info = dict(tag=variant['tag'], dataset=p1.common.DATASET, base_onnx_sha256='base',
                    onnx_variant_sha256='v', allocation='integer', bias_correction=None)
        with patch.object(p1, 'read', return_value=info):
            p1.verify_variant(build, Path.cwd())
            info['allocation'] = 'dc'
            with self.assertRaisesRegex(ValueError, 'allocation'):
                p1.verify_variant(build, Path.cwd())
            info.update(allocation='integer', bias_correction={'scope': 'backbone'})
            with self.assertRaisesRegex(ValueError, 'bias correction'):
                p1.verify_variant(build, Path.cwd())

    def test_domain_specific_fp16_protocol(self):
        domain = {'domain': 'neu_det_haze050', 'annotation_sha256': 'a'}
        meta = dict(engine_tag='fp16', precision='fp16', backend='tensorrt', engine_sha256='h',
                    split='test', preprocess='default', image_domain=domain)
        env = dict(gpu='GPU', tensorrt='10')
        build = dict(precision='fp16', engine_sha256='h', engine_mb=40, environment=env, tensorrt='10',
                     tf32=True, split_fingerprint={'instances_test.json': 'a'})
        pred = dict(meta, ids=[10], results=[])
        latency = dict(meta, engine_mb=40, environment=env, device='cuda:0', end_to_end_ms={'images': 1},
                       execute_only_ms={'warmup': 50, 'runs': 300, 'samples_ms': [1.] * 300})
        paths = p1.eval_paths(Path.cwd(), 'fp16', 'neu_det_haze050')
        metrics = dict(predictions=str(paths[2]), images=1, detections_in_file=0, settings={},
                       annotations_sha256='a', split_fingerprint=build['split_fingerprint'],
                       ap50_95=.42, metrics=[.42])

        def verify(p=pred, t=latency):
            with patch.object(p1, 'read', side_effect=[metrics, t, p]), patch.object(p1.common, 'sha256'):
                return p1.evaluation(paths, 'fp16', build, domain, [10])

        self.assertEqual(verify()[0]['ap_pp'], 42.)
        for change in (dict(image_domain=None), dict(precision='int8'), dict(input_fake_quant='signed')):
            with self.assertRaises(ValueError):
                verify(p=dict(pred, **change))
        with self.assertRaisesRegex(ValueError, 'latency'):
            verify(t=dict(latency, execute_only_ms=dict(latency['execute_only_ms'], warmup=0)))

    def test_paired_effects_and_signed_fp16_gap(self):
        runs = []
        for seed, delta in zip(p1.SEEDS, [1, -1, 3]):
            rows = {tag: dict(ap_pp=40, engine_mib=30, execute_median_ms=1.0) for tag in p1.TAGS}
            rows['fp16']['ap_pp'] = 44
            rows['int8_gray-split-backbone']['ap_pp'] += delta
            runs.append({'seed': seed, 'results': {'test': rows}})
        report = p1.summarize(runs, 'test')
        pair = report['comparisons'][0]
        self.assertEqual(pair['paired_deltas_pp'], [1, -1, 3])
        self.assertEqual((pair['wins'], pair['mean_delta_pp']), (2, 1))
        self.assertEqual(report['means']['int8_gray-split-backbone']['loss_vs_fp16_pp'], 3)
        with self.assertRaisesRegex(ValueError, 'seed'):
            p1.summarize([runs[0]] * 3, 'test')


if __name__ == '__main__':
    unittest.main()
