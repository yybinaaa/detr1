import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant.gray_report import TAGS, summarize, verify_evaluation


class ReportTests(unittest.TestCase):
    def test_paired_deltas(self):
        def run(seed, numbers):
            return {'experiment': 'NEU-KDG18', 'seed': seed, 'images': 360, 'tensorrt': '10',
                    'results': {t: {'ap_pp': x, 'execute_median_ms': 1.0, 'engine_mib': 30}
                                for t, x in zip(TAGS, numbers)}}

        a = run(42, (40, 42, 41, 43))
        b = run(43, (38, 39, 37, 39))
        plain, corrected, total = summarize([a, b])['comparisons']
        self.assertEqual(plain['paired_deltas_pp'], [1, -1])
        self.assertEqual(plain['wins'], 1)
        self.assertEqual(corrected['mean_delta_pp'], .5)
        self.assertEqual(total['mean_delta_pp'], 2)
        with self.assertRaisesRegex(ValueError, 'distinct'):
            summarize([a, a])
        with self.assertRaisesRegex(ValueError, 'Incompatible'):
            summarize([a, dict(b, experiment='NEUC050-R18A')])

    def test_rejects_wrong_engine_split_and_timing(self):
        common = dict(engine_sha256='verified', engine_tag='int8', backend='tensorrt',
                      precision='int8', split='test', preprocess='default', image_domain=None)
        latency = dict(common, execute_only_ms={'runs': 3, 'samples_ms': [2, 4, 1]}, engine_mb=30)
        predictions = dict(common, ids=[1, 2])
        build = dict(engine_sha256='verified', split_fingerprint={'instances_test.json': 'ann'})
        metrics = dict(images=2, annotations_sha256='ann', split_fingerprint=build['split_fingerprint'],
                       metrics=[.45], ap50_95=.45)

        def check(m=metrics, timing=latency, pred=predictions):
            return verify_evaluation('int8', build, m, timing, pred, [1, 2])

        self.assertEqual(check()['execute_median_ms'], 2)
        self.assertEqual(check()['ap_pp'], 45)
        for pred in (dict(predictions, ids=[1, 1]), dict(predictions, engine_sha256='other'),
                     dict(predictions, image_domain='other'), dict(predictions, split='val')):
            with self.assertRaises(ValueError):
                check(pred=pred)
        with self.assertRaises(ValueError):
            check(m=dict(metrics, annotations_sha256='other'))
        with self.assertRaises(ValueError):
            check(timing=dict(latency, execute_only_ms={'runs': 2, 'samples_ms': [1]}))


if __name__ == '__main__':
    unittest.main()
