import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import public_data
from quant import gray_transfer as tf


class TransferTests(unittest.TestCase):
    def test_factorial_has_only_one_new_test_domain(self):
        x = np.arange(256, dtype=np.uint8).reshape(16, 16)
        rows = {}
        for d in tf.GRID:
            source, mode, param = public_data.CONTRAST_VARIANTS[d]
            self.assertEqual(source, 'neu_det')
            rows[d] = public_data.contrast_image(x, mode, param).astype(float)
        self.assertIn(tf.CROSS, public_data.TEST_ONLY)
        self.assertEqual(tf.common.contrast_family(tf.CROSS), 'neu_det')
        self.assertLess(abs(rows[tf.CROSS].mean() - rows[tf.H50].mean()), .5)
        self.assertLess(abs(rows[tf.CROSS].std() - rows[tf.C30].std()), .5)
        self.assertGreater(rows[tf.CROSS].mean(), rows[tf.C30].mean())
        self.assertLess(rows[tf.CROSS].std(), rows[tf.H50].std())
        np.testing.assert_allclose(rows[tf.CROSS], (x.mean()+204)/2 + .3*(x-x.mean()), atol=.5)

    def test_unique_plan_and_reuse(self):
        for phase, expected in [('p24', (96, 66)), ('p25', (132, 24)), ('p26', (48, 18))]:
            cells = {}
            for exp, native in tf.PLANS[phase].items():
                domains, tags = tf.design(phase, exp)
                for d in domains:
                    for tag in tags:
                        cells[exp, d, tag] = tf.reused(phase, exp, d, tag)
                        if phase == 'p25':
                            self.assertEqual(d == native, cells[exp, d, tag])
                        if d == tf.CROSS:
                            self.assertFalse(cells[exp, d, tag])
            self.assertEqual((3*len(cells), 3*sum(cells.values())), expected)

    def test_native_new_eval_and_read_only_history(self):
        export = {'experiment': 'LW-KDG18', 'seed': 42}
        with tempfile.TemporaryDirectory() as tmp, patch.object(tf.p1, 'invoke') as invoke, \
                patch.object(tf.p1, 'evaluation', return_value=42):
            def run(tag, action):
                return tf.evaluate(Path(tmp), export, 'p26', tag, {'precision': 'int8'},
                                   'lohi_weld', None, [1], action)
            with self.assertRaises(ValueError):
                run(tf.BC, 'report')
            with self.assertRaises(ValueError):
                tf.evaluate(Path(tmp), export, 'p26', 'int8', {'precision': 'int8'},
                            'lohi_weld_c030', {'domain': 'lohi_weld_c030'}, [1], 'run')
            invoke.assert_not_called()
            self.assertEqual(run(tf.BC, 'run'), 42)
            self.assertEqual(run('int8', 'run'), 42)
            self.assertNotIn('--image-domain', invoke.call_args.args)

    def test_immutable_summary_and_domain_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            doc = root / 'report.json'
            tf.freeze(doc, {'a': 1}, 'run')
            tf.freeze(doc, {'a': 1}, 'report')
            with self.assertRaises(ValueError):
                tf.freeze(doc, {'a': 2}, 'run')
            self.assertEqual(tf.read(doc)['a'], 1)
            data = dict(domain='neu_det_c050', root=tmp, annotation_sha256='a',
                        split_manifest='none', split_manifest_sha256=None)
            old = root / 'latency.json'
            tf.freeze(old, {'image_domain': data}, 'run')
            self.assertEqual(tf.historical_domain(data, old), data)
            for change in [dict(domain=tf.CROSS), dict(root=str(root.parent)), dict(annotation_sha256='b'),
                           dict(split_manifest_sha256='stale')]:
                with self.assertRaises(ValueError):
                    tf.historical_domain({**data, **change}, old)


if __name__ == '__main__':
    unittest.main()
