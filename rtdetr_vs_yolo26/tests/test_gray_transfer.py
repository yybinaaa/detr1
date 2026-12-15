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
        for phase, expected in [('p24', (96, 66)), ('p25', (132, 24)), ('p26', (48, 18)),
                                ('p27', (72, 12)), ('p28', (48, 30)), ('p29', (108, 24))]:
            cells = {}
            for exp, native in tf.PLANS[phase].items():
                domains, tags = tf.design(phase, exp)
                for d in domains:
                    for tag in tags:
                        cells[exp, d, tag] = tf.reused(phase, exp, d, tag)
                        if phase in ('p25', 'p27', 'p29'):
                            self.assertEqual(d == native, cells[exp, d, tag])
                        if d in (tf.CROSS, tf.LW_GRID[-1]):
                            self.assertFalse(cells[exp, d, tag])
            self.assertEqual((3*len(cells), 3*sum(cells.values())), expected)

    def test_followup_has_no_duplicate_new_cells(self):
        new = set()
        for phase in ('p27', 'p28', 'p29'):
            for exp in tf.PLANS[phase]:
                ds, tags = tf.design(phase, exp)
                for domain in ds:
                    for tag in tags:
                        if not tf.reused(phase, exp, domain, tag):
                            new.add((exp, domain, tag))
        self.assertEqual(len(new) * 3, 162)
        self.assertIn(('NEUC050-FT18A', 'neu_det', 'int8'), new)
        self.assertNotIn(('LW-FTKDG18', 'lohi_weld', 'int8'), new)
        for d in tf.LW_GRID:
            self.assertEqual(tf.common.contrast_family(d), 'lohi_weld')
        self.assertIn(tf.LW_GRID[-1], public_data.TEST_ONLY)
        self.assertEqual(tf.design('p29', 'NEUC050-STQ18A')[0], tf.design('p29', 'NEU-STQKDG18')[0])

    def test_single_monochrome_exposure_for_both_gain_settings(self):
        x = np.arange(256, dtype=np.uint8).reshape(16, 16)
        rgb = np.repeat(x[..., None], 3, axis=2)
        for model in ('LW-STQKDG18', 'NEU-FTKDG18'):
            ds, _ = tf.design('p29', model)
            for d, expected in zip(ds[1:], ('dark', 'noisy')):
                self.assertIn(d, public_data.TEST_ONLY)
                self.assertEqual(public_data.CONTRAST_VARIANTS[d], (ds[0], 'gray_' + expected, .25))
                def simulate(arr, mode):
                    return public_data.contrast_image(arr, mode, .25, public_data.image_rng('test', 'a.jpg'))
                out = simulate(rgb, 'gray_' + expected)
                mono = simulate(x, expected)
                np.testing.assert_array_equal(out, np.repeat(mono[..., None], 3, axis=2))
                np.testing.assert_array_equal(mono, simulate(x, 'gray_' + expected))
        rgb[1, 1, 1] = 0
        with self.assertRaises(ValueError):
            simulate(rgb, 'gray_noisy')

    def test_incomplete_or_mismatched_predecessor_stops_p28(self):
        hashes = {d: d for d in tf.LW_GRID}
        data = dict(test_images_sha256=hashes.copy(), annotations_sha256='ann')
        ds, tags = tf.design('p26', 'LW-KDG18')
        runs = [dict(seed=seed, engines=dict.fromkeys(tags), results={d: dict.fromkeys(tags) for d in ds})
                for seed in (42, 43, 44)]
        report = dict(phase='p26', experiment='LW-KDG18', images=605, evaluations=48, historical=18,
                      annotations_sha256='ann', test_images_sha256=hashes, runs=runs, protocol={'gpu': 'test'})
        with patch.object(tf, 'read', return_value=report):
            self.assertEqual(tf.p26_reference(None, data, report['protocol']), report)
            hashes[tf.LW_GRID[1]] = 'other'
            with self.assertRaises(ValueError):
                tf.p26_reference(None, data, report['protocol'])
            hashes.update(data['test_images_sha256'])
            runs[2]['results'][ds[2]].pop(tf.DC)
            with self.assertRaises(ValueError):
                tf.p26_reference(None, data, report['protocol'])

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
