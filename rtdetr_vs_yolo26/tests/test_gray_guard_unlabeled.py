from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_guard_unlabeled as g


def det(x, score=.8):
    return dict(category_id=1, image_id=7, score=score, bbox=[x, 0, 10, 10])


def target(x, gid=1, **kwargs):
    return dict(category_id=1, image_id=7, id=gid, bbox=[x, 0, 10, 10], **kwargs)


class UnlabeledTests(unittest.TestCase):
    def test_maximum_iou_with_translation(self):
        for w, h, u, v in product([3, 5, 10], repeat=4):
            maximum = g.translation_bound([0, 0, w, h], [30, 70, u, v])
            exact = max(g.joint.alt.errors.iou([x, y, w, h], [0, 0, u, v])
                        for x, y in product(range(-10, 11), repeat=2))
            self.assertAlmostEqual(maximum, exact)
        self.assertEqual(g.translation_bound([0, 0, 0, 3], [0, 0, 10, 10]), 0)

    def test_six_list_patterns_and_reference_views(self):
        for bits in product([0, 1], repeat=6):
            mask = np.array(bits, bool).reshape(2, 3)
            for v, shape in product(range(2), [False, True]):
                flags = g.features(mask, shape, v)
                self.assertEqual(len(flags), 12)
                self.assertEqual(flags[0], 1)
                self.assertEqual(flags[1:5].sum(), 1)
                self.assertEqual(flags[1+2*any(mask[v])+any(mask[1-v])], 1)
                self.assertEqual(flags[1], flags[8:10].sum())
                self.assertEqual(flags[9], int(shape and not any(bits)))
                self.assertEqual(flags[10], 1-2*int(any(bits)))
                self.assertEqual(flags[11], flags[8]-flags[9])
                np.testing.assert_array_equal(flags[5:8], np.any(mask, axis=0))

    def test_other_class_and_exact_iou_boundary(self):
        exact = dict(det(0), category_id=3, bbox=[0, 0, 7.5, 10])
        rows = {(0, 0): [exact], (1, 2): [det(2)]}
        mask, shape = g.scan(target(0), rows)
        self.assertTrue(shape)
        self.assertTrue(mask[0, 0])
        self.assertEqual(mask.sum(), 1)
        self.assertFalse(g.features(mask, shape, 1)[8:10].any())
        g.audit(target(0), rows, mask, shape)
        with self.assertRaises(ValueError):
            g.audit(target(0), rows, mask, False)
        with self.assertRaises(ValueError):
            g.scan(target(0), {(1, 2): [det(0)]})

    def test_bad_geometry_and_size_only_in_another_class(self):
        rows = {(0, 1): [dict(det(0), bbox=[0, 0, 6, 10])],
                (1, 1): [dict(det(20), category_id=2)]}
        mask, shape = g.scan(target(0), rows)
        self.assertFalse(shape)
        self.assertFalse(mask.any())
        self.assertEqual(g.features(mask, shape, 1)[8], 1)
        g.audit(target(0), rows, mask, shape)

    def test_replay_real_observer_and_partial_prefix(self):
        pair = [(('B', 42, v),) for v in g.ap.VIEWS]
        inputs = [None, None, [7], [1, 2], defaultdict(list, {(1, 7): [target(0)]}),
                  np.array([[1], [2]]), None, None, None, [3]]
        prior = (None, {('B', 42): dict(role='B', seed=42)}), None
        cuts = np.full((2, 5, 2), .99)
        cuts[:, 3] = [[.7, .8], [.8, .9]]
        ref = np.zeros((2, 1, 2, 8), dtype=int)
        ref[:, 0, :, 4] = [[1, 1], [1, 0]]

        def fake(*args, inspect_precision):
            for v in range(2):
                for t in g.triad.TAGS:
                    anchor = v == 1 and t == 'mixed'
                    rows = [det(2, .8)] if anchor else []
                    if v == 0 and t == 'fp16':
                        rows = [dict(det(0, .001), category_id=2)]
                    inspect_precision(v, t, rows, cuts, ref if anchor else ref*0, np.ones((2, 1, 2), bool))
            values = np.zeros((2, 2, 3, 2, 2, 8))
            values[:, 1, 2, :, :, 4] = np.array([[1, 1], [2, 0]])[:, :, None]
            return {}, {}, {}, None, None, values, None, dict(role='B', seed=42)

        with patch.object(g.joint.rep, 'evaluate', fake), patch.object(g.br, 'AUDIT', [0, 1]):
            control = g.joint.evaluate(pair, inputs, None, None, prior[0])[-1]
            prior = prior[0], {('B', 42): control}
            result = g.evaluate(pair, inputs, None, None, prior)[-2]
            np.testing.assert_array_equal(result[:, 1, 2, :, 0, 2], [[1, 1], [2, 0]])
            np.testing.assert_array_equal(result[:, 1, 2, :, 1, 10], [[-1, -1], [-2, 0]])
            control['joint_sha256'] = 'wrong'
            with self.assertRaises(ValueError):
                g.evaluate(pair, inputs, None, None, prior)

    def test_report_and_paired_seed_differences(self):
        n = g.ap.DRAWS + 1
        tasks = [((a, s, v),) for a in 'BF' for s in g.ap.SEEDS for v in g.ap.VIEWS]
        inputs = [None, None, range(10), None, None, None, np.full(n, 50)]
        registration = ({'phase': 'p202'}, tasks, inputs, None, None, None, (((((((None, 1), 2), 3), 4), 5), 6), 7))

        def fake(pair, *args):
            a, s, _ = pair[0][0]
            data = {(a, s, t): None for t in g.triad.TAGS}
            x = np.zeros((n, 2, 3, 2, 2, len(g.METRICS)))
            if (a, s) == ('B', 42):
                x[:, 1, 2, 1, 1, [0, 1, 10]] = [5, 4, 3]
            return data, data, data, None, None, None, None, None, x, dict(role=a, seed=s)

        def summarize(data, n):
            if all(v is None for v in data.values()):
                return next(controls_expected)
            return original(data, n)

        controls_expected = iter([4, 5, 6, 7])
        original = g.box.summarize
        log = StringIO()
        with patch.object(g, 'register', return_value=registration), patch.object(g, 'evaluate', fake), \
                patch.object(g.guard, 'FREEZE') as freeze, patch.object(g.common, 'sha256', return_value='sha'), \
                patch.object(g.box.single, 'summarize', return_value=1), redirect_stdout(log), \
                patch.object(g.box.burden, 'summarize', return_value=2), \
                patch.object(g.box.overlap, 'summarize', return_value=3), \
                patch.object(g.box, 'summarize', side_effect=summarize) as controls:
            g.process('p202', 'report', False)
            report = freeze.call_args.args[1]
            lines = log.getvalue().splitlines()
            self.assertEqual(lines[:-1], [f'VERIFIED p202 {a} {s} {v}' for (a, s, v), in tasks])
            self.assertTrue(lines[-1].startswith('AUDITED p202 '))
            self.assertEqual(len(report['runs']), 6)
            c = report['unlabeled']['B-F']['mixed_int8']['shifted'][2][1]
            self.assertAlmostEqual(c['point'][10], .1)
            np.testing.assert_allclose(c['percentile_95'], [c['point']] * 2)
            controls.side_effect = lambda data, n: -1
            with self.assertRaises(ValueError):
                g.process('p202', 'report', False)


if __name__ == '__main__':
    unittest.main()
