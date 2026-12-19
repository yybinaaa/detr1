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
from quant import gray_guard_seed_coverage as g


def det(x, score=.8):
    return dict(category_id=1, image_id=7, score=score, bbox=[x, 0, 10, 10])


def target(x, gid=1, **kwargs):
    return dict(category_id=1, image_id=7, id=gid, bbox=[x, 0, 10, 10], **kwargs)


class SeedCoverageTests(unittest.TestCase):
    def test_cover_without_working_point_and_target_identity(self):
        targets = [target(0), target(50, 2), target(100, 3), target(0, 4, ignore=1), target(0, 5, iscrowd=1)]
        gt = defaultdict(list, {(1, 7): targets, (1, 8): [dict(target(0, 6), image_id=8)]})
        rows = [dict(det(0), category_id=2), dict(det(50, .001), bbox=[50, 0, 7.5, 10])]
        inputs = [None, None, [7, 8], [1], gt]
        result = g.coverage(inputs, {7: {(0, 0): rows}})
        self.assertEqual(result, {(7, 1, 1): (True, False), (7, 1, 2): (True, True),
                                  (7, 1, 3): (False, False), (8, 1, 6): (False, False)})
        with self.assertRaises(ValueError):
            g.coverage(inputs, {8: {(0, 0): rows}})

    def example(self):
        weights = np.array([[1, 1], [0, 2]])
        a, b = (7, 1, 1), (8, 1, 2)
        all_rows = np.ones((2, 2), bool)
        snapshots = {}
        for seed in g.ap.SEEDS:
            profile = {a: (False, False), b: (seed != 42, seed == 44)}
            events = {key: {} for key in product(range(2), range(3))}
            groups = {key: np.zeros((2, 2, 2), bool) for key in events}
            if seed == 42:
                events[1, 2] = {a: all_rows, b: all_rows}
                groups[1, 2][:, 0] = True
            else:
                events[1, 2] = {a: all_rows if seed == 43 else np.array([[1, 0], [0, 0]], bool)}
            snapshots[seed] = profile, events, groups
        return snapshots, weights

    def test_other_seeds_repeats_and_reference_group(self):
        snapshots, weights = self.example()
        stats = g.measure(42, snapshots, [7, 8], weights, [0, 1])
        np.testing.assert_array_equal(stats[0, 1, 2, 0, 0], [2, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1])
        np.testing.assert_array_equal(stats[0, 1, 2, 1, 1], [1, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1])
        np.testing.assert_array_equal(stats[1, 1, 2, 0, 0], [2, 0, 0, 2, 0, 2, 0, 2, 0, 0, -2, 0])
        np.testing.assert_array_equal(stats[1, 1, 2, :, 1], 0)
        np.testing.assert_array_equal(stats[:, 0], 0)

    def test_seed_and_annotation_mismatches(self):
        snapshots, weights = self.example()
        with self.assertRaises(ValueError):
            g.measure(42, {42: snapshots[42]}, [7, 8], weights, [0])
        snapshots[43][0][7, 1, 1] = (True, False)
        with self.assertRaises(ValueError):
            g.measure(42, snapshots, [7, 8], weights, [0])
        del snapshots[43][0][7, 1, 1]
        with self.assertRaises(ValueError):
            g.measure(42, snapshots, [7, 8], weights, [0])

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
                    inspect_precision(v, t, rows, cuts, ref if anchor else ref*0, np.ones((2, 1, 2), bool))
            values = np.zeros((2, 2, 3, 2, 2, 8))
            values[:, 1, 2, :, :, 4] = np.array([[1, 1], [2, 0]])[:, :, None]
            return {}, {}, {}, None, None, values, None, dict(role='B', seed=42)

        with patch.object(g.base.joint.rep, 'evaluate', fake), patch.object(g.br, 'AUDIT', [0, 1]):
            control = g.base.joint.evaluate(pair, inputs, None, None, prior[0])[-1]
            prior = prior[0], {('B', 42): control}
            refrow = g.base.evaluate(pair, inputs, None, None, prior)[-1]
            prior = prior, {('B', 42): refrow}
            result = g.evaluate(pair, inputs, None, None, prior)
            snapshots = {s: result[-2] for s in g.ap.SEEDS}
            out = g.measure(42, snapshots, [7], inputs[5], [0, 1])
            np.testing.assert_array_equal(out[..., 0], result[-3][..., 1])
            np.testing.assert_array_equal(out[:, 1, 2, :, 0, 9], [[1, 1], [2, 0]])
            refrow['unlabeled_sha256'] = 'wrong'
            with self.assertRaises(ValueError):
                g.evaluate(pair, inputs, None, None, prior)

    def test_report_and_paired_seed_differences(self):
        n = g.ap.DRAWS + 1
        tasks = [((a, s, v),) for a in 'BF' for s in g.ap.SEEDS for v in g.ap.VIEWS]
        inputs = [None, None, range(10), None, None, None, np.full(n, 50)]
        registration = ({'phase': 'p205'}, tasks, inputs, None, None, None, ((((((((None, 1), 2), 3), 4), 5), 6), 7), 8))

        def fake(pair, *args):
            a, s, _ = pair[0][0]
            data = {(a, s, t): None for t in g.triad.TAGS}
            x = np.zeros((n, 2, 3, 2, 2, len(g.METRICS)))
            if (a, s) == ('B', 42):
                x[:, 1, 2, 1, 1, [0, 1, 10]] = [5, 4, 3]
            return data, data, data, None, None, None, None, None, np.roll(x, 1, axis=-1), x, dict(role=a, seed=s)

        def measure(seed, snapshots, *args):
            return snapshots[seed]

        def summarize(data, n):
            if all(v is None for v in data.values()) or all(not v[..., 0].any() for v in data.values()):
                return next(controls_expected)
            return original(data, n)

        controls_expected = iter([4, 5, 6, 7, 8])
        original = g.box.summarize
        log = StringIO()
        with patch.object(g, 'register', return_value=registration), patch.object(g, 'evaluate', fake), patch.object(g, 'measure', measure), \
                patch.object(g.guard, 'FREEZE') as freeze, patch.object(g.common, 'sha256', return_value='sha'), \
                patch.object(g.box.single, 'summarize', return_value=1), redirect_stdout(log), \
                patch.object(g.box.burden, 'summarize', return_value=2), \
                patch.object(g.box.overlap, 'summarize', return_value=3), \
                patch.object(g.box, 'summarize', side_effect=summarize) as controls:
            g.process('p205', 'report', False)
            report = freeze.call_args.args[1]
            lines = log.getvalue().splitlines()
            self.assertEqual(lines[:-1], [f'VERIFIED p205 {a} {s} {v}' for (a, s, v), in tasks])
            self.assertTrue(lines[-1].startswith('AUDITED p205 '))
            self.assertEqual(len(report['runs']), 6)
            c = report['seed_coverage']['B-F']['mixed_int8']['shifted'][2][1]
            self.assertAlmostEqual(c['point'][10], .1)
            np.testing.assert_allclose(c['percentile_95'], [c['point']] * 2)
            controls.side_effect = lambda data, n: -1
            with self.assertRaises(ValueError):
                g.process('p205', 'report', False)


if __name__ == '__main__':
    unittest.main()
