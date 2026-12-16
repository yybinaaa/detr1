from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_guard_box_iou as g


def det(x, score=.8):
    return dict(category_id=1, image_id=7, score=score, bbox=[x, 0, 10, 10])


def target(x, gid=1, **kwargs):
    return dict(category_id=1, image_id=7, id=gid, bbox=[x, 0, 10, 10], **kwargs)


class BoxIouTests(unittest.TestCase):
    def test_tied_score_stable_order_and_replacement(self):
        gt = [target(0)]
        # First box has IoU 2/3, second box is exact. They exchange TP and FP.
        rows = [det(2), det(0)]
        self.assertEqual(list(g.switches(gt, rows)), [(1, .8), (10, .8), (3, .8)])
        self.assertEqual(list(g.switches(gt, rows[::-1])), [(0, .8), (4, .8)])
        self.assertEqual(list(g.switches(gt, [rows[0]]*2)), [(1, .8), (4, .8)])
        self.assertNotIn('source_index', rows[0])

    def test_follow_original_gt_instead_of_counting_all_tps_as_stable(self):
        # At .5 the first row consumes GT 1, the next takes GT 2. At .75 only GT 1 is hit.
        gt = [target(0), target(2, 2)]
        out = list(g.switches(gt, [det(-2, .9), det(0, .6)]))
        self.assertEqual(out, [(1, .9), (10, .6), (0, .6), (9, .6)])

    def test_ignored_crowd_and_background_are_distinct(self):
        gts = [target(0, ignore=1), target(30, 2, iscrowd=1)]
        out = list(g.switches(gts, [det(2), det(0), det(30), det(30), det(50)]))
        self.assertEqual([k for k, _ in out], [7, 5, 8, 8, 4])

    def test_empty_and_partial_prefix_and_repeated_images(self):
        cuts = np.array([[.7, .9], [.6, np.inf]])
        gt = {(1, 7): [target(0)]}
        groups = {(1, 7): [det(2, .9), det(0, .7)]}
        x = g.image_counts(groups, gt, [1], 7, cuts, [0, 1])
        np.testing.assert_array_equal(x[..., 10], [[1, 0], [1, 0]])
        np.testing.assert_array_equal(x[..., 11], [[1, 1], [1, 0]])
        np.testing.assert_array_equal(g.endpoints(x)[0, 0], [[1, 1], [1, 1]])
        np.testing.assert_array_equal(g.endpoints(x)[0, 1], [[1, 0], [0, 1]])
        weights = np.array([[1, 1], [2, 0]])
        y = g.pool(np.stack((x, x*2), axis=1), weights, np.array([[[1, 0], [0, 1]]]*2, bool))
        np.testing.assert_array_equal(y[:, :, 0, 11], [[3, 3], [2, 0]])
        np.testing.assert_array_equal(y[:, :, 1, 11], [[1, 2], [2, 0]])
        np.testing.assert_array_equal(g.image_counts({}, {}, [], 7, cuts, [0, 1]), 0)

    def test_full_pair_replays_each_precision_and_checks_subgroup(self):
        inputs = [None, None, [7], [1], defaultdict(list, {(1, 7): [target(0)]}),
                  np.ones((2, 1), dtype=int), np.ones(2, dtype=int), None, None, [0]]
        cuts = np.full((2, 5, 2), [.7, .8])
        rows = [det(2, .9), det(0, .7), det(30, .8), det(90, .0001)]
        def predictions(*args):
            return [(t, rows) for t in g.triad.TAGS]

        def upstream(*args, inspect_grid):
            data, details = {}, {}
            for t in g.triad.TAGS:
                key = ('B', 42, t)
                inspect_grid(key, cuts)
                z = np.array([[[1, 2], [1, 1]], [[1, 2], [0, 2]]])
                data[key] = np.tile(z, (2, 2, 1, 1, 1))
                rates, lost = [], []
                for u in range(2):
                    level, change = g.burden.summarize_images(data[key][:, :1, u], inputs[5])
                    rates.append(level)
                    lost.append(change)
                details[key] = tuple(np.stack([np.stack(x, 1)]*2, 1) for x in (rates, lost))
            stats = np.zeros((2, 2, 2, 2, 19))
            stats[:, :, 1, :, 3] = 1
            return data, data, details, stats, dict(role='B', seed=42)

        prior = None, {('B', 42): dict(role='B', seed=42)}
        pair = [(('B', 42, v),) for v in g.ap.VIEWS]
        with patch.object(g.overlap, 'evaluate', upstream), patch.object(g.gr, 'predictions', predictions), \
                patch.object(g.br, 'AUDIT', [0, 1]):
            result = g.evaluate(pair, inputs, None, None, prior)
            self.assertEqual(result[-2].shape, (2, 2, 3, 2, 2, 12))
            np.testing.assert_array_equal(result[-2][..., 0, :], result[-2][..., 1, :])
            np.testing.assert_array_equal(result[-2][:, 0, 0, :, 1, 10], [[1, 0]]*2)
            rows.pop(0)
            with self.assertRaises(ValueError):
                g.evaluate(pair, inputs, None, None, prior)

    def test_report_and_paired_seed_differences(self):
        n = g.ap.DRAWS + 1
        tasks = [((a, s, v),) for a in 'BF' for s in g.ap.SEEDS for v in g.ap.VIEWS]
        inputs = [None, None, range(10), None, None, None, np.full(n, 50)]
        registration = ({'phase': 'p187'}, tasks, inputs, None, None, None, (((None, 1), 2), 3))

        def fake(pair, *args):
            a, s, _ = pair[0][0]
            data = {(a, s, t): None for t in g.triad.TAGS}
            x = np.zeros((n, 2, 3, 2, 2, len(g.METRICS)))
            if (a, s) == ('B', 42):
                x[:, 1, 2, 1, 1, [1, 4, 11]] = [4, 1, 3]
            return data, data, data, None, x, dict(role=a, seed=s)

        log = StringIO()
        with patch.object(g, 'register', return_value=registration), patch.object(g, 'evaluate', fake), \
                patch.object(g.guard, 'FREEZE') as freeze, patch.object(g.common, 'sha256', return_value='sha'), \
                patch.object(g.single, 'summarize', return_value=1), redirect_stdout(log), \
                patch.object(g.burden, 'summarize', return_value=2), \
                patch.object(g.overlap, 'summarize', return_value=3) as controls:
            g.process('p187', 'report', False)
            report = freeze.call_args.args[1]
            lines = log.getvalue().splitlines()
            self.assertEqual(lines[:-1], [f'VERIFIED p187 {a} {s} {v}' for (a, s, v), in tasks])
            self.assertTrue(lines[-1].startswith('AUDITED p187 '))
            self.assertEqual(len(report['runs']), 6)
            c = report['boxes']['B-F']['mixed_int8']['shifted'][2][1]
            self.assertAlmostEqual(c['point'][11], .1)
            np.testing.assert_allclose(c['percentile_95'], [c['point']] * 2)
            controls.return_value = 4
            with self.assertRaises(ValueError):
                g.process('p187', 'report', False)


if __name__ == '__main__':
    unittest.main()
