from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from itertools import product
from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_guard_replacement as g


def det(x, score=.8):
    return dict(category_id=1, image_id=7, score=score, bbox=[x, 0, 10, 10])


def target(x, gid=1, **kwargs):
    return dict(category_id=1, image_id=7, id=gid, bbox=[x, 0, 10, 10], **kwargs)


class ReplacementTests(unittest.TestCase):
    def test_budget_ends_only_at_a_complete_tie(self):
        scores = [.95, .92, .8, .6, .6, .4]
        self.assertEqual(g.limited_end(scores, 2), 3)
        self.assertEqual(g.limited_end(scores, 0), 0)
        self.assertEqual(g.limited_end(scores, 5), 6)
        self.assertEqual(g.limited_end([], 0), 0)
        with self.assertRaises(ValueError):
            g.limited_end(scores, 4)

    def test_assignment_on_all_two_by_three_graphs(self):
        for bits in product((0, 1), repeat=6):
            edges = np.array(bits).reshape(2, 3)
            two = any(edges[0, a] and edges[1, b] for a in range(3) for b in range(3) if a != b)
            self.assertEqual(len(g.matching(edges, False)), 2 if two else int(edges.any()))

    def test_one_candidate_cannot_fill_two_slots(self):
        gt = [target(0), target(1, 2)]
        rows = [det(-2, .9), det(3, .85), det(0, .3)]
        np.testing.assert_array_equal(g.class_counts(gt, rows, 2, 3, False), [2, 1, 1, 2, 1, 1])
        # The additional candidate can fill the second slot without changing target 1.
        rows.append(det(1, .2))
        np.testing.assert_array_equal(g.class_counts(gt, rows, 2, 3, False), [2, 2, 2, 2, 1, 1])
        self.assertEqual([r['bbox'][0] for r in rows], [-2, 3, 0, 1])

    def test_strict_match_would_steal_another_label(self):
        gt = [target(0), target(1, 2)]
        # Candidate overlaps target 1 but the greedy matcher prefers target 2.
        rows = [det(-2, .9), det(1, .3)]
        np.testing.assert_array_equal(g.class_counts(gt, rows, 1, 2, False), [1, 1, 0, 1, 1, 0])

    def test_ignore_crowd_other_class_and_existing_replacement(self):
        for field in ['ignore', 'iscrowd']:
            gt = [target(0), target(2, 2, **{field: 1})]
            np.testing.assert_array_equal(g.class_counts(gt, [det(2), det(0, .5)], 1, 2, False), 0)
        rows = [det(2, .9), det(0, .8), det(0, .4)]
        np.testing.assert_array_equal(g.class_counts([target(0)], rows, 2, 3, False), 0)
        groups = {(1, 7): [det(2, .9), det(0, .4)], (2, 7): [dict(det(0, .8), category_id=2)]}
        gt = {(1, 7): [target(0)], (2, 7): []}
        x = g.image_counts(groups, gt, [1, 2], 7, np.array([[.9, np.inf], [.8, .4]]), [])
        np.testing.assert_array_equal(x[0, 0], [1, 1, 1, 0, 0, 0, 1, 1, 0, -1, 1, 1])
        np.testing.assert_array_equal(x[0, 1], 0)
        np.testing.assert_array_equal(x[1, 0], [1, 1, 1, 1, 1, 1, 2, 1, 0, 1, 1, 0])
        np.testing.assert_array_equal(x[1, 1], [0]*6 + [3] + [0]*5)

    @unittest.skipUnless(find_spec('scipy'), 'independent linear assignment requires SciPy')
    def test_audit_replays_eligibility_and_tied_reserve(self):
        gt = {(1, 7): [target(0)]}
        rows = {(1, 7): [det(2), det(0, .3), det(0, .3)]}
        x = g.image_counts(rows, gt, [1], 7, np.array([[.8, np.inf], [.3, .79]]), [0, 1])
        np.testing.assert_array_equal(x[0, 0], [1, 1, 1, 0, 0, 0, 1, 0, 1, -1, 1, 1])

    def test_replay_precisions_and_unweighted_counts(self):
        pair = [(('B', 42, v),) for v in g.ap.VIEWS]
        inputs = [None, None, [7], [1], defaultdict(list, {(1, 7): [target(0)]}),
                  np.array([[1], [2]]), None, None, None, [0]]
        prior = None, {('B', 42): dict(role='B', seed=42)}
        cuts = np.full((2, 5, 2), [.7, .8])
        rows = [det(2, .9), det(0, .5), det(0, .0001)]
        ref = np.zeros((2, 1, 2, 8), dtype=int)
        ref[..., 5] = 1
        def fake(*args, inspect_precision):
            for v in range(2):
                for t in g.triad.TAGS:
                    inspect_precision(v, t, rows, cuts, ref, np.zeros((2, 1, 2), bool))
            values = np.zeros((2, 2, 3, 2, 2, 8))
            values[..., 0, 5] = inputs[5][:, None, None, :]
            return {}, {}, {}, None, None, values, dict(role='B', seed=42)

        with patch.object(g.alt, 'evaluate', fake), patch.object(g.br, 'AUDIT', []):
            result = g.evaluate(pair, inputs, None, None, prior)
            np.testing.assert_array_equal(result[-2][:, 0, 2, 1, 0, 9], [1, 2])
            np.testing.assert_array_equal(result[-2][..., 1, :], 0)
            ref[..., 5] = 0
            with self.assertRaises(ValueError):
                g.evaluate(pair, inputs, None, None, prior)

    def test_report_and_paired_seed_differences(self):
        n = g.ap.DRAWS + 1
        tasks = [((a, s, v),) for a in 'BF' for s in g.ap.SEEDS for v in g.ap.VIEWS]
        inputs = [None, None, range(10), None, None, None, np.full(n, 50)]
        registration = ({'phase': 'p194'}, tasks, inputs, None, None, None, (((((None, 1), 2), 3), 4), 5))

        def fake(pair, *args):
            a, s, _ = pair[0][0]
            data = {(a, s, t): None for t in g.triad.TAGS}
            x = np.zeros((n, 2, 3, 2, 2, len(g.METRICS)))
            if (a, s) == ('B', 42):
                x[:, 1, 2, 1, 1, [0, 5, 9]] = [5, 4, 3]
            return data, data, data, None, None, None, x, dict(role=a, seed=s)

        def summarize(data, n):
            if all(v is None for v in data.values()):
                return next(controls_expected)
            return original(data, n)

        controls_expected = iter([4, 5])
        original = g.box.summarize
        log = StringIO()
        with patch.object(g, 'register', return_value=registration), patch.object(g, 'evaluate', fake), \
                patch.object(g.guard, 'FREEZE') as freeze, patch.object(g.common, 'sha256', return_value='sha'), \
                patch.object(g.box.single, 'summarize', return_value=1), redirect_stdout(log), \
                patch.object(g.box.burden, 'summarize', return_value=2), \
                patch.object(g.box.overlap, 'summarize', return_value=3), \
                patch.object(g.box, 'summarize', side_effect=summarize) as controls:
            g.process('p194', 'report', False)
            report = freeze.call_args.args[1]
            lines = log.getvalue().splitlines()
            self.assertEqual(lines[:-1], [f'VERIFIED p194 {a} {s} {v}' for (a, s, v), in tasks])
            self.assertTrue(lines[-1].startswith('AUDITED p194 '))
            self.assertEqual(len(report['runs']), 6)
            c = report['replacement']['B-F']['mixed_int8']['shifted'][2][1]
            self.assertAlmostEqual(c['point'][9], .1)
            np.testing.assert_allclose(c['percentile_95'], [c['point']] * 2)
            controls.side_effect = lambda data, n: -1
            with self.assertRaises(ValueError):
                g.process('p194', 'report', False)


if __name__ == '__main__':
    unittest.main()
