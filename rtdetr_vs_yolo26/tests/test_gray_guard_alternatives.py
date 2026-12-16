from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_guard_alternatives as g


def det(x, score=.8):
    return dict(category_id=1, image_id=7, score=score, bbox=[x, 0, 10, 10])


def target(x, gid=1, **kwargs):
    return dict(category_id=1, image_id=7, id=gid, bbox=[x, 0, 10, 10], **kwargs)


class AlternativeTests(unittest.TestCase):
    def compare(self, gt, rows, cut, expected):
        cuts = np.array([[cut, np.inf], [cut, cut]])
        values = g.trace(gt, rows, cuts)
        np.testing.assert_array_equal(values[0, 0], expected)
        np.testing.assert_array_equal(values[0, 1], 0)
        for i in range(2):
            for j in range(2):
                np.testing.assert_array_equal(values[i, j], g.direct(gt, rows, cuts[i, j]))

    def test_alternative_is_below_cutoff_or_replaces_original(self):
        gt = [target(0)]
        rows = [det(2, .9), det(0, .7)]
        self.compare(gt, rows, .8, [1, 0, 0, 0, 0, 1, 0, -1])
        self.compare(gt, rows, .7, [1, 0, 0, 1, 0, 0, 0, 0])
        self.compare(gt, rows, .91, [0]*8)
        self.compare(gt, [det(2), det(0)], .8, [1, 0, 0, 1, 0, 0, 0, 0])
        self.compare(gt, [det(0), det(2)], .8, [0]*8)

    def test_strict_candidate_assigned_to_another_target(self):
        gt = [target(0), target(1, 2)]
        # The second box is also eligible for target 1, but prefers target 2.
        self.compare(gt, [det(-2, .9), det(1)], .8, [1, 0, 0, 0, 0, 0, 1, -1])

    def test_other_target_is_occupied_even_with_tied_scores(self):
        gt = [target(0), target(2, 2), target(3, 3)]
        rows = [det(-2), det(0), det(0)]
        self.compare(gt, rows, .8, [1, 1, 0, 1, 1, 0, 0, 1])

    def test_no_candidate_ignored_crowd_and_exact_boundary(self):
        self.compare([target(0)], [det(2)], .8, [1, 0, 0, 0, 1, 0, 0, 1])
        for flag in ('ignore', 'iscrowd'):
            self.compare([target(0), target(2, 2, **{flag: 1})], [det(2)], .8, [0]*8)
        self.compare([], [det(0)], .8, [0]*8)
        g0, d = target(0), det(1)
        g0['bbox'][2] = d['bbox'][2] = 7
        self.compare([g0], [d], .8, [0]*8)

    def test_reuse_transition_controls_after_global_score_filter(self):
        inputs = [None, None, [7], [1], defaultdict(list, {(1, 7): [target(0)]}),
                  np.ones((2, 1), dtype=int), None, None, None, [0]]
        cuts = np.full((2, 5, 2), [.7, .8])
        rows = [det(2, .9), det(0, .0001), dict(det(0), category_id=2)]
        key = 'B', 42
        ref = np.zeros((2, 1, 2, 12), dtype=int)
        ref[..., 1] = 1
        boxes = np.zeros((2, 2, 3, 2, 2, 12), dtype=int)
        boxes[..., 0, 1] = 1
        pair = [((*key, v),) for v in g.ap.VIEWS]
        def fake(*args, inspect_view):
            for v, task in enumerate(pair):
                inspect_view(v, task, {(*key, t): cuts for t in g.triad.TAGS},
                             {t: ref for t in g.triad.TAGS}, np.zeros((2, 1, 2), dtype=bool))
            return {}, {}, {}, None, boxes, dict(role='B', seed=42)
        with patch.object(g.box, 'evaluate', fake), patch.object(g.br, 'AUDIT', [0, 1]), \
                patch.object(g.box.gr, 'predictions', return_value=[(t, rows) for t in g.triad.TAGS]):
            prior = None, {key: dict(role='B', seed=42)}
            z = g.evaluate(pair, inputs, None, None, prior)[-2]
            np.testing.assert_array_equal(z[..., 0, 7], 1)
            np.testing.assert_array_equal(z[..., 1, :], 0)
            ref[..., 1] = 2
            with self.assertRaises(ValueError):
                g.evaluate(pair, inputs, None, None, prior)

    def test_report_and_paired_seed_differences(self):
        n = g.ap.DRAWS + 1
        tasks = [((a, s, v),) for a in 'BF' for s in g.ap.SEEDS for v in g.ap.VIEWS]
        inputs = [None, None, range(10), None, None, None, np.full(n, 50)]
        registration = ({'phase': 'p191'}, tasks, inputs, None, None, None, ((((None, 1), 2), 3), 4))

        def fake(pair, *args):
            a, s, _ = pair[0][0]
            data = {(a, s, t): None for t in g.triad.TAGS}
            x = np.zeros((n, 2, 3, 2, 2, len(g.METRICS)))
            if (a, s) == ('B', 42):
                x[:, 1, 2, 1, 1, [4, 5, 7]] = [4, 1, 3]
            return data, data, data, None, None, x, dict(role=a, seed=s)

        def summarize(data, n):
            if all(v is None for v in data.values()):
                return 4
            return original(data, n)

        original = g.box.summarize
        log = StringIO()
        with patch.object(g, 'register', return_value=registration), patch.object(g, 'evaluate', fake), \
                patch.object(g.guard, 'FREEZE') as freeze, patch.object(g.common, 'sha256', return_value='sha'), \
                patch.object(g.box.single, 'summarize', return_value=1), redirect_stdout(log), \
                patch.object(g.box.burden, 'summarize', return_value=2), \
                patch.object(g.box.overlap, 'summarize', return_value=3), \
                patch.object(g.box, 'summarize', side_effect=summarize) as controls:
            g.process('p191', 'report', False)
            report = freeze.call_args.args[1]
            lines = log.getvalue().splitlines()
            self.assertEqual(lines[:-1], [f'VERIFIED p191 {a} {s} {v}' for (a, s, v), in tasks])
            self.assertTrue(lines[-1].startswith('AUDITED p191 '))
            self.assertEqual(len(report['runs']), 6)
            c = report['alternatives']['B-F']['mixed_int8']['shifted'][2][1]
            self.assertAlmostEqual(c['point'][7], .1)
            np.testing.assert_allclose(c['percentile_95'], [c['point']] * 2)
            controls.side_effect = lambda data, n: -1
            with self.assertRaises(ValueError):
                g.process('p191', 'report', False)


if __name__ == '__main__':
    unittest.main()
