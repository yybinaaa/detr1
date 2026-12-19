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
from quant import gray_guard_joint_coverage as g


def det(x, score=.8):
    return dict(category_id=1, image_id=7, score=score, bbox=[x, 0, 10, 10])


def target(x, gid=1, **kwargs):
    return dict(category_id=1, image_id=7, id=gid, bbox=[x, 0, 10, 10], **kwargs)


class JointCoverageTests(unittest.TestCase):
    def test_all_six_list_patterns(self):
        for pattern in product((False, True), repeat=6):
            here, other = pattern[:3], pattern[3:]
            for t in range(3):
                if here[t]:
                    with self.assertRaises(ValueError):
                        g.features(here, other, t)
                    continue
                flags = g.features(here, other, t)
                self.assertEqual(len(flags), 16)
                self.assertEqual(flags[0], 1)
                self.assertEqual(sum(flags[1:5]), 1)
                self.assertEqual(flags[1 + int(any(other)) + 2*int(any(here))], 1)
                np.testing.assert_array_equal(flags[5:11], pattern)
                self.assertEqual(flags[11], int(other[t] and not any(here)))
                np.testing.assert_array_equal(flags[12:15], np.array(here) * (sum(here) == 1))
                self.assertEqual(flags[15], 1 if not any(pattern) else -1)

    def test_uncovered_id_and_high_score_only_in_other_view(self):
        gts = [target(0, 11), target(40, 22)]
        groups = defaultdict(list, {(1, 2): [det(2, .8), det(42, .7)], (0, 2): [det(40, .95)],
                                    (1, 0): [det(0, .001)], (0, 1): [det(0)]})
        expected = g.audit_prefix(gts, groups, 1, 2, .7)
        self.assertEqual(set(expected), {11, 22})
        self.assertEqual(expected[11][4], 1)
        self.assertEqual(expected[11][12], 1)
        self.assertEqual(expected[22][2], 1)
        self.assertEqual(expected[22][11], 1)
        self.assertEqual(g.audit_prefix(gts, groups, 1, 2, .8), {11: expected[11]})
        self.assertEqual(g.audit_prefix(gts, groups, 1, 2, .81), {})
        groups[1, 2].append(det(0, .05))
        self.assertEqual(set(g.audit_prefix(gts, groups, 1, 2, .7)), {22})

    def test_ignore_crowd_class_boundary_and_global_ties(self):
        groups = defaultdict(list, {(0, 0): [det(2)]})
        for labels in [dict(ignore=1), dict(iscrowd=1)]:
            self.assertFalse(g.audit_prefix([target(0, **labels)], groups, 0, 0, .8))
        other = dict(det(0), category_id=2)
        for rows, expected in [([other]*300+[det(0)], 1), ([other]*299+[det(0)], 0),
                               ([det(0, .00099)], 1), ([det(0, .001)], 0)]:
            groups[0, 1] = g.triad.identity.detections(rows)[1, 7]
            flags = g.audit_prefix([target(0)], groups, 0, 0, .8)[1]
            self.assertEqual(flags[1], expected)
        groups[0, 1] = [dict(det(0), bbox=[0, 0, 7.5, 10])]
        self.assertEqual(g.audit_prefix([target(0)], groups, 0, 0, .8)[1][6], 1)

    def test_replay_across_six_lists_and_original_fold(self):
        pair = [(('B', 42, v),) for v in g.ap.VIEWS]
        inputs = [None, None, [7], [1], defaultdict(list, {(1, 7): [target(0)]}),
                  np.array([[1], [2]]), None, None, None, [3]]
        prior = None, {('B', 42): dict(role='B', seed=42)}
        cuts = np.full((2, 5, 2), .99)
        cuts[:, 3] = [[.7, .8], [.8, .9]]
        ref = np.zeros((2, 1, 2, 8), dtype=int)
        ref[:, 0, :, 4] = [[1, 1], [1, 0]]

        def fake(*args, inspect_precision):
            for v in range(2):
                for t in reversed(g.triad.TAGS):
                    anchor = v == 1 and t == 'mixed'
                    rows = [det(2, .8)] if anchor else [det(0, .01)] if v == 0 else []
                    inspect_precision(v, t, rows, cuts, ref if anchor else ref*0, np.ones((2, 1, 2), bool))
            values = np.zeros((2, 2, 3, 2, 2, 8))
            values[:, 1, 2, :, :, 4] = np.array([[1, 1], [2, 0]])[:, :, None]
            return {}, {}, {}, None, None, values, None, dict(role='B', seed=42)

        with patch.object(g.rep, 'evaluate', fake), patch.object(g.br, 'AUDIT', [0, 1]):
            result = g.evaluate(pair, inputs, None, None, prior)[-2]
            np.testing.assert_array_equal(result[:, 1, 2, :, 0, 2], [[1, 1], [2, 0]])
            np.testing.assert_array_equal(result[:, 1, 2, :, 1, 15], [[-1, -1], [-2, 0]])
            ref[1, 0, 1, 4] = 1
            with self.assertRaises(ValueError):
                g.evaluate(pair, inputs, None, None, prior)

    def test_missing_lists_are_rejected(self):
        with self.assertRaises(ValueError):
            g.measure([None, None, [], [], {}], {}, np.ones((2, 1)), [])

    def test_report_and_paired_seed_differences(self):
        n = g.ap.DRAWS + 1
        tasks = [((a, s, v),) for a in 'BF' for s in g.ap.SEEDS for v in g.ap.VIEWS]
        inputs = [None, None, range(10), None, None, None, np.full(n, 50)]
        registration = ({'phase': 'p198'}, tasks, inputs, None, None, None, ((((((None, 1), 2), 3), 4), 5), 6))

        def fake(pair, *args):
            a, s, _ = pair[0][0]
            data = {(a, s, t): None for t in g.triad.TAGS}
            x = np.zeros((n, 2, 3, 2, 2, len(g.METRICS)))
            if (a, s) == ('B', 42):
                x[:, 1, 2, 1, 1, [0, 1, 15]] = [5, 4, 3]
            return data, data, data, None, None, None, None, x, dict(role=a, seed=s)

        def summarize(data, n):
            if all(v is None for v in data.values()):
                return next(controls_expected)
            return original(data, n)

        controls_expected = iter([4, 5, 6])
        original = g.box.summarize
        log = StringIO()
        with patch.object(g, 'register', return_value=registration), patch.object(g, 'evaluate', fake), \
                patch.object(g.guard, 'FREEZE') as freeze, patch.object(g.common, 'sha256', return_value='sha'), \
                patch.object(g.box.single, 'summarize', return_value=1), redirect_stdout(log), \
                patch.object(g.box.burden, 'summarize', return_value=2), \
                patch.object(g.box.overlap, 'summarize', return_value=3), \
                patch.object(g.box, 'summarize', side_effect=summarize) as controls:
            g.process('p198', 'report', False)
            report = freeze.call_args.args[1]
            lines = log.getvalue().splitlines()
            self.assertEqual(lines[:-1], [f'VERIFIED p198 {a} {s} {v}' for (a, s, v), in tasks])
            self.assertTrue(lines[-1].startswith('AUDITED p198 '))
            self.assertEqual(len(report['runs']), 6)
            c = report['joint']['B-F']['mixed_int8']['shifted'][2][1]
            self.assertAlmostEqual(c['point'][15], .1)
            np.testing.assert_allclose(c['percentile_95'], [c['point']] * 2)
            controls.side_effect = lambda data, n: -1
            with self.assertRaises(ValueError):
                g.process('p198', 'report', False)


if __name__ == '__main__':
    unittest.main()
