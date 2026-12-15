import itertools
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_class_floor as floor

alloc = floor.allocation


def ranked(rows):
    return alloc.cut.Ranked({i: (events, {}) for i, events in enumerate(rows)})


class ClassFloorTests(unittest.TestCase):
    def test_phase_order(self):
        self.assertEqual(floor.PLANS, {'p76': 'p73', 'p77': 'p74', 'p78': 'p75'})

    def test_required_costs_reserved_from_joint_budget(self):
        a = ranked([[(.99, 'fp', 1), (.8, 'tp', 1)]])
        b = ranked([[(.7, 'fp', 2), (.3, 'tp', 2), (.2, 'tp', 2)]])
        w = np.array([1])
        self.assertEqual(alloc.allocate([a, b], w), [None, .2])
        self.assertEqual(alloc.allocate([a, b], w, [1, 0]), [.8, None])
        with self.assertRaisesRegex(ValueError, 'joint FP budget'):
            alloc.allocate([a, b], w, [1, 1])
        with self.assertRaisesRegex(ValueError, 'Unreachable'):
            alloc.allocate([a, b], w, [2, 0])

    def test_floor_fits_match_exhaustive_feasible_search(self):
        rng = np.random.default_rng(760)
        for _ in range(60):
            w = rng.multinomial(5, [.2] * 5)
            raw = [[[(rng.integers(1, 6) / 6, rng.choice(['tp', 'fp']), c) for _ in range(3)]
                    for i in range(5)] for c in range(3)]
            streams = list(map(ranked, raw))
            expanded = [[(s, k) for i, row in enumerate(data) for _ in range(w[i]) for s, k, _ in row]
                        for data in raw]
            global_rule = alloc.op.errors.budget_threshold(sum(expanded, []), 5)

            def score(data, rule):
                keep = [k for s, k in data if rule is not None and s >= rule]
                return keep.count('tp'), -keep.count('fp')

            minimum = [score(data, global_rule)[0] for data in expanded]
            chosen = alloc.allocate(streams, w, minimum)
            options = [[score(data, x) for x in {None, *(s for s, k in data)}] for data in expanded]
            best = max((sum(tp), sum(fp)) for trial in itertools.product(*options)
                       for tp, fp in [zip(*trial)] if -sum(fp) <= 5 and np.all(np.array(tp) >= minimum))
            actual = [score(data, x) for data, x in zip(expanded, chosen)]
            self.assertTrue(all(hit >= lo for (hit, _), lo in zip(actual, minimum)))
            self.assertEqual(tuple(map(sum, zip(*actual))), best)
            self.assertEqual(alloc.allocate(streams, w), alloc.allocate(streams, w, [0, 0, 0]))

    def test_held_and_shifted_scores_do_not_change_training_floor(self):
        raw = [[(.7, 'tp', 0), (.5, 'fp', 0)] for i in range(10)]
        labels = np.arange(10) % 5
        weights = np.ones((1, 10), dtype=int)
        original = ranked(raw)
        _, first = alloc.compute([[original], [original]], labels, weights, reference=original)
        raw[0] = [(.99, 'fp', 0)] * 80
        raw[5] = [(.1, 'tp', 0)] * 30
        changed = ranked(raw)
        _, second = alloc.compute([[changed], [ranked([[]] * 10)]], labels, weights, reference=changed)
        self.assertEqual(first[0], second[0])

    def test_class_denominator_changes_each_draw(self):
        positives = np.ones((2001, 2), dtype=int) * [10, 20]
        positives[1:, 0] = 5
        counts = np.ones((2001, 2, 2), dtype=int)
        first, second = floor.class_intervals([counts] * 3, positives, 4)
        self.assertEqual(first['point'], [10., .25])
        self.assertEqual(first['percentile_95'], [[20., .25]] * 2)
        self.assertEqual(second['point'], [5., .25])

    def test_deltas_are_paired_with_both_references(self):
        raw = np.zeros((2001, 3, 2, 2), dtype=int)
        raw[:, :, :, 0] = np.arange(2001)[:, None, None]
        raw[:, 1, :, 0] += 6
        raw[:, 2, :, 0] += 4
        data = {(a, s, t): raw for a in floor.ap.ROLES for s in floor.ap.SEEDS for t in floor.ap.TAGS}
        result = floor.summarize(data, np.full((2001, 2), [2., 4.]))['int8']['B']['shifted']
        self.assertEqual(result['vs_allocated']['percentile_95'], [[-1., 0.]] * 2)
        self.assertEqual(result['vs_locked']['percentile_95'], [[2., 0.]] * 2)


if __name__ == '__main__':
    unittest.main()
