import itertools
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_class_budget as alloc


def ranked(events):
    return alloc.cut.Ranked({i: (ev, {}) for i, ev in enumerate(events)})


class AllocationTests(unittest.TestCase):
    def test_design(self):
        self.assertEqual(alloc.PLANS, {'p73': 'p70', 'p74': 'p71', 'p75': 'p72'})
        self.assertEqual(alloc.AUDIT, [0, 1, 1000, 2000])

    def test_frontier_excludes_held_scores_and_overshooting_tie(self):
        s = ranked([[(.7, 'tp', 1), (.6, 'tp', 1)] + [(.6, 'fp', 1)] * 40, [(.8, 'tp', 1)]])
        cost, hit, th = alloc.frontier(s, np.array([1, 0]), 1)
        self.assertEqual((cost.tolist(), hit.tolist(), th), ([0], [1], [.7]))
        self.assertEqual(alloc.allocate([s], np.array([0, 2])), [.8])

    def test_no_training_hits_results_in_silence(self):
        streams = [ranked([[], []]), ranked([[(.8, 'fp', 1)], [(.7, 'tp', 1)]])]
        self.assertEqual(alloc.allocate(streams, np.array([2, 0])), [None, None])

    def test_knapsack_matches_exhaustive_score_search(self):
        rng = np.random.default_rng(733)
        for _ in range(64):
            w = rng.multinomial(5, [.2] * 5)
            raw = [[[(rng.integers(1, 5) / 5, rng.choice(['tp', 'fp']), c) for _ in range(4)]
                    for i in range(5)] for c in range(3)]
            streams = list(map(ranked, raw))
            chosen = alloc.allocate(streams, w)
            expanded = [[(s, k) for i, events in enumerate(data) for _ in range(w[i]) for s, k, _ in events]
                        for data in raw]
            def count(events, threshold):
                active = [k for s, k in events if threshold is not None and s >= threshold]
                return active.count('tp'), -active.count('fp')
            options = [[None, *sorted({s for s, k in e}, reverse=True)] for e in expanded]
            outcomes = [[count(e, x) for x in cuts] for e, cuts in zip(expanded, options)]
            feasible = [(sum(x), sum(y)) for triplet in itertools.product(*outcomes)
                        for x, y in [zip(*triplet)] if -sum(y) <= 5]
            actual = [count(e, t) for e, t in zip(expanded, chosen)]
            self.assertEqual(tuple(map(sum, zip(*actual))), max(feasible))
            self.assertTrue(all(t in choices for t, choices in zip(chosen, options)))

    def test_tie_break_prefers_less_spend_in_last_class(self):
        first = ranked([[(.9, 'fp', 0), (.7, 'tp', 0)]])
        second = ranked([[(.8, 'fp', 1), (.6, 'tp', 1)]])
        self.assertEqual(alloc.allocate([first, second], np.array([1])), [.7, None])

    def test_holdout_does_not_set_rules(self):
        ev = [[(.9 - i / 20, 'tp', 0)] for i in range(10)]
        native = [ranked(ev)]
        shifted = [ranked([[]] * 10)]
        labels = np.arange(10) % 5
        w = np.ones((1, 10), dtype=int)
        counts, rules = alloc.compute([native, shifted], labels, w)
        self.assertEqual(counts[0, 1].sum(), 0)
        self.assertEqual(rules[4], [.9 - 8 / 20])
        ev[9] = [(.02, 'tp', 0)] * 50
        other, new = alloc.compute([[ranked(ev)], native], labels, w)
        self.assertEqual(new[4], rules[4])
        self.assertNotEqual(new[3], rules[3])
        self.assertGreater(other[0, 1].sum(), 0)

    def test_reject_stale_cache(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'counts.npz'
            block = np.zeros((2001, 2, 2, 2), dtype=np.int64)
            np.savez(path, binding='old', counts=block, sha256=alloc.digest(block))
            with self.assertRaisesRegex(ValueError, 'Invalid allocation'):
                alloc.cached(path, [], None, np.ones((2001, 5)), np.ones((2001, 2)), 'new', 'report')

    def test_deltas_are_paired_before_quantiles(self):
        x = np.zeros((2001, 2, 2, 2), dtype=np.int64)
        x[:, :, :, 0] = np.arange(2001)[:, None, None]
        data = {(a, s, t): x.copy() for a in alloc.ap.ROLES for t in alloc.ap.TAGS for s in alloc.ap.SEEDS}
        for s in alloc.ap.SEEDS:
            data['B', s, 'int8'][:, 1, 1] += [s - 41, -1]
        result = alloc.summarize(data, np.full((2001, 2), [2., 10.]))['int8']
        self.assertEqual(result['BF']['shifted']['point'][0], 1.)
        np.testing.assert_allclose(result['B']['shifted']['delta']['percentile_95'], [[1., -.1]] * 2)


if __name__ == '__main__':
    unittest.main()
