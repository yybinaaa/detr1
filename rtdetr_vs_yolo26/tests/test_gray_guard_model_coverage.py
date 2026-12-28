from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
from itertools import product
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_guard_model_coverage as g


class ModelCoverageTests(unittest.TestCase):
    def example(self, n=2):
        # Two different images and categories deliberately reuse annotation numbers.
        keys = [(7, 1, 1), (8, 1, 1), (8, 2, 1), (8, 2, 2), (8, 2, 3), (7, 1, 4)]
        snapshots, hits = {}, {}
        yes = np.ones((n, 2), bool)
        for a, s in product('BF', g.ap.SEEDS):
            profile = {k: (False, False) for k in keys}
            events, selected = ({cell: {} for cell in g.CELLS} for _ in range(2))
            groups = {cell: np.zeros((n, 2, 2), bool) for cell in g.CELLS}
            if a == 'B':
                if s == 42:
                    events[1, 2] = dict.fromkeys(keys, yes)
                    groups[1, 2][:, 0] = True
                elif s == 43:
                    events[1, 2][keys[0]] = yes
                else:
                    profile[keys[5]] = True, True
            else:
                if s == 42:
                    profile[keys[2]] = True, True
                    selected[1, 2][keys[2]] = yes
                if s == 43:
                    profile[keys[1]] = True, False
                    profile[keys[3]] = True, True
                    selected[1, 2][keys[3]] = yes
                    events[1, 2][keys[0]] = yes
                    events[1, 2][keys[5]] = yes
                if s == 44:
                    profile[keys[4]] = True, True
                    selected[0, 2][keys[4]] = yes
                    # Same target was also found by another seed, still count it once.
                    profile[keys[2]] = True, True
                    selected[1, 2][keys[2]] = yes
            snapshots[a, s] = profile, events, groups
            hits[a, s] = selected
        return snapshots, hits

    def test_bidirectional_candidate_hit_split_and_explicit_copies(self):
        snapshots, hits = self.example()
        weights = np.array([[1, 1], [0, 2]])
        coverage = g.prepare(snapshots, hits)
        args = snapshots, hits, coverage, [7, 8], weights, [0, 1]
        x = g.measure('B', 42, *args)
        np.testing.assert_array_equal(x[0, 1, 2, 1, 0], [5, 1, 1, 3, 1, 1, 1, -3, 1])
        np.testing.assert_array_equal(x[0, 1, 2, 1, 1], [1, 1, 0, 0, 0, 0, 0, 1, 1])
        np.testing.assert_array_equal(x[1, 1, 2, 1, 0], [8, 0, 2, 6, 2, 2, 2, -8, 0])
        np.testing.assert_array_equal(x[1, 1, 2, :, 1], 0)
        y = g.measure('F', 43, *args)
        np.testing.assert_array_equal(y[0, 1, 2, 1, 0], [2, 1, 0, 1, 0, 0, 1, 0, 1])
        unique = g.unique_targets(snapshots, coverage)
        self.assertEqual(len(unique), 12)
        self.assertEqual(unique[-1], dict(view='shifted', precision='mixed', policy=1, intersection=1,
                                         B=dict(no_seed=5, no_model=1), F=dict(no_seed=2, no_model=1)))

    def test_strict_prefix_ties_duplicate_and_empty_solution(self):
        targets = [dict(image_id=7, category_id=1, id=i, bbox=[x, 0, 10, 10]) for i, x in enumerate([0, 30])]
        gt = defaultdict(list, {(1, 7): targets})
        inputs = [None, None, [7], [1], gt, None, None, None, None, [3]]
        rows = [dict(t, score=.8) for t in [targets[0], *targets]]
        grid = np.full((2, 5, 2), np.inf)
        grid[0, 3] = [.8, .81]
        records = {cell: (g.triad.identity.detections(rows), grid, None, None) for cell in g.CELLS}
        selected = g.strict_hits(records, inputs, [0, 1])
        self.assertEqual(len(selected[1, 2]), 2)
        for hit in selected[1, 2].values():
            np.testing.assert_array_equal(hit, [[True, False], [False, False]])
        del records[0, 1]
        with self.assertRaises(ValueError):
            g.strict_hits(records, inputs, [0])

    def test_inconsistent_models(self):
        snapshots, hits = self.example()
        hits['F', 44][0, 1][7, 1, 1] = np.ones((2, 2), bool)
        with self.assertRaises(ValueError):
            g.prepare(snapshots, hits)
        snapshots, hits = self.example()
        del snapshots['F', 43][0][8, 1, 1]
        with self.assertRaises(ValueError):
            g.prepare(snapshots, hits)
        del snapshots['F', 43]
        with self.assertRaises(ValueError):
            g.prepare(snapshots, hits)

    def test_frozen_parent_and_bootstrap_indexing(self):
        info = dict(seed_coverage_metrics=g.seed.METRICS, box_sets=g.box.SETS, audit_indices=[0, 999, 1999])
        with patch.object(g.seed, 'register', return_value=(info,)), patch.object(g.guard, 'FREEZE'), \
                patch.object(g.triad, 'upstream', return_value=(info.copy(), 'digest')):
            reg = g.register('p208')[0]
            self.assertEqual((reg['parent'], reg['parent_sha256']), ('p205', 'digest'))
            info['audit_indices'] = [0, 1, 1000, 2000]
            with self.assertRaises(ValueError):
                g.register('p208')

    def test_full_summary_and_control_rejection(self):
        n = g.ap.DRAWS + 1
        snapshots, hits = self.example(n)
        weights = np.ones((n, 2), np.int32)
        inputs = [None, None, [7, 8], None, None, weights]
        rows = [dict(role=a, seed=s) for a, s in snapshots]
        controls = {(a, s): g.seed.measure(s, {k: snapshots[a, k] for k in g.ap.SEEDS},
                                           inputs[2], weights, g.br.AUDIT) for a, s in snapshots}
        ref = dict(runs=[r.copy() for r in rows], seed_coverage=g.box.summarize(controls, 2))

        def replay(phase, registration, collect):
            for key in hits:
                collect(key, hits[key])
            return [r.copy() for r in rows], snapshots, controls

        with patch.object(g, 'register', return_value=({'phase': 'p208'}, (None, None, inputs), ref)), \
                patch.object(g, 'strict_hits', side_effect=lambda h, *_: h), patch.object(g.seed, 'replay', replay), \
                patch.object(g.guard, 'FREEZE') as freeze, patch.object(g.common, 'sha256', return_value='ok'), \
                redirect_stdout(StringIO()):
            g.process('p208', 'report', False)
            summary = freeze.call_args.args[1]
            c = summary['model_coverage']['B']['mixed']['shifted'][1][0]
            self.assertAlmostEqual(c['point'][7], -2 / 6)
            np.testing.assert_allclose(c['percentile_95'], [c['point']] * 2)
            ref['seed_coverage'] = {}
            with self.assertRaisesRegex(ValueError, 'intervals'):
                g.process('p208', 'report', False)


if __name__ == '__main__':
    unittest.main()
