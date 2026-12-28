from contextlib import redirect_stdout
from io import StringIO
from itertools import product
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_guard_alignment as g


class AlignmentTests(unittest.TestCase):
    def test_translation_only_and_resize_only(self):
        gt = [0, 0, 10, 10]
        np.testing.assert_allclose(g.bounds([2, 0, 10, 10], gt), [1, 10/14])
        np.testing.assert_allclose(g.bounds([2, 0, 6, 10], gt), [.6, 1])

    def test_threshold_boundary_and_nonpositive_sizes(self):
        self.assertEqual(g.bounds([1, 0, 6, 8], [0, 0, 8, 8]), (.75, 1.))
        self.assertEqual(g.bounds([2, 0, 12, 12], [0, 0, 12, 12]), (1., .75))
        with self.assertRaises(ValueError):
            g.bounds([0, 0, 0, 10], [0, 0, 8, 8])

    def test_fixed_center_bound_covers_asymmetric_and_exterior_centers(self):
        gt = [3, 4, 10, 6]
        for dx, dy in product((-10, -3, 0, .25, 5), (-5, 0, 1, 3)):
            x, y = 8+dx, 7+dy
            box = [x-4, y-2, 8, 4]
            t, s = g.bounds(box, gt)
            np.testing.assert_allclose([t, s], g.direct(box, gt))
            for w, h in product(range(1, 32), range(1, 18)):
                self.assertLessEqual(g.box.errors.iou([x-w/2, y-h/2, w, h], gt), s + 1.e-12)

    def test_original_row_survives_score_ties(self):
        gt = [dict(id=3, category_id=1, image_id=7, bbox=[0, 0, 10, 10])]
        rows = [dict(score=.8, category_id=1, image_id=7, bbox=[x, 0, 10, 10]) for x in (2, 0)]
        cuts = np.array([[.8, .9], [.7, .8]])
        self.assertEqual(g.trace(gt, rows, cuts, [0, 1]), {3: (.8, True, False)})
        self.assertFalse(g.trace(gt, rows[::-1], cuts, [0, 1]))
        gt[0]['ignore'] = 1
        self.assertFalse(g.trace(gt, rows, cuts, [0, 1]))

    def test_independent_geometry_rejects_changed_bound(self):
        with patch.object(g, 'direct', return_value=(.4, .7)), self.assertRaisesRegex(ValueError, 'bound'):
            g.trace([dict(id=1, category_id=1, image_id=7, bbox=[0, 0, 10, 10])],
                    [dict(score=.8, category_id=1, image_id=7, bbox=[2, 0, 10, 10])],
                    np.array([[.7, .9]]), [0])

    def fixture(self, n=2):
        weights = np.ones((n, 2), np.int32)
        weights[1] = [2, 0]
        inputs = [None, None, [7, 8], [1], {}, weights, None, None, None, [0, 1]]
        grid = np.full((n, 2, 2), .7)
        grid[1, :, 1] = .9
        events = {c: {} for c in g.model.CELLS}
        groups = {c: np.zeros((n, 2, 2), bool) for c in g.model.CELLS}
        groups[1, 2][:, 0] = True
        panels = {c: ({}, grid) for c in g.model.CELLS}
        profile = {}
        for j, (a, b) in enumerate(product((True, False), repeat=2)):
            key = 7+j%2, 1, j
            panels[1, 2][0][key] = (.8, a, b)
            events[1, 2][key] = grid[:, j%2] <= .8
            profile[key] = (False, False)
        coverage = {'B': profile, 'F': profile.copy()}
        return (profile, events, groups), coverage, panels, inputs

    def test_collect_keeps_image_category_target_and_fold(self):
        _, _, panels, inputs = self.fixture()
        grid = panels[1, 2][1]
        inputs[4][1, 8] = [dict(id=4, category_id=1, image_id=8, bbox=[0, 0, 10, 10])]
        rows = [dict(score=.8, category_id=1, image_id=8, bbox=[2, 0, 10, 10])]
        entries, saved = g.collect({(1, 2): ({(1, 8): rows}, grid, None, None)}, inputs, [0, 1])[1, 2]
        self.assertEqual(entries, {(8, 1, 4): (.8, True, False)})
        self.assertIs(saved, grid)

    def test_partitions_and_image_copies(self):
        x = g.measure(*self.fixture(), [0, 1])[:, 1, 2]
        np.testing.assert_array_equal(x[0, 0, 0], [4, 2, 2, 1, 1, 1, 1, 0])
        np.testing.assert_array_equal(x[0, 1, 1], [2, 1, 2, 0, 1, 1, 0, 0])
        np.testing.assert_array_equal(x[1, 0, 1], 2*x[0, 1, 1])
        self.assertFalse(x[1, 1].any())

    def test_excludes_other_model_coverage_and_rejects_mask_change(self):
        snap, coverage, panels, inputs = self.fixture()
        coverage['F'][7, 1, 0] = True, False
        x = g.measure(snap, coverage, panels, inputs, [0, 1])
        np.testing.assert_array_equal(x[0, 1, 2, 0, 0], [3, 1, 1, 1, 1, 0, 1, -1])
        snap[1][1, 2][8, 1, 1][1, 0] = False
        with self.assertRaisesRegex(ValueError, 'score mask'):
            g.measure(snap, coverage, panels, inputs, [0, 1])

    def test_link_to_upstream_phase(self):
        info = dict(model_coverage_metrics=g.model.METRICS, ious=[.5, .75])
        parent = dict(info, unique_targets=[{}]*12)
        with patch.object(g.model, 'register', return_value=(info, (), {})), patch.object(g.guard, 'FREEZE'), \
                patch.object(g.model.triad, 'upstream', return_value=(parent, 'digest')):
            self.assertEqual(g.register('p212')[0]['parent'], 'p208')
            parent['unique_targets'].pop()
            with self.assertRaises(ValueError):
                g.register('p212')

    def test_summary_and_rejection_of_different_control(self):
        snap, coverage, panels, inputs = self.fixture(g.model.ap.DRAWS+1)
        keys = list(product('BF', g.model.ap.SEEDS))
        snapshots = dict.fromkeys(keys, snap)
        rows = [dict(role=a, seed=s) for a, s in keys]
        d = g.measure(snap, coverage, panels, inputs, g.br.AUDIT)[..., 0]
        counts = np.zeros((*d.shape, 9), np.int64)
        counts[..., 1] = d
        controls = dict.fromkeys(keys, counts)
        parent = dict(runs=rows, model_coverage=g.box.summarize(controls, 2),
                      unique_targets=g.model.unique_targets(snapshots, coverage))

        def replay(phase, registration, previous, inspect):
            for key in keys:
                inspect(key, {})
            return [r.copy() for r in rows], snapshots, coverage, controls

        with patch.object(g, 'register', return_value=({}, (None, None, inputs), {}, parent)), \
                patch.object(g, 'collect', return_value=panels), patch.object(g.model, 'replay', replay), \
                patch.object(g.guard, 'FREEZE') as freeze, patch.object(g.common, 'sha256', return_value='ok'), \
                redirect_stdout(StringIO()):
            g.process('p212', 'report', False)
            cell = freeze.call_args.args[1]['alignment']['B']['mixed']['shifted'][1][0]
            self.assertEqual(cell['point'][0], 2.)
            self.assertEqual(cell['point'][7], 0.)
            parent['unique_targets'] = []
            with self.assertRaisesRegex(ValueError, 'control'):
                g.process('p212', 'report', False)


if __name__ == '__main__':
    unittest.main()
