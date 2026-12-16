from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_guard_boundary as g


def box(x=1, score=.5, image=1):
    return dict(bbox=[x, 2, 6, 4], score=score, image_id=image, category_id=1)


class BoundaryTests(unittest.TestCase):
    def test_center_clamped_in_two_dimensions(self):
        self.assertEqual(g.constrain([-1, 9, 6, 4], (10, 12), 'X'), [0, 8, 6, 4])
        self.assertEqual(g.constrain([6, -1, 6, 4], (10, 12), 'X'), [4, 0, 6, 4])

    def test_size_limited_symmetrically(self):
        for raw, expected in [([-1, 9, 6, 4], [0, 10, 4, 2]), ([6, -1, 6, 4], [8, 0, 2, 2])]:
            bounded = g.constrain(raw, (10, 12), 'W')
            self.assertEqual(bounded, expected)
            self.assertEqual(g.geometry.center(raw), g.geometry.center(bounded))
        self.assertEqual(g.constrain([-1, 4, 6, 4], (10, 12), 'W'), [0, 4, 4, 4])

    def test_identity_within_tolerance_and_invalid_mode(self):
        for mode in ('X', 'W'):
            for x in (0, -1e-7, 4, 4.0000001):
                b = box(x)['bbox']
                self.assertIs(g.constrain(b, (10, 6), mode), b)
        with self.assertRaises(ValueError):
            g.constrain(box()['bbox'], (10, 12), 'C')
        with self.assertRaises(ValueError):
            g.constrain([-5, 0, 6, 4], (10, 12), 'W')

    def test_projection_does_not_modify_source_or_unmatched(self):
        rows = [box(-1), box(1), box(-1)]
        raw = deepcopy(rows)
        for mode in ('X', 'W'):
            out, affected = g.project(rows, {0: 1, 1: 2}, {1: (10, 12)}, mode)
            self.assertEqual(rows, raw)
            self.assertEqual(affected, {0})
            self.assertIs(out[1], rows[1])
            self.assertIs(out[2], rows[2])
            self.assertEqual(dict(out[0], bbox=rows[0]['bbox']), rows[0])

    def test_active_sets_use_scores_inclusive_and_separate_folds(self):
        rows = [box(), box(score=.49), box(score=1, image=2), box(), box(image=3)]
        ex = g.exposure(rows, {0: 3, 1: 4, 2: 0, 4: 1}, {'X': {0, 1, 2}, 'W': {0, 4}},
                        {1: .5, 2: None, 3: .4})
        self.assertEqual(ex, dict(active=3, paired=2, X=1, W=2, both=1, images=2))

    def test_signed_difference_of_differences(self):
        self.assertEqual(g.MODES, ['I', 'X', 'W', 'Xb', 'Wb'])
        self.assertEqual(len(g.CONTRASTS), 9)
        panel = np.array([2, 0, 3, 3, 4])
        contrasts = {k: panel @ v for k, v in g.CONTRASTS.items()}
        self.assertEqual(contrasts['Wb_minus_Xb'], 1)
        self.assertEqual(contrasts['boundary_effect'], -2)
        self.assertEqual(contrasts['boundary_effect'], contrasts['Wb_minus_W'] - contrasts['Xb_minus_X'])
        self.assertEqual(contrasts['boundary_effect'], contrasts['Wb_minus_Xb'] + contrasts['X_minus_W'])
        for v in g.CONTRASTS.values():
            self.assertEqual(sum(v), 0)


if __name__ == '__main__':
    unittest.main()
