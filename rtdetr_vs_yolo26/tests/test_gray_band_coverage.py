import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_band_coverage as c


def box(label=1, x=0., score=.9):
    return dict(category_id=label, bbox=[x, 0., 10., 10.], image_id=1, score=score)


class CoverageTests(unittest.TestCase):
    def test_plan(self):
        self.assertEqual(c.PLANS, {'p103': 'p96', 'p104': 'p97', 'p105': 'p98'})
        self.assertEqual(c.ap.TAGS, ('fp16', 'int8'))

    def test_missing_candidates(self):
        counts, state = c.one_image([box(), box(2)], [])
        self.assertFalse(state.any())
        self.assertEqual(counts[:, 3].tolist(), [2, 2])
        self.assertEqual(counts.sum(), 4)
        self.assertEqual(c.one_image([], [box()])[1].shape, (0, 2))

    def test_paired_gt_transitions(self):
        a = np.array([[[0, 0], [2, 1]], [[2, 2], [1, 0]], [[2, 1], [1, 1]]])
        b = a[::-1].copy()
        z = c.transition(a, b, np.array([0, 0, 1]), 2)
        self.assertEqual(z[0, 0, 0, 0, 2], 1)
        self.assertEqual(z[0, 0, 1, 2, 0], 1)
        self.assertEqual(z[0, 0, 0, 2, 2], 1)
        self.assertEqual(z.sum(), 12)

    def test_weighted_denominator(self):
        counts = np.array([[1, 1, 0, 0, 0, 0, 0], [0, 1, 1, 1, 1, 0, 0]])
        values = np.tile(counts[:, None, None, :], (1, 2, 2, 1))
        rates = c.rates(values, np.array([[1, 1], [0, 2]]), np.array([3, 4]))
        np.testing.assert_allclose(rates[0, 0, 1, :3], [100/3, 200/3, 100/3])
        np.testing.assert_allclose(rates[1, 0, 0, :3], [0., 50., 50.])


@unittest.skipUnless(importlib.util.find_spec('scipy'), 'requires independent assignment solver')
class CoverageAssignmentTests(unittest.TestCase):
    def test_wrong_class_only(self):
        counts, states = c.one_image([box()], [box(2)])
        self.assertEqual(counts[1].tolist(), [0, 1, 1, 0, 1, 0, 0])
        self.assertEqual(states.tolist(), [[1, 1]])

    def test_competing_labels_do_not_double_count(self):
        counts, states = c.one_image([box(), box(2)], [box()])
        self.assertEqual(states.tolist(), [[2, 2], [1, 1]])
        self.assertEqual(counts[1].tolist(), [1, 1, 0, 0, 1, 0, 1])

    def test_wrong_candidate_can_relieve_competition(self):
        counts, states = c.one_image([box(), box()], [box(), box(2)])
        self.assertEqual(states.tolist(), [[2, 2], [2, 2]])
        self.assertEqual(counts[1].tolist(), [1, 2, 1, 0, 0, 1, 0])

    def test_nested_iou(self):
        counts, states = c.one_image([box()], [box(1, 2.), box(2)])
        self.assertEqual(states.tolist(), [[2, 1]])
        self.assertEqual(counts[:, 2].tolist(), [0, 1])

    def test_global_limit_and_low_scores(self):
        truth = {(1, 1): [box()], (2, 1): []}
        rows = [box(2, 20.) for _ in range(300)] + [box(score=.8)]
        counts, state = c.measure(rows, [1], [1, 2], truth)
        self.assertFalse(state.any())
        self.assertEqual(counts[0, 1, 3], 1)
        self.assertFalse(c.measure([box(score=.0001)], [1], [1, 2], truth)[1].any())
