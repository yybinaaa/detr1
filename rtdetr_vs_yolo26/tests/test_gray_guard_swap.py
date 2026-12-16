from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_guard_swap as g


def box(x=0, w=6, s=.3, i=5, c=2):
    return dict(bbox=[x, 0, w, 2], score=s, image_id=i, category_id=c)


class GuardSwapTests(unittest.TestCase):
    def test_reciprocal_same_image_and_category_only(self):
        src = [box(), box(1), box(i=8), box(c=1), box(25), box(40, 0)]
        donors = [box(1), box(27), box(40, 0)]
        self.assertEqual(g.reciprocal(src, donors), {1: 0, 4: 1})
        self.assertEqual(g.reciprocal(src, []), {})
        self.assertEqual(g.reciprocal([], donors), {})

    def test_first_raw_index_and_iou_floor(self):
        a = [box(s=.3), box(s=.9)]
        b = [box(-2, s=.1), box(2, s=.9)]
        self.assertEqual(g.reciprocal(a, b), {0: 0})
        self.assertEqual(g.reciprocal(a, [box(2.001)]), {})
        with self.assertRaises(ValueError):
            g.reciprocal(a, [box(w=-1)])

    def test_vectorized_rule_agrees_with_scalar_iou(self):
        gen = np.random.default_rng(43)
        rows = [[box(x=float(x), w=float(w)) for x, w in gen.uniform(0, 60, (n, 2))]
                for n in (15, 19)]
        a, b = [[r['bbox'] for r in side] for side in rows]
        np.testing.assert_allclose(g.overlaps(a, b), [[g.errors.iou(x, y) for y in b] for x in a])

    def test_substitute_only_requested_fields_and_preserve_raw_order(self):
        a, b = [box(10), box(), box(c=8)], [box(1, s=.92)]
        snapshot = deepcopy((a, b))
        for mode, result in [('S', box(s=.92)), ('C', box(1)), ('CS', b[0])]:
            self.assertEqual(g.synthesize(a, b, g.reciprocal(a, b), mode), [a[0], result, a[2]])
        self.assertEqual((a, b), snapshot)
        with self.assertRaises(ValueError):
            g.synthesize(a, b, {2: 0}, 'S')

    def test_fixed_native_cut_is_used_for_all_panels_and_ties(self):
        streams = {(v, u, h): {i: ([(.8 if h == 0 and v == 0 else .7, 'tp', 1),
                                      (.8, 'fp', 1)], {}) for i in range(5)}
                   for v in range(2) for u in range(2) for h in range(5)}
        weights = np.ones((2, 5), dtype=np.int32)
        out = g.fixed_counts(streams, np.arange(5), weights, [[.8, .8]] * 5)
        self.assertTrue((out[:, 0, :, 0, 0] == 5).all())
        self.assertTrue((out[:, 1, :, :, 0] == 0).all())
        self.assertTrue((out[..., 1] == 5).all())
        self.assertEqual(g.direct(streams[0, 0, 0], weights[0], None), (0, 0))

    def test_paired_contrasts_and_interaction(self):
        n = g.ap.DRAWS + 1
        data = {(r, s): np.zeros((n, 2, 2, 6, 2), dtype=np.int64)
                for r in ('B', 'F') for s in g.ap.SEEDS}
        data['B', 43][:, 1, 1, 1] = [6, 3]
        data['B', 43][:, 1, 1, 2] = [3, 6]
        data['B', 43][:, 1, 1, 3] = [9, 9]
        result = g.summarize(data, np.full(n, 50), 10)
        self.assertEqual(result['B-F']['C_minus_S']['shifted'][1]['point'], [2, -.1])
        self.assertEqual(result['B']['interaction']['shifted'][1]['point'], [0, 0])
        self.assertEqual(result['F']['C_minus_S']['shifted'][1]['point'], [0, 0])


if __name__ == '__main__':
    unittest.main()
