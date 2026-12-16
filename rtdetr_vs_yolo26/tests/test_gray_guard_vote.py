from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_guard_vote as g


def box(x, width=6, score=.8, category=1, image=7):
    return dict(image_id=image, category_id=category, bbox=[x, 4, width, 8], score=score)


class VoteTests(unittest.TestCase):
    def test_weighted_center_and_size_and_inclusive_iou(self):
        rows = [box(0, 6, .75), box(2, 6, .25)]
        results, stats = g.vote_image(rows, (20, 20), audit=True)
        self.assertEqual(stats['supported'], 2)
        self.assertEqual(results['W'], rows)
        self.assertEqual(results['X'][0]['bbox'], [.5, 4, 6, 8])
        self.assertEqual(results['C'][1]['bbox'], [.5, 4, 6, 8])
        shifted = [box(2, 4, .25), box(2, 8, .75)]
        results, _ = g.vote_image(shifted, (20, 20), audit=True)
        self.assertEqual(results['W'][0]['bbox'], [.5, 4, 7, 8])
        self.assertEqual(results['C'][0]['bbox'], [2, 4, 7, 8])
        self.assertEqual(results['X'][1]['bbox'], [1.5, 4, 8, 8])

    def test_symmetric_limits_preserve_the_fixed_parameter(self):
        rows = [box(0, 4), box(0, 6)]
        out, stats = g.vote_image(rows, (16, 16), audit=True)
        self.assertEqual(out['W'][0], rows[0])
        self.assertEqual(out['X'][1], rows[1])
        self.assertEqual(stats['constrained'], dict(W=1, X=1, C=0))
        self.assertEqual(out['W'][1]['bbox'], [.5, 4, 5, 8])
        self.assertEqual(out['X'][0]['bbox'], [.5, 4, 4, 8])

    def test_class_image_score_area_and_order(self):
        rows = [box(1), box(2, category=2), box(2, score=.0009), box(4, 0), box(20)]
        out, stats = g.vote_image(rows, (32, 14), audit=True)
        self.assertEqual(stats['eligible'], 3)
        self.assertEqual(stats['supported'], 0)
        self.assertTrue(all(v == rows for v in out.values()))
        with self.assertRaises(ValueError):
            g.vote_image(rows + [box(1, image=8)], (32, 14))
        with self.assertRaises(ValueError):
            g.vote_image([box(0, score=float('nan'))], (32, 14))
        with self.assertRaises(ValueError):
            g.vote_image([box(2, width=-1)], (32, 14))
        outside = [box(-1), box(0), box(1)]
        results, stats = g.vote_image(outside, (32, 14), audit=True)
        self.assertEqual(stats['eligible'], 2)
        self.assertTrue(all(v[0] == outside[0] for v in results.values()))

    def test_no_transitive_neighborhood_and_no_update_in_place(self):
        rows = [box(0), box(2), box(4), box(18, score=.001)]
        saved = deepcopy(rows)
        out, stats = g.vote_image(rows, (32, 14), audit=True)
        self.assertEqual(stats['eligible'], 4)
        self.assertEqual(stats['supported'], 3)
        self.assertAlmostEqual(out['C'][0]['bbox'][0], 1)
        self.assertAlmostEqual(out['C'][2]['bbox'][0], 3)
        self.assertEqual(rows, saved)
        self.assertTrue(all([d['score'] for d in v] == [d['score'] for d in saved] for v in out.values()))

    def test_all_candidates_agree_with_scalar_vote_and_timing_path(self):
        rng = np.random.default_rng(42)
        rows = [box(float(x), float(w), float(s)) for x, w, s in zip(
            rng.uniform(0, 20, 32), rng.uniform(2, 10, 32), rng.uniform(0, 1, 32))]
        extent = (31, 18)
        result, _ = g.vote_image(rows, extent, audit=True)
        for m, new in result.items():
            np.testing.assert_allclose([r['bbox'] for r in new],
                                       [g.reference(r, rows, extent, m) for r in rows], atol=1e-9, rtol=0)
        self.assertEqual(g.vote_image(rows, extent, ('W',))[0]['W'], result['W'])

    def test_interleaved_lists_and_timing_receipt(self):
        rows = [box(0, 4), box(0, image=8), box(0, 6), box(10, image=8)]
        with patch.object(g.errors, 'MAX_DETECTIONS', 2):
            out, stats, jobs = g.proposals(rows, [7, 8], {7: (20, 17), 8: (20, 17)})
        self.assertEqual([d['image_id'] for d in out['W']], [7, 8, 7, 8])
        self.assertEqual(stats['supported'], 2)
        with tempfile.TemporaryDirectory() as tmp, patch.object(g.guard, 'space'):
            file = Path(tmp) / 'w.json'
            receipt = g.time_width(jobs, file, {'view': 'native'}, 'run')
            self.assertEqual(receipt['samples'], 6)
            with patch.object(g, 'perf_counter_ns', side_effect=AssertionError):
                self.assertEqual(receipt, g.time_width(jobs, file, {'view': 'native'}, 'report'))
            with self.assertRaises(ValueError):
                g.time_width(jobs, file, {'view': 'shifted'}, 'report')
        self.assertEqual(g.timing_summary([100, 200, 300], 1)['median_ms'], .0002)
        with self.assertRaises(ValueError):
            g.timing_summary([100, -1, 300], 1)

    def test_contrasts(self):
        self.assertEqual(len(g.CONTRASTS), 8)
        self.assertEqual(g.CONTRASTS['W_minus_I'], [-1, 1, 0, 0, 0])
        self.assertEqual(g.CONTRASTS['interaction'], [1, -1, -1, 1, 0])


if __name__ == '__main__':
    unittest.main()
