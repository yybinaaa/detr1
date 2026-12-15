from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_guard_froc as g


def panel():
    shape = (g.ap.DRAWS + 1, 2, 2, 5, 2)
    x = {(a, s, t): np.zeros(shape, dtype=np.int64)
         for a in g.gap.ROLES for s in g.ap.SEEDS for t in g.gap.TAGS}
    for s in g.ap.SEEDS:
        x['B', s, 'mixed'][:, 1, 1, 2] = [s - 41, 1]
        x['B', s, 'int8'][:, 1, 1, 2] = [1, 2]
        x['F', s, 'mixed'][:, 1, 1, 2] = [1, 0]
        x['B', s, 'mixed'][:, 1, 1, -1] = [4, 5]
    return x


class GuardFrocTests(unittest.TestCase):
    def test_paired_contrasts_and_unrestricted_fixed_column(self):
        result = g.summarize(panel(), np.full(g.ap.DRAWS + 1, 20), 4)
        b = result['B']['mixed_int8']['shifted'][1]
        np.testing.assert_allclose(b[2]['point'], [5., -.25], rtol=0, atol=1e-12)
        np.testing.assert_allclose(b[-1]['point'], [20., 1.25], rtol=0, atol=1e-12)
        np.testing.assert_allclose(result['B-F']['mixed_int8']['shifted'][1][2]['point'], [0., -.25], rtol=0, atol=1e-12)
        np.testing.assert_allclose(result['B']['mixed_fp16']['shifted'][1][2]['point'], [10., .25], rtol=0, atol=1e-12)
        np.testing.assert_allclose(result['B']['int8_fp16']['native'][1][2]['point'], [0., 0.], rtol=0, atol=1e-12)
        self.assertEqual(sum(len(row) for r in result.values() for c in r.values()
                             for v in c.values() for row in v), 180)

    def test_seed_average_precedes_percentiles_and_respects_draw_gt(self):
        x = panel()
        y = np.arange(g.ap.DRAWS) % 2
        x['B', 42, 'mixed'][1:, 0, 0, 0, 0] = y
        x['B', 44, 'mixed'][1:, 0, 0, 0, 0] = 1 - y
        gt = np.r_[10, np.full(g.ap.DRAWS, 20)]
        cell = g.summarize(x, gt, 4)['B']['mixed_int8']['native'][0][0]
        self.assertEqual(cell['point'], [0., 0.])
        np.testing.assert_allclose(cell['percentile_95'], [[5/3, 0.]] * 2)

    def test_missing_model(self):
        data = panel()
        del data['F', 43, 'fp16']
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            g.summarize(data, np.ones(g.ap.DRAWS + 1), 8)

    def test_fixed_interval_replay(self):
        data = {t: np.zeros((4, 2, 5, 2), dtype=int) for t in g.gap.TAGS}
        data['mixed'][:, 1, -1, 0] = 1
        receipt = {t: dict(mixed_minus_point=[[0]*4, [0, 0, 1, 0]],
                           percentile_95=[[[0]*4, [0, 0, 1, 0]]] * 2) for t in g.ap.TAGS}
        g.verify_fixed(data, receipt, np.ones((4, 2)))
        data['fp16'][1, 1, -1, 1] = 1
        with self.assertRaisesRegex(ValueError, 'Fixed-threshold'):
            g.verify_fixed(data, receipt, np.ones((4, 2)))

    def test_history_replays_both_ious_and_full_low_iou_draws(self):
        x = np.zeros((4, 2, 2, 5, 2), dtype=int)
        hist = {'counts_sha256': g.bf.digest(x[:, :, 0, :-1])}
        prior = {'counts': np.zeros((2, 2, 2, 4, 2), dtype=int)}
        x[:, :, :, -1] = 18
        g.verify_history(x, hist, prior)
        x[0, 1, 1, 0, 0] = 2
        with self.assertRaisesRegex(ValueError, 'Historical'):
            g.verify_history(x, hist, prior)
        x[0, 1, 1, 0, 0] = 0
        x[2, 0, 0, 1, 0] = 1
        with self.assertRaisesRegex(ValueError, 'Historical'):
            g.verify_history(x, hist, prior)

    def test_duplicate_image_carries_its_fixed_hits_and_errors(self):
        hits = np.array([[[1, 0], [0, 1]], [[0, 2], [0, 2]]])
        expected = dict(ap_pp=35., counts=[[1, 1, 1, 2], [0, 0, 0, 3]])
        weights = np.array([[1, 1], [2, 0]])
        with patch.object(g.guard.band, 'score', return_value=(35., hits)), \
                patch.object(g.bf, 'events', return_value={}), \
                patch.object(g.froc, 'evaluate', return_value=np.zeros((2, 4, 2))):
            args = ([], ([1, 2], [], {}), [0, 1], [], weights, np.ones(2), np.ones(4), expected)
            self.assertEqual(g.measure(*args)[1, :, -1].tolist(), [[2, 0], [0, 2]])
            expected['counts'][1][-1] += 1
            with self.assertRaisesRegex(ValueError, 'Fixed point'):
                g.measure(*args)

    def test_crossed_controls_rejected_before_scoring(self):
        inputs = ({}, {}, [], [], {}, None, None, {}, {}, [], {})
        control = ((('F', 42, 'fp16', 'native'),),)
        with self.assertRaisesRegex(ValueError, 'Unpaired control'):
            g.evaluate((('B', 42, 'native'), [control], None, None, None, None), inputs, {}, [])


if __name__ == '__main__':
    unittest.main()
