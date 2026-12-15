from collections import defaultdict
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_hit_transfer as hit


def box(x=0., score=.8):
    return dict(bbox=[x, 0., 10., 10.], score=score, category_id=1, image_id=5)


class HitTransferTests(unittest.TestCase):
    def test_mapping_and_grid(self):
        self.assertEqual(hit.PLANS, {'p83': 'p70', 'p84': 'p71', 'p85': 'p72'})
        self.assertEqual(hit.IOUS, (.50, .75))
        self.assertEqual(hit.ap.TAGS, ('fp16', 'int8'))
        self.assertEqual(hit.ap.VIEWS, ('native', 'shifted'))

    def test_evidence_priority_and_ties(self):
        candidates = {(1, 5): [box(score=.6)], (2, 5): [box()]}
        self.assertEqual(hit.evidence(box(), candidates, .6, .75), 'competition')
        self.assertEqual(hit.evidence(box(), candidates, .61, .75), 'score')
        self.assertEqual(hit.evidence(box(), candidates, None, .75), 'score')
        candidates[1, 5] = [box(2)]
        self.assertEqual(hit.evidence(box(), candidates, .8, .75), 'other_class')
        self.assertEqual(hit.evidence(box(), candidates, .81, .75), 'iou_50')
        candidates[1, 5] = [box(4)]
        self.assertEqual(hit.evidence(box(), candidates, .9, .75), 'iou_10')
        candidates[1, 5] = []
        candidates[2, 9] = [box()]
        self.assertEqual(hit.evidence(box(), candidates, .9, .75), 'no_nearby')

    def test_simultaneous_loss_and_gain_with_equal_tp(self):
        gt = defaultdict(list, {(1, 5): [dict(box(), id=1), dict(box(), id=2),
                                        dict(box(), id=3, ignore=1), dict(box(), id=4, iscrowd=1)]})
        truth = {5: {}, 7: {}}, {1: {}}, gt
        streams = [({.5: {5: ([(.9, 'tp', 1)], {t: .9}), 7: ([(.8, 'fp', 1)], {})}},
                    {(1, 5): [box()]}) for t in (1, 2)]
        table = hit.transitions(truth, [0, 1], streams, [[.8, .8], [.8, .9]], .5)
        self.assertEqual(table[0, hit.COLUMNS.index('lost_competition')], 1)
        self.assertEqual(table[0, hit.COLUMNS.index('gained_competition')], 1)
        self.assertEqual(table[0, :-2].sum(), 2)
        self.assertEqual(hit.marginals(table).tolist(), [[[1, 1], [1, 0]]])

    def test_refit_replay_both_views_and_ious(self):
        labels = np.arange(10) % 5
        weights = np.vstack([np.ones(10, dtype=int), [0, 1, 1, 1, 1, 2, 1, 1, 1, 1]])
        views, ranked = [], []
        for score in (.7, .4):
            streams = {}
            for view in hit.ap.VIEWS:
                s = score if view == 'native' else score - .1
                rows = {u: {i: ([(s, 'tp' if u == .5 else 'fp', 1), (.2, 'fp', 1), (.2, 'fp', 1)], {})
                            for i in range(10)} for u in hit.IOUS}
                streams[view] = rows, {}
            views.append(streams)
            ranked.append({(u, v): hit.cut.Ranked(streams[v][0][u]) for u in hit.IOUS for v in hit.ap.VIEWS})
        thresholds = [[.7] * 5, [.4] * 5]
        counts = hit.compute(ranked, labels, weights)
        self.assertTrue(np.array_equal(counts, hit.replay(views, labels, weights, thresholds)))
        self.assertEqual(counts[:, 1].sum(), 0)
        self.assertEqual(counts[:, :, :, 1].sum(), 0)
        self.assertEqual(counts[1, 2, :, 0].tolist(), [[10, 0], [0, 10]])
        with self.assertRaises(ValueError):
            hit.replay(views, labels, weights, thresholds[::-1])

    def test_pair_differences_and_units(self):
        size = hit.ap.DRAWS + 1
        counts = np.zeros((size, 3, 2, 2, 2), dtype=np.int64)
        counts[:, 0, :, :, 0] = 1
        data = {(r, s): counts.copy() for r in hit.ap.ROLES for s in hit.ap.SEEDS}
        data['B', 43][:, 1, 1, 1] = [3, 6]
        out = hit.summarize(data, np.tile([.1, 10], (size, 1)))['B']['fp16_cutoff']['0.75']
        np.testing.assert_allclose(out['shifted']['point'], [0, .2])
        np.testing.assert_allclose(out['shift_effect']['point'], [10, .2])
        np.testing.assert_allclose(out['against_F']['point'], [10, .2])

    def test_repeated_target_has_one_competing_candidate(self):
        gts = [dict(box(), id=i) for i in range(2)]
        _, matched = hit.op.errors.classify(gts, [box()], .5)
        self.assertEqual(len(matched), 1)
        missed = next(g for g in gts if g['id'] not in matched)
        self.assertEqual(hit.evidence(missed, {(1, 5): [box()]}, .5, .5), 'competition')


if __name__ == '__main__':
    unittest.main()
