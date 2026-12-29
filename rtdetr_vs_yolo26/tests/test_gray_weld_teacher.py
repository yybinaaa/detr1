from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_weld_teacher as t


class TeacherTests(unittest.TestCase):
    def setUp(self):
        self.gt = np.array([[0., 0., 10., 20.]])
        self.boxes = np.tile(self.gt, (3, 1, 3, 1))

    def test_teacher_is_fixed_not_student_seed(self):
        self.boxes[0, 0, 0, 0] = 1
        self.boxes[2, 0, :, 0] = [1, 0, -1]
        y = t.measures(self.gt, self.boxes)[0]
        np.testing.assert_allclose(y[:, 9], [200, 0, -200])
        np.testing.assert_allclose(y[:, 12], [100, 0, 100])
        np.testing.assert_allclose(y, t.edge_audit(self.gt, self.boxes, [0, 0]))

    def test_common_movement_is_not_teacher_specific(self):
        self.boxes[0, :, :, 1] = 2
        self.boxes[2, :, :, 1] = 2
        y = t.measures(self.gt, self.boxes)
        np.testing.assert_allclose(y[:, :, 6:9], 100)
        np.testing.assert_allclose(y[:, :, 9], 0)

    def test_closer_to_teacher_can_improve_ground_truth(self):
        self.boxes[0, 0, 1:, 0] = 1
        self.boxes[1, 0, :, 0] = 1
        y = t.measures(self.gt, self.boxes)
        np.testing.assert_allclose(y[:, :, 9], 200)
        np.testing.assert_allclose(y[:, :, 12], -100)

    def test_unequal_dimensions_and_two_controls(self):
        gt = np.vstack((self.gt, [4., 7., 21., 8.]))
        boxes = np.tile(gt[:, None, :], (3, 1, 3, 1))
        boxes += np.random.default_rng(100).uniform(-1, 1, boxes.shape)
        y = t.measures(gt, boxes)
        order = [0, 1, 1]
        np.testing.assert_allclose(y[order].mean(0), t.edge_audit(gt, boxes, order), atol=1.e-9)
        boxes[0] = boxes[0, :, [0, 2, 1], :].swapaxes(0, 1)
        np.testing.assert_allclose(t.measures(gt, boxes)[:, :, 9], y[:, :, 9], atol=1.e-9)

    def test_whole_group_copies_use_target_denominator(self):
        small = {i: dict(image_id=i, bbox=self.gt[0].tolist()) for i in (1, 2, 3, 4)}
        hits = {key: {i: r['bbox'][:] for i, r in small.items()} for key in t.KEYS}
        del hits['A6', 43][4]
        for i in (1, 2):
            hits['A6', 42][i][0] = 1
            for s in t.SEEDS:
                hits['KDG18', s][i][0] = 1
        groups = [[1, 2], [3, 4]]
        draws = np.array([[0, 0], [1, 0], [1, 1]])
        r = t.summarize(small, hits, groups, draws, [0, 1, 2])
        self.assertEqual((r['shared'], r['images'], r['groups']), (3, 3, 2))
        self.assertAlmostEqual(r['point'][9], 400/3)
        np.testing.assert_allclose(np.asarray(r['percentile_95'])[:, 9], [20/3, 200-10/3])
        self.assertEqual(r['hits']['A6']['small_hits'], [4, 3, 4])

    def test_no_selection_or_empty_draw_is_rejected(self):
        hits = {key: {1: self.gt[0].tolist()} for key in t.KEYS}
        small = {1: dict(image_id=1, bbox=self.gt[0].tolist())}
        with self.assertRaisesRegex(ValueError, 'Empty resampled'):
            t.summarize(small, hits, [[1], [2]], np.array([[1, 1]]), [0])
        hits['R18A', 44].clear()
        with self.assertRaisesRegex(ValueError, 'No shared'):
            t.summarize(small, hits, [[1]], np.array([[0]]), [0])

    def test_matching_precedes_size_filter_and_preserves_ties(self):
        box = [0., 0., 10., 20.]
        rows = [dict(category_id=1, image_id=9, bbox=box, score=.49) for _ in range(300)]
        rows[0]['score'] = .5
        data = dict(ids=[9], results=rows)
        gt = {(1, 9): [dict(id=i, category_id=1, bbox=box) for i in (5, 6)]}
        self.assertEqual(t.match_rows(data, [9], gt), {6: box})
        rows.pop()
        with self.assertRaisesRegex(ValueError, 'coverage'):
            t.match_rows(data, [9], gt)

    def test_wrong_teacher_is_rejected_even_with_same_architecture(self):
        p = dict(model='rtdetr', seed=43, prediction_source=t.SOURCE,
                 validation_annotation_sha256=t.base.weld.ANN_HASH)
        exp = dict(id='KDG18', base='R18A', resize='stretch',
                   distill=dict(teacher='A6', teacher_weights='outputs/rtdetr_vs_yolo26/A6_s42/best.pth',
                                teacher_weights_sha256='actual'))
        split = {'instances_val.json': t.base.weld.ANN_HASH, 'images/val': 'frozen'}
        run = dict(experiment=exp, seed=43, smoke=False, split_fingerprint=split)
        t.check_run('KDG18', 43, p, run, 'actual', 'frozen')
        with self.assertRaisesRegex(ValueError, 'teacher'):
            t.check_run('KDG18', 43, p, run, 'control', 'frozen')


if __name__ == '__main__':
    unittest.main()
