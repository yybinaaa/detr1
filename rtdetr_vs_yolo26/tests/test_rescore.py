"""TabPFN rescoring: labels, features, folds, score mapping and the candidate file format (numpy only)."""
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rescore import candidates, features  # noqa: E402
from rescore import rescore as rs  # noqa: E402
from rescore import summarize_rescore as summary  # noqa: E402

CLASSES = ['overlap', 'porosity', 'slag', 'spatter', 'undercut', 'weld']


def make_arrays(dets, sizes):
    """dets: [(image_id, cls, [x, y, w, h], score, query)] -> candidate arrays as extraction stores them."""
    n = len(dets)
    probs = np.full((n, len(CLASSES)), 0.01, dtype=np.float32)
    for i, d in enumerate(dets):
        probs[i, d[1]] = d[3]
    return {
        'image_id': np.array([d[0] for d in dets], dtype=np.int64),
        'category_id': np.array([d[1] for d in dets], dtype=np.int16),
        'bbox': np.array([d[2] for d in dets], dtype=np.float32).reshape(-1, 4),
        'score': np.array([d[3] for d in dets], dtype=np.float32),
        'query': np.array([d[4] for d in dets], dtype=np.int16),
        'class_scores': probs,
        'feature': np.zeros((n, 4), dtype=np.float16),
        'images': np.array(sorted(sizes), dtype=np.int64),
        'widths': np.array([sizes[k][0] for k in sorted(sizes)], dtype=np.int32),
        'heights': np.array([sizes[k][1] for k in sorted(sizes)], dtype=np.int32),
    }


class LabelTests(unittest.TestCase):
    def test_iou_matches_compare_cases(self):
        try:
            from compare_cases import iou
        except ImportError as error:  # PIL is part of the DETR environment
            self.skipTest(str(error))
        rng = random.Random(0)
        boxes = [[rng.uniform(0, 50), rng.uniform(0, 50), rng.uniform(0, 40), rng.uniform(0, 40)] for _ in range(30)]
        boxes += [[10, 10, 0, 5], [10, 10, 10, 10]]
        m = features.iou_matrix(boxes, boxes)
        for i, a in enumerate(boxes):
            for j, b in enumerate(boxes):
                self.assertAlmostEqual(m[i, j], iou(a, b), places=12)

    def test_labels_equal_greedy_match(self):
        try:
            from compare_cases import match
        except ImportError as error:
            self.skipTest(str(error))
        rng = random.Random(1)
        dets, gts, sizes = [], {}, {}
        for image_id in range(40):
            sizes[image_id] = (640, 480)
            g = [(rng.randrange(3), [rng.uniform(0, 500), rng.uniform(0, 400), rng.uniform(5, 60), rng.uniform(5, 60)])
                 for _ in range(rng.randrange(0, 6))]
            gts[image_id] = g
            for q in range(rng.randrange(0, 25)):
                if g and rng.random() < 0.6:
                    c, b = rng.choice(g)
                    c = c if rng.random() < 0.8 else rng.randrange(3)
                    b = [b[0] + rng.uniform(-8, 8), b[1] + rng.uniform(-8, 8), b[2] * rng.uniform(0.7, 1.3), b[3] * rng.uniform(0.7, 1.3)]
                else:
                    c, b = rng.randrange(3), [rng.uniform(0, 500), rng.uniform(0, 400), rng.uniform(5, 60), rng.uniform(5, 60)]
                dets.append((image_id, c, b, round(rng.random(), 2), q))   # rounded: many equal scores
        arrays = make_arrays(dets, sizes)
        annotations = {'images': [{'id': k} for k in sizes],
                       'annotations': [{'image_id': k, 'category_id': c, 'bbox': b} for k, g in gts.items() for c, b in g]}
        label, matched = features.match_labels(arrays, features.ground_truth(annotations))
        expected = np.zeros(len(dets), dtype=np.int8)
        for image_id, g in gts.items():
            idx = [i for i, d in enumerate(dets) if d[0] == image_id]
            rows = [{'category_id': int(arrays['category_id'][i]), 'bbox': arrays['bbox'][i].astype(float).tolist(),
                     'score': float(arrays['score'][i]), 'i': i} for i in idx]
            tp, _, _ = match([{'category_id': c, 'bbox': b} for c, b in g], rows, 0.5)
            for _, d, _ in tp:
                expected[d['i']] = 1
        self.assertGreater(expected.sum(), 20)
        np.testing.assert_array_equal(label, expected)
        self.assertTrue((matched[label == 1] >= 0.5).all() and (matched[label == 0] == 0).all())

    def test_duplicate_of_matched_box_is_negative(self):
        dets = [(1, 0, [10, 10, 20, 20], 0.9, 0), (1, 0, [11, 10, 20, 20], 0.8, 1), (1, 1, [10, 10, 20, 20], 0.7, 0)]
        arrays = make_arrays(dets, {1: (100, 100)})
        gt = features.ground_truth({'images': [{'id': 1}], 'annotations': [
            {'image_id': 1, 'category_id': 0, 'bbox': [10, 10, 20, 20]},
            {'image_id': 1, 'category_id': 0, 'bbox': [60, 60, 5, 5], 'iscrowd': 1}]})
        label, _ = features.match_labels(arrays, gt)
        self.assertEqual(label.tolist(), [1, 0, 0])


class FeatureTests(unittest.TestCase):
    def test_values(self):
        dets = [(1, 0, [10, 10, 20, 20], 0.9, 0),   # rank 0
                (1, 0, [10, 10, 20, 20], 0.5, 1),   # same-class duplicate of rank 0
                (1, 2, [10, 10, 20, 20], 0.4, 0),   # other class of query 0
                (1, 3, [200, 100, 40, 10], 0.2, 2),
                (2, 3, [0, 0, 64, 48], 0.6, 0)]
        arrays = make_arrays(dets, {1: (400, 300), 2: (640, 480)})
        x, names = features.build_features(arrays, CLASSES)
        f = {n: x[:, k] for k, n in enumerate(names)}
        self.assertEqual(x.shape, (5, len(features.feature_names(CLASSES))))
        np.testing.assert_allclose(f['rank_image'], np.log1p([0, 1, 2, 3, 0]), rtol=1e-6)
        np.testing.assert_allclose(f['rank_class'], np.log1p([0, 1, 0, 0, 0]), rtol=1e-6)
        np.testing.assert_allclose(f['iou_higher_same'], [0, 1, 0, 0, 0], atol=1e-6)
        np.testing.assert_allclose(f['iou_higher_other'], [0, 0, 1, 0, 0], atol=1e-6)
        np.testing.assert_allclose(f['dup_higher_same'], np.log1p([0, 1, 0, 0, 0]), rtol=1e-6)
        np.testing.assert_allclose(f['query_candidates'], [2, 1, 2, 1, 1])
        np.testing.assert_allclose(f['confident_image'], np.log1p([3, 3, 3, 3, 1]), rtol=1e-6)
        np.testing.assert_allclose(f['class_best_score'], [0.9, 0.9, 0.4, 0.2, 0.6], rtol=1e-6)
        self.assertEqual(f['is_overlap'].tolist(), [1, 1, 0, 0, 0])
        self.assertEqual(f['is_spatter'].tolist(), [0, 0, 0, 1, 1])
        np.testing.assert_allclose(f['cx'], [20 / 400, 20 / 400, 20 / 400, 220 / 400, 32 / 640], rtol=1e-6)
        # 64x48 box in a 640-wide image -> sqrt(3072) * 1280 / 640 at the 1280 reference
        self.assertAlmostEqual(float(f['log_size_1280'][4]), float(np.log1p(np.sqrt(64 * 48) * 2)), places=5)
        self.assertTrue(np.isfinite(x).all())

    def test_features_do_not_depend_on_stored_order(self):
        rng = np.random.default_rng(0)
        dets = [(int(rng.integers(3)), int(rng.integers(6)), list(rng.uniform(0, 100, 4)), float(rng.random()), int(q))
                for q in range(60)]
        sizes = {0: (300, 200), 1: (200, 300), 2: (500, 500)}
        x, _ = features.build_features(make_arrays(dets, sizes), CLASSES)
        perm = rng.permutation(len(dets))
        xp, _ = features.build_features(make_arrays([dets[i] for i in perm], sizes), CLASSES)
        np.testing.assert_allclose(xp, x[perm], rtol=1e-6, atol=1e-6)


class RescoreHelperTests(unittest.TestCase):
    def test_new_scores_keep_rescored_above_the_rest(self):
        score = np.array([0.02, 0.5, 0.9, 0.3])
        prob = np.array([0.0, 0.7, 0.7, 1.0])
        new = rs.new_scores(score, prob, 0.01)
        self.assertTrue((new >= 0.01).all() and (new <= 1).all())
        self.assertEqual(np.argsort(-new).tolist(), [3, 2, 1, 0])   # equal p: higher detector score first

    def test_folds_and_subsample(self):
        ids = list(range(100, 449))
        folds = rs.assign_folds(ids, 5, 0)
        self.assertEqual(folds, rs.assign_folds(list(reversed(ids)), 5, 0))
        self.assertEqual(sorted(np.bincount(list(folds.values())).tolist()), [69, 70, 70, 70, 70])
        rows = np.arange(50, 150)
        sub = rs.subsample(rows, 30, np.random.default_rng(0))
        self.assertEqual(len(sub), 30)
        self.assertEqual(len(set(sub.tolist())), 30)
        self.assertTrue(set(sub.tolist()) <= set(rows.tolist()) and (np.diff(sub) > 0).all())
        np.testing.assert_array_equal(rs.subsample(rows, 1000, np.random.default_rng(0)), rows)

    def test_variant_names(self):
        self.assertEqual(rs.variant_name('val-cv', 'tabpfn', 'v2'), 'valcv_tabpfn-v2')
        self.assertEqual(rs.variant_name('train', 'logreg', 'v2'), 'train_logreg')
        self.assertEqual(rs.variant_name('train', 'identity', 'v2'), 'identity')
        self.assertEqual(rs.variant_name('val-cv', 'tabpfn', 'v3.5', 'pca0'), 'valcv_tabpfn-v3.5_pca0')

    def test_summary_statistics(self):
        m, s, n = summary.mean_std([0.50, 0.52, None, 0.54])
        self.assertAlmostEqual(m, 0.52)
        self.assertAlmostEqual(s, 0.02)
        self.assertEqual(n, 3)
        self.assertEqual(summary.mean_std([None]), (None, None, 0))


class CandidateFileTests(unittest.TestCase):
    def test_round_trip_and_tamper_check(self):
        arrays = make_arrays([(1, 0, [1, 2, 3, 4], 0.5, 7)], {1: (10, 20)})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'rescore' / 'best_val_candidates.npz'
            meta = candidates.save(path, arrays, {'split': 'val'})
            self.assertEqual(meta['candidates'], 1)
            loaded, loaded_meta = candidates.load(path)
            self.assertEqual(loaded_meta['split'], 'val')
            for key, value in arrays.items():
                np.testing.assert_array_equal(loaded[key], value)
                self.assertEqual(loaded[key].dtype, {**candidates.CANDIDATE_ARRAYS, **candidates.IMAGE_ARRAYS}[key])
            info = json.loads(candidates.meta_path(path).read_text())
            info['npz_sha256'] = '0' * 64
            candidates.meta_path(path).write_text(json.dumps(info))
            with self.assertRaises(SystemExit):
                candidates.load(path)
        with self.assertRaises(ValueError):
            candidates.save(Path(tmp) / 'x.npz', {k: v for k, v in arrays.items() if k != 'query'}, {})

    def test_paths(self):
        run = Path('/srv/outputs/A6_s42')
        self.assertEqual(candidates.candidates_path(run, 'best', 'train'), run / 'rescore/best_train_candidates.npz')
        self.assertEqual(candidates.candidates_path(run, '/x/epoch10.pth', 'val'), run / 'rescore/custom_val_candidates.npz')
        self.assertEqual(rs.output_dir(run, 'best', 'valcv_tabpfn-v2'), run / 'rescore/best_valcv_tabpfn-v2')


if __name__ == '__main__':
    unittest.main()
