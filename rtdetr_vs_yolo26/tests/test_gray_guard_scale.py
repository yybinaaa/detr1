from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_guard_scale as g


def box(x, score, image=1, category=2, width=12):
    return dict(image_id=image, category_id=category, score=score, bbox=[x, 0, width, 10])


class ScaleTests(unittest.TestCase):
    def test_fit_uses_only_native_training_copies(self):
        # Held image and a detection below threshold cannot affect the fit.
        samples = np.array([[0, .9, .6, .2], [1, .5, 0., np.log(.5)], [2, .6, np.log(2.), 0.],
                            [1, .4, .6, .4]])
        freq = np.array([[0, 2, 1], [0, 1, 2], [0, 2, 1]])
        cuts = np.array([.5, .6, np.inf])
        scale, n = g.fit_scale(samples, freq, cuts)
        np.testing.assert_array_equal(n, [3, 2, 0])
        np.testing.assert_allclose(scale, [[2 ** (1/3), .5 ** (2/3)], [2, 1], [1, 1]])
        samples[0, 2:] *= -1
        np.testing.assert_array_equal(scale, g.fit_scale(samples, freq, cuts)[0])

    def test_prefix_matches_inclusive_and_ignore(self):
        rows = [box(0, .5), box(0, .3, width=6), box(30, .2)]
        targets = [dict(box(0, 1, width=6), id=1), dict(box(30, 1), id=2, ignore=True)]
        groups, truth = {(2, 1): rows}, ([1], [2], {(2, 1): targets})
        samples = g.fit_rows(groups, truth)
        np.testing.assert_allclose(samples, [[0, .5, np.log(.5), 0.]])
        self.assertEqual(g.literal_fit(groups, truth, [2], .5), ([.5, 1.], 2))

    def test_empty_fit(self):
        factors, counts = g.fit_scale(np.empty((0, 4)), np.array([[0, 1]]), np.array([.5]))
        np.testing.assert_array_equal(factors, [[1., 1.]])
        np.testing.assert_array_equal(counts, [0])

    def test_symmetric_limits_preserve_centers_and_scores(self):
        rows = [box(0, .8), box(6, .7), box(18, .6), box(6, .5, width=0)]
        before = deepcopy(rows)
        result = g.transform(rows, [2, .5], (30, 10))
        self.assertEqual([d['bbox'] for d in result],
                         [[0, 2.5, 12, 5], [0, 2.5, 24, 5], [18, 2.5, 12, 5], [6, 0, 0, 10]])
        self.assertEqual(rows, before)
        for d, new in zip(rows, result):
            self.assertEqual(new, dict(d, bbox=new['bbox']))
            self.assertEqual(g.geometry.center(d['bbox']), g.geometry.center(new['bbox']))

    def test_consume_breaks_tie_toward_last_target(self):
        used = np.zeros((2, 2), dtype=bool)
        hits = g.consume(np.array([[0, 0, 12, 10]] * 2), np.array([True, False]),
                         [box(0, 1, width=6), box(6, 1, width=6)], used, .5)
        np.testing.assert_array_equal(hits, [True, False])
        np.testing.assert_array_equal(used, [[False, True], [False, False]])

    def test_vector_matches_scalar_including_crowd_ignored_and_empty(self):
        targets = [dict(box(0, 1), id=1), dict(box(10, 1), id=2), dict(box(30, 1), id=3, ignore=True),
                   dict(box(50, 1, width=40), id=4, iscrowd=1)]
        rows = [box(0, .8), box(1, .7), box(30, .5), box(30, .5), box(60, .5),
                box(50, .5), box(10, .4), box(58, .2, width=0)]
        rng = np.random.default_rng(560)
        factors = np.vstack((np.ones((1, 2)), rng.uniform(.5, 2., (64, 2))))
        cuts = np.r_[.2, rng.choice([.2, .5, .7, np.inf], 64)]
        for truth in [targets, []]:
            for iou in [.5, .75]:
                result = g.class_counts(rows, truth, factors, cuts, (100, 20), iou)
                for j, (cut, factor) in enumerate(zip(cuts, factors)):
                    moved = g.transform([r for r in rows if r['score'] >= cut], factor, (100, 20))
                    events, _ = g.errors.classify(truth, moved, iou)
                    np.testing.assert_array_equal(result[j], [sum(tag == k for _, tag in events)
                                                              for k in ('tp', 'fp')])

    def test_held_fold_replay_weights_and_missing_images(self):
        rows = {(2, 1): [box(0, .7)], (2, 2): [box(0, .6, image=2)]}
        truth = ([1, 2, 3], [2], {(2, 1): [dict(box(0, 1), id=1)], (2, 2): []})
        scale = np.ones((2, 3, 2))
        scale[1, 0, 0] = .5
        counts = g.replay(rows, truth, np.arange(3), np.array([[1, 2, 0], [3, 0, 0]]),
                          np.full((2, 3, 2), .6), scale, {1: (48, 48), 2: (48, 48)}, 1, [0, 1])
        np.testing.assert_array_equal(counts, [[1, 2], [0, 3]])

    def test_interval_signs_and_denominators(self):
        n = g.ap.DRAWS + 1
        data = {}
        for a in 'BF':
            for seed in g.ap.SEEDS:
                counts = np.zeros((n, 2, 2, 3, 2), dtype=int)
                if a == 'B':
                    counts[..., 0, :] = [2, 3]
                    counts[..., 1, :] = [3, 2]
                    counts[..., 2, :] = [5, 1]
                data[a, seed] = counts
        summary = g.summarize(data, np.full(n, 50), 10)['B-F']
        self.assertEqual(summary['G_minus_I']['shifted'][1]['point'], [2., -.1])
        self.assertEqual(summary['G_minus_M']['native'][0]['point'], [-4., .1])

    def test_cache_binding_and_output_check(self):
        rows = [box(0, .8), box(3, .6), box(3, .5)]
        args = (rows, [.95, 1.05], (100, 50))
        jobs = [(*args, g.transform(*args))]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'timing.json'
            timed = g.time_scale(jobs, path, {}, 'smoke')
            self.assertEqual(timed['samples'], 3)
            self.assertFalse(path.exists())
            with self.assertRaises(ValueError):
                g.time_scale([(*args, rows)], path, {}, 'smoke')
            path.write_text('{"binding": {}, "elapsed_ns": [100, 200, 300]}')
            self.assertEqual(g.time_scale(jobs, path, {}, 'report')['median_ms'], .0002)
            with self.assertRaises(ValueError):
                g.time_scale(jobs, path, {'other': True}, 'report')


if __name__ == '__main__':
    unittest.main()
