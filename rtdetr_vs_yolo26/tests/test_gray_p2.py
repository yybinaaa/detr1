import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_p2 as p2, gray_search as search, gray_split as gray, precision_segments as ps


class SearchTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(70)
        self.x = rng.uniform(.18, .82, size=(350, 9))
        self.w = rng.normal(size=(6, 3, 3, 3)).astype(np.float32)
        self.w[0] = 0

    def test_search_scores_the_actual_rounding_and_bias(self):
        raw = self.w.astype(float).sum(1).reshape(-1, 9)
        for scale in (None, .007):
            gram, center = search.moments(self.x, mean=.51, scale=scale)
            y, shift, mse = search.optimize(self.w, gram, center)
            q = ps.fake_quant_weight(y.astype(float)).sum(1).reshape(-1, 9)
            np.testing.assert_allclose(y.astype(float).sum(1).reshape(-1, 9), raw, atol=1e-6)
            xq = self.x if scale is None else np.rint(self.x / scale) * scale
            residual = xq @ q.T - self.x @ raw.T - shift
            np.testing.assert_allclose((residual ** 2).mean(0), mse, atol=1e-11)
            if scale is not None:
                np.testing.assert_allclose(residual.mean(0), 0, atol=1e-12)
            # Independent rounding is a feasible member of the candidate set.
            qi = ps.fake_quant_weight(gray.redistribute(self.w, 'integer').astype(float)).sum(1).reshape(-1, 9)
            plain = xq @ qi.T - self.x @ raw.T
            plain -= plain.mean(0) if scale else (qi - raw).sum(1) * .51
            self.assertTrue((np.array(mse) <= (plain ** 2).mean(0) + 1e-12).all())
            self.assertEqual(mse[0], 0.)

    def test_realizable_codes_and_input_validation(self):
        w = np.zeros((2, 3, 3, 3), np.float32)
        w[:, 0, 0, :] = [[381, 380.9, 1.4], [-381, -380.9, -1.4]]
        out, _, _ = search.optimize(w, *search.moments(self.x, mean=.5))
        np.testing.assert_allclose(out.sum(1), w.sum(1), atol=1e-5)
        np.testing.assert_array_equal(ps.fake_quant_weight(out).sum(1)[:, 0, 1], [381, -381])
        for scale in (0., -1., np.nan):
            with self.assertRaises(ValueError):
                search.moments(self.x, scale=scale)
        with self.assertRaises(ValueError):
            search.moments(self.x[:, :8], mean=.5)

    def test_matched_controls_and_scope(self):
        tags = [gray.variant_tag(*v) for rows in p2.PHASES.values() for v in rows]
        self.assertEqual(len(set(tags)), 8)
        self.assertFalse(set('int8_' + t for t in tags) & set(p2.p1.TAGS))
        self.assertEqual(gray.reference_scope('first'), 'stem')
        self.assertEqual(gray.reference_scope('poststem'), 'backbone')
        for args in [('joint', None), ('cov', 'stem'), ('integer', 'first')]:
            with self.assertRaises(ValueError):
                gray.variant_tag(*args)

    def test_paired_comparison_and_read_only_resume(self):
        rows, ref = [], {'runs': []}
        for seed in p2.p1.SEEDS:
            ref['runs'].append({'results': {'a': {t: {'ap_pp': 40} for t in p2.p1.TAGS}}})
            results = {'int8_gray-cov-backbone': {'ap_pp': 40 + seed - 43, 'engine_mib': 31,
                                                  'execute_median_ms': .86}}
            rows.append({'seed': seed, 'results': {'a': results}})
        report = p2.summarize(rows, ref, 'a', 'p21')
        self.assertEqual(report['comparisons'][0]['paired_deltas_pp'], [-1, 0, 1])
        self.assertEqual(report['comparisons'][0]['wins'], 1)
        with self.assertRaises(ValueError):
            p2.summarize(rows[:2], ref, 'a', 'p21')
        with patch.object(p2.p1, 'complete', return_value=False), patch.object(p2.p1, 'invoke') as invoke:
            self.assertIsNone(p2.prepare(Path.cwd(), {}, 'cov', 'backbone', 'check'))
            with self.assertRaises(ValueError):
                p2.prepare(Path.cwd(), {}, 'joint', 'backbone', 'report')
            invoke.assert_not_called()


if __name__ == '__main__':
    unittest.main()
