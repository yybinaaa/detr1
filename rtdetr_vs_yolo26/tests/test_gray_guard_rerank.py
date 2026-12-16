from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_guard_rerank as g


def box(x, score, image=1, category=2, width=12):
    return dict(image_id=image, category_id=category, score=score, bbox=[x, 0, width, 10])


class RerankTests(unittest.TestCase):
    def test_score_exchange_and_original_geometry(self):
        # IoU with anchor is .6. Two lower-scoring identical boxes support each other.
        rows = [box(0, .8), box(3, .6), box(3, .5)]
        before = deepcopy(rows)
        out, clusters, swaps = g.rerank(rows)
        self.assertEqual((clusters, swaps), (1, 1))
        self.assertEqual([x['score'] for x in out], [.6, .8, .5])
        self.assertEqual([x['bbox'] for x in rows], [x['bbox'] for x in out])
        self.assertEqual(rows, before)
        self.assertEqual(g.literal_rerank(rows), out)

    def test_inclusive_group_and_support_iou(self):
        rows = [box(0, .8), box(4, .6), box(4, .5)]
        self.assertEqual(g.rerank(rows)[2], 1)
        # A width-9 box entirely inside width-12 gives IoU .75.
        rows = [box(0, .8), box(0, .6, width=9), box(0, .5, width=9)]
        self.assertEqual(g.rerank(rows), (rows, 1, 0))

    def test_nontransitive_groups(self):
        rows = [box(0, .9), box(4, .8), box(8, .7), box(8, .6)]
        self.assertEqual(g.rerank(rows), (rows, 2, 0))

    def test_support_tie_original_score_then_index(self):
        rows = [box(3, .5), box(0, .75), box(3, .25)]
        self.assertEqual(g.rerank(rows), (rows, 1, 0))
        rows = [box(3, .5), box(0, .75), box(3, .5)]
        out, _, _ = g.rerank(rows)
        self.assertEqual([r['score'] for r in out], [.75, .5, .5])

    def test_score_floor_and_separate_categories(self):
        rows = [box(0, .8), box(3, .8, category=3), box(3, .8, image=2),
                box(3, .0008), box(0, .9, width=0)]
        self.assertEqual(g.rerank(rows), (rows, 0, 0))
        rows = [box(0, .0015), box(3, .001), box(3, .001)]
        self.assertEqual(g.rerank(rows)[2], 1)

    def test_scalar_equivalence_and_all_cutoff_budgets(self):
        rng = np.random.default_rng(560)
        rows = [box(int(rng.integers(50)), float(rng.choice([.2, .5, .7, .8])),
                    image=i % 2, category=i % 3) for i in range(260)]
        out, _, _ = g.rerank(rows)
        self.assertEqual(out, g.literal_rerank(rows))
        for cut in (.2, .3, .5, .7, .8, 1.):
            def counts(records):
                return sorted((r['image_id'], r['category_id']) for r in records if r['score'] >= cut)
            self.assertEqual(counts(rows), counts(out))

    def test_split_records_recoveries_both_ways(self):
        x = np.array([2, 2, 2, 2, 1, -1, -1, 2])
        y = np.array([-1, -1, 2, 2, -1, 2, -1, -1])
        m = np.array([-1, -1, -1, -1, -1, 1, -1, 2])
        loose = np.array([True, False] * 4)
        flow = g.split_states(x, y, m, loose)
        self.assertEqual([r.sum() for r in flow], [2, 2, 1, 1, 2, 1])

    def test_interval_signs_and_denominators(self):
        n = g.ap.DRAWS + 1
        data = {}
        for a in 'BF':
            for seed in g.ap.SEEDS:
                counts = np.zeros((n, 2, 2, 3, 2), dtype=int)
                flow = np.zeros((n, 2, 2, 6), dtype=int)
                if a == 'B':
                    counts[..., 0, :] = [2, 3]
                    counts[..., 1, :] = [3, 2]
                    counts[..., 2, :] = [5, 1]
                    flow[..., :] = [2, 1, 1, 0, 1, 1]
                data[a, seed] = counts, flow
        summary = g.summarize(data, np.full(n, 50), 10)['B-F']
        self.assertEqual(summary['J_minus_I']['shifted'][1]['point'], [2., -.1])
        self.assertEqual(summary['J_minus_M']['native'][0]['point'], [-4., .1])
        self.assertEqual(summary['low_total']['shifted'][1]['point'], 6.)

    def test_cache_binding_and_output_check(self):
        rows = [box(0, .8), box(3, .6), box(3, .5)]
        jobs = [(rows, g.literal_rerank(rows))]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'timing.json'
            timed = g.time_rerank(jobs, path, {}, 'smoke')
            self.assertEqual(timed['samples'], 3)
            self.assertFalse(path.exists())
            with self.assertRaises(ValueError):
                g.time_rerank([(rows, rows)], path, {}, 'smoke')
            path.write_text('{"binding": {}, "elapsed_ns": [100, 200, 300]}')
            self.assertEqual(g.time_rerank(jobs, path, {}, 'report')['median_ms'], .0002)
            with self.assertRaises(ValueError):
                g.time_rerank(jobs, path, {'other': True}, 'report')


if __name__ == '__main__':
    unittest.main()
