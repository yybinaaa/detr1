"""Duplicate matching, granularity flags and image hashing do what the docstring of label_audit.py promises."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import label_audit as la


def box(cls, b, i=0):
    return {'id': i, 'category_id': cls, 'bbox': b}


class AgreementTests(unittest.TestCase):
    def test_one_to_one_by_class(self):
        a = [box(1, [0, 0, 10, 10]), box(1, [50, 50, 10, 10]), box(2, [0, 0, 10, 10])]
        b = [box(1, [1, 0, 10, 10]), box(2, [100, 100, 10, 10])]
        counts, only_a, only_b, ious = la.agree(a, b, 0.5)
        self.assertEqual(counts, {1: [1, 1, 0], 2: [0, 1, 1]})
        self.assertEqual([x['bbox'] for x in only_a], [[50, 50, 10, 10], [0, 0, 10, 10]])
        self.assertEqual([x['bbox'] for x in only_b], [[100, 100, 10, 10]])
        self.assertEqual(len(ious), 1)

    def test_best_iou_wins_and_threshold(self):
        a = [box(1, [0, 0, 10, 10])]
        b = [box(1, [3, 0, 10, 10]), box(1, [0, 0, 10, 10])]
        counts, _, only_b, ious = la.agree(a, b, 0.5)
        self.assertEqual(counts[1], [1, 0, 1])
        self.assertEqual(only_b[0]['bbox'], [3, 0, 10, 10])
        self.assertAlmostEqual(ious[0], 1.0)
        self.assertEqual(la.agree(a, b[:1], 0.75)[0][1], [0, 1, 1])

    def test_scaled_and_label_key(self):
        b = la.scaled([box(1, [10, 20, 30, 40])], 0.5, 0.25)
        self.assertEqual(b[0]['bbox'], [5, 5, 15, 10])
        self.assertEqual(la.label_key([box(1, [1.04, 2, 3, 4]), box(0, [0, 0, 1, 1])]),
                         la.label_key([box(0, [0, 0, 1, 1]), box(1, [1.0, 2, 3, 4])]))


class GranularityTests(unittest.TestCase):
    def flags(self, anns):
        return sorted(f for f, _, _ in la.relations(anns))

    def test_pair_flags(self):
        self.assertEqual(self.flags([box(1, [0, 0, 10, 10]), box(1, [1, 0, 10, 10])]), ['double'])
        self.assertEqual(self.flags([box(1, [0, 0, 40, 40]), box(1, [5, 5, 10, 10])]), ['nested'])
        self.assertEqual(self.flags([box(1, [0, 0, 10, 10]), box(1, [5, 0, 10, 10])]), ['partial'])
        self.assertEqual(self.flags([box(1, [0, 0, 10, 10]), box(2, [0, 0, 10, 10])]), [])
        self.assertEqual(self.flags([box(1, [0, 0, 10, 10]), box(1, [50, 0, 10, 10])]), [])

    def test_container_and_larger_first(self):
        anns = [box(1, [5, 5, 10, 10]), box(1, [0, 0, 60, 60]), box(1, [30, 30, 10, 10])]
        found = la.relations(anns)
        self.assertEqual(sorted(f for f, _, _ in found), ['container', 'nested', 'nested'])
        self.assertTrue(all(big == 1 for _, big, _ in found))

    def test_degenerate(self):
        image = {'width': 100, 'height': 100}
        self.assertEqual(la.degenerate(box(1, [0, 0, 0, 5]), image), 'empty')
        self.assertEqual(la.degenerate(box(1, [95, 0, 10, 5]), image), 'outside')
        self.assertEqual(la.degenerate(box(1, [10, 10, 1, 5]), image), 'thin')
        self.assertIsNone(la.degenerate(box(1, [10, 10, 5, 5]), image))

    def test_granularity_counts(self):
        images = {1: {'width': 1280, 'height': 960}}
        anns = [{**box(1, b, i), 'image_id': 1}
                for i, b in enumerate([[0, 0, 10, 10], [1, 0, 10, 10], [500, 500, 200, 200]], 1)]
        per_class, flagged = la.granularity(images, {1: anns}, {0: 'a', 1: 'b'}, 5.0)
        self.assertEqual(per_class['b']['flag_boxes'], {'double': 2, 'large': 1})
        self.assertEqual(per_class['a']['boxes'], 0)
        self.assertEqual(len(flagged), 2)


class HashTests(unittest.TestCase):
    def test_dhash_and_pairs(self):
        from PIL import Image
        rng = np.random.default_rng(0)
        base = rng.integers(0, 255, (120, 160), dtype=np.uint8)
        same = la.dhash(Image.fromarray(base))
        brighter = la.dhash(Image.fromarray(np.clip(base.astype(int) + 20, 0, 255).astype(np.uint8)))
        other = la.dhash(Image.fromarray(rng.integers(0, 255, (120, 160), dtype=np.uint8)))
        self.assertEqual(same.shape, (256,))
        pairs, hist = la.near_pairs([same, brighter, other], 8)
        self.assertIn((0, 1), [(i, j) for i, j, _ in pairs])
        self.assertNotIn(2, [j for _, j, _ in pairs])
        hashes = [same, brighter, other]
        within = sum(int((hashes[i] != hashes[j]).sum()) <= 32 for i, j in [(0, 1), (0, 2), (1, 2)])
        self.assertEqual(sum(hist.values()), within)


if __name__ == '__main__':
    unittest.main()
