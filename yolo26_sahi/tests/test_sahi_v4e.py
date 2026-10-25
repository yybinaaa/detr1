"""CPU checks of the SAHI + re-slicing + V4E pipeline with a scripted fake detector.

    python3 -m unittest yolo26_sahi.tests.test_sahi_v4e
"""
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import sahi_v4e as sv  # noqa: E402


class FakeDetector:
    """Returns fixed image-space boxes for every crop that fully contains them.

    Scores are looked up by crop origin (x0, y0), then crop size (w, h), then 'default'.
    """

    def __init__(self, objects):
        self.objects = objects  # list of (x1, y1, x2, y2, cls, {kind: score})
        self.crops = []

    def __call__(self, crops):
        out = []
        for crop in crops:
            x0, y0 = crop.origin
            h, w = crop.shape[:2]
            self.crops.append((x0, y0, w, h))
            rows = []
            for x1, y1, x2, y2, cls, scores in self.objects:
                if x1 >= x0 and y1 >= y0 and x2 <= x0 + w and y2 <= y0 + h:
                    score = scores.get((x0, y0), scores.get((w, h), scores.get('default', 0.0)))
                    rows.append([x1 - x0, y1 - y0, x2 - x0, y2 - y0, score, cls])
            out.append(np.array(rows, dtype=float).reshape(-1, 6))
        return out


class OriginImage(np.ndarray):
    """ndarray whose slices remember their top-left corner, so the fake detector knows where a crop is."""

    def __getitem__(self, key):
        out = super().__getitem__(key)
        if isinstance(key, tuple) and len(key) >= 2 and all(isinstance(k, slice) for k in key[:2]):
            out.origin = (key[1].start or 0, key[0].start or 0)
        return out


def image(width, height):
    img = np.zeros((height, width, 1), dtype=np.uint8).view(OriginImage)
    img.origin = (0, 0)
    return img


class GeometryTest(unittest.TestCase):
    def test_grid_covers_edges_with_step_819(self):
        self.assertEqual(sv.tile_step(1024, 0.2), 819)
        self.assertEqual(sv.grid_starts(4032, 1024, 819), [0, 819, 1638, 2457, 3008])
        self.assertEqual(sv.grid_starts(3024, 1024, 819), [0, 819, 1638, 2000])
        self.assertEqual(sv.grid_starts(1024, 1024, 819), [0])
        self.assertEqual(sv.grid_starts(800, 1024, 819), [0])

    def test_centred_crop_is_shifted_back_inside(self):
        self.assertEqual(sv.centred_crop(50, 50, 1024, 4000, 3000), (0, 0, 1024, 1024))
        self.assertEqual(sv.centred_crop(3990, 2990, 1024, 4000, 3000), (2976, 1976, 1024, 1024))
        self.assertEqual(sv.centred_crop(2000, 1500, 640, 4000, 3000), (1680, 1180, 640, 640))
        self.assertEqual(sv.centred_crop(400, 300, 1280, 800, 600), (0, 0, 800, 600))

    def test_iom_detects_containment(self):
        big, small = [0, 0, 100, 100], [10, 10, 30, 30]
        self.assertAlmostEqual(sv.box_iom(big, small)[0, 0], 1.0)
        self.assertAlmostEqual(sv.box_iou(big, small)[0, 0], 0.04)

    def test_inner_edge_distance_ignores_image_border(self):
        views = sv.base_views(2000, 1024, sv.merged_config())
        first = views[0]  # x 0..1024, image border on left/top/bottom
        self.assertEqual(set(first.inner_edges), {'right'})
        self.assertEqual(sv.inner_edge_distance(np.array([10, 10, 950, 50]), first), 74)
        self.assertEqual(sv.inner_edge_distance(np.array([0, 0, 50, 50]), first), 974)

    def test_nms_is_classwise(self):
        dets = np.array([[0, 0, 10, 10, 0.9, 0, 0], [0, 0, 10, 10, 0.8, 0, 1], [0, 0, 10, 10, 0.7, 1, 0]], float)
        kept = sv.nms(dets, 0.5)
        self.assertEqual(kept[:, 4].tolist(), [0.9, 0.7])


class PipelineTest(unittest.TestCase):
    cfg = sv.merged_config()

    def test_base_views_count_and_full_image(self):
        views = sv.base_views(4032, 3024, self.cfg)
        self.assertEqual(sum(v.kind == 'tile' for v in views), 5 * 4)
        self.assertEqual(views[-1].kind, 'full')

    def test_strong_object_survives_and_no_extra_views(self):
        det = FakeDetector([(500, 500, 600, 600, 0, {'default': 0.9})])
        stages, trace = sv.run(det, image(2000, 2000), self.cfg)
        self.assertEqual(len(stages['v4e']), 1)
        self.assertEqual(trace['reslices'], 0)
        self.assertEqual(trace['regions'], [])
        self.assertEqual(len(det.crops), trace['base_views'])

    def test_low_score_triggers_reslice_and_reslice_box_enters_v3e(self):
        # Low score (0.12) in every fixed tile and the whole image; the re-slice centred on the box,
        # which starts at (513, 0), sees it at 0.6.
        obj = (990, 300, 1060, 360, 2, {'default': 0.12, (513, 0): 0.6})
        det = FakeDetector([obj])
        stages, trace = sv.run(det, image(2000, 2000), self.cfg)
        self.assertEqual(trace['reslices'], 1)
        self.assertEqual(len(stages['sahi_base']), 0)
        self.assertEqual(len(stages['v3e']), 1)
        self.assertAlmostEqual(stages['v3e'][0, 4], 0.6)

    def test_border_candidate_has_priority_over_low_score(self):
        views = sv.base_views(4000, 1024, self.cfg)
        tile0 = views[0]
        border = np.array([[900, 400, 990, 480, 0.30, 0, tile0.id]])   # 34 px from the inner edge at 1024
        low = np.array([[3000, 400, 3060, 460, 0.20, 1, views[-1].id]])
        chosen, priorities = sv.reslice_views(np.concatenate([low, border]), views, 4000, 1024, self.cfg, len(views))
        self.assertEqual([round(p, 2) for p in priorities], [2.30, 1.20])
        self.assertEqual(chosen[0].x0, 433)

    def test_reslice_dedupe_and_cap(self):
        views = sv.base_views(6000, 1024, self.cfg)
        full = views[-1].id
        cands = [[x, 400, x + 40, 440, 0.2, 0, full] for x in (2000, 2100, 2300, 2900, 3500, 4100, 4700)]
        chosen, _ = sv.reslice_views(np.array(cands, float), views, 6000, 1024, self.cfg, len(views))
        self.assertEqual(len(chosen), 4)
        starts = [v.x0 for v in chosen]
        for i, a in enumerate(starts):
            for b in starts[i + 1:]:
                self.assertGreater(abs(a - b), 192)

    def test_reslice_skips_fixed_tile_start(self):
        views = sv.base_views(2000, 2000, self.cfg)
        cand = np.array([[1300, 500, 1400, 600, 0.2, 0, views[-1].id]])   # centred crop starts at (838, 38)
        self.assertEqual(len(sv.reslice_views(cand, views, 2000, 2000, self.cfg, len(views))[0]), 1)
        cand = np.array([[1281, 462, 1381, 562, 0.2, 0, views[-1].id]])   # centred crop starts at (819, 0) = tile
        self.assertEqual(len(sv.reslice_views(cand, views, 2000, 2000, self.cfg, len(views))[0]), 0)

    def test_weak_regions_cluster_by_iom_and_count_views(self):
        pool = np.array([
            [100, 100, 200, 200, 0.15, 1, 0],
            [120, 120, 160, 160, 0.10, 1, 1],   # inside the first: IoM 1.0, IoU 0.16
            [100, 100, 200, 200, 0.12, 1, 0],   # same view as the representative
            [900, 900, 950, 950, 0.07, 3, 2],
            [500, 500, 560, 560, 0.16, 2, 0],   # covered by a V3E box of the same class
        ], float)
        v3e = np.array([[505, 505, 560, 560, 0.5, 2, 0]], float)
        regions = sv.weak_regions(pool, v3e, self.cfg)
        self.assertEqual(len(regions), 2)
        self.assertEqual(regions[0]['class'], 1)
        self.assertEqual(regions[0]['views'], 2)
        self.assertAlmostEqual(regions[0]['priority'], 0.175)
        self.assertEqual(len(regions[0]['members']), 3)
        self.assertEqual(regions[1]['class'], 3)

    def test_close_regions_merge_and_cap_two(self):
        pool = np.array([
            [100, 100, 140, 140, 0.17, 0, 0],
            [200, 100, 240, 140, 0.16, 1, 0],   # 100 px away: merged into the first region
            [1000, 1000, 1040, 1040, 0.15, 0, 0],
            [2000, 2000, 2040, 2040, 0.14, 0, 0],   # third region: over the cap
        ], float)
        regions = sv.weak_regions(pool, sv.empty(), self.cfg)
        self.assertEqual(len(regions), 2)
        self.assertEqual(regions[0]['merged_classes'], [0, 1])
        self.assertEqual(sorted(regions[0]['members'][:, 5].tolist()), [0, 1])

    def test_dual_scale_recheck_confirms_and_appends(self):
        # A weak object: 0.10 everywhere in the first round, 0.40 in the 640 re-check crop only.
        weak = (1500, 1500, 1530, 1530, 4, {'default': 0.10, (640, 640): 0.40})
        strong = (300, 300, 400, 400, 0, {'default': 0.9})
        det = FakeDetector([weak, strong])
        stages, trace = sv.run(det, image(3000, 3000), self.cfg)
        self.assertEqual(len(stages['v3e']), 1)
        self.assertEqual(len(stages['v4e']), 2)
        self.assertEqual(trace['v4e_added'], 1)
        added = stages['v4e'][stages['v4e'][:, 5] == 4][0]
        self.assertAlmostEqual(added[4], 0.40)
        kinds = [v['kind'] for v in trace['views']]
        self.assertEqual(kinds.count('recheck_640'), 1)
        self.assertEqual(kinds.count('recheck_1280'), 1)

    def test_recheck_needs_same_class(self):
        weak = (1500, 1500, 1530, 1530, 4, {'default': 0.08})   # below the 0.10 confirmation score
        other = (1500, 1500, 1530, 1530, 5, {'default': 0.0, (640, 640): 0.40})
        stages, trace = sv.run(FakeDetector([weak, other]), image(3000, 3000), self.cfg)
        self.assertEqual(trace['v4e_added'], 0)
        self.assertEqual(len(stages['v4e']), 0)

    def test_append_rule_keeps_base_and_rejects_overlap(self):
        base = np.array([[0, 0, 100, 100, 0.5, 0, 0]], float)
        confirmed = np.array([[5, 5, 100, 100, 0.3, 0, 9], [300, 300, 340, 340, 0.2, 0, 9],
                              [0, 0, 100, 100, 0.3, 1, 9]], float)
        final, added = sv.append_new(base, confirmed, self.cfg)
        self.assertEqual(added, 2)
        self.assertEqual(final[0].tolist(), base[0].tolist())

    def test_at_most_eight_extra_views(self):
        rng = np.random.default_rng(0)
        objs = []
        for _ in range(40):
            x, y = rng.integers(0, 3800, 2)
            objs.append((x, y, x + 30, y + 30, int(rng.integers(0, 6)), {'default': float(rng.uniform(0.05, 0.3))}))
        det = FakeDetector(objs)
        _, trace = sv.run(det, image(4000, 4000), self.cfg)
        self.assertLessEqual(len(trace['views']) - trace['base_views'], 8)
        self.assertEqual(len(det.crops), len(trace['views']))


class SliceDatasetTest(unittest.TestCase):
    def test_clip_keeps_boxes_mostly_inside(self):
        import make_slice_dataset as msd
        labels = np.array([[0, 100, 100, 200, 200],     # inside
                           [1, 1000, 100, 1100, 200],   # 24% inside the tile ending at 1024: kept, clipped
                           [2, 1020, 100, 1120, 200],   # 4% inside: dropped
                           [3, 1023, 100, 1200, 101]], float)  # 1 px tall: dropped
        out = msd.clip_to_tile(labels, 0, 0, 1024, 1024, 0.10, 2)
        self.assertEqual(out[:, 0].tolist(), [0, 1])
        self.assertEqual(out[1, 1:].tolist(), [1000, 100, 1024, 200])
        shifted = msd.clip_to_tile(labels, 819, 0, 1024, 1024, 0.10, 2)
        self.assertEqual(shifted[0, 1:].tolist(), [181, 100, 281, 200])
        line = msd.yolo_lines(out[:1], 1024, 1024)
        self.assertEqual(line, '0 0.146484 0.146484 0.097656 0.097656\n')


if __name__ == '__main__':
    unittest.main()
