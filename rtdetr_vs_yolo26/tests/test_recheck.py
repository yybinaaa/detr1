"""Re-check probe (recheck_core.py, recheck_eval.py): geometry, NMS, the V4E pipeline and CR fusions with a fake
detector; variant enumeration and the gate. The COCO part needs pycocotools (CPU regression workflow and
`run.sh checks` on the server)."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import recheck_core as rc  # noqa: E402
import recheck_eval  # noqa: E402

HAS_COCO = importlib.util.find_spec('pycocotools') is not None
CLASSES = ['overlap', 'porosity', 'slag', 'spatter', 'undercut', 'weld']


class SceneDetector:
    """Fake detector over objects (x1, y1, x2, y2, class, base score) in image pixels: an object fully inside
    a crop is returned in crop pixels; its score rises as the crop gets smaller (zoom), capped at 0.95."""

    def __init__(self, image_shape, objects, zoom_gain=0.0):
        self.h, self.w = image_shape
        self.objects = np.asarray(objects, dtype=float).reshape(-1, 6)
        self.zoom_gain = zoom_gain
        self.calls = 0

    def __call__(self, crops):
        out = []
        for crop in crops:
            self.calls += 1
            x0, y0 = crop.offset
            ch, cw = crop.shape[:2]
            zoom = self.w / cw
            rows = []
            for x1, y1, x2, y2, cls, s in self.objects:
                if x1 >= x0 and y1 >= y0 and x2 <= x0 + cw and y2 <= y0 + ch:
                    score = min(0.95, s + self.zoom_gain * (zoom - 1))
                    rows.append([x1 - x0, y1 - y0, x2 - x0, y2 - y0, score, cls])
            out.append(np.asarray(rows, dtype=float).reshape(-1, 6))
        return out


class OffsetImage:
    """An image whose slices remember their offset, so the fake detector knows where a crop came from."""

    def __init__(self, h, w):
        self.shape = (h, w, 3)

    def __getitem__(self, key):
        ys, xs = key
        crop = np.zeros((ys.stop - ys.start, xs.stop - xs.start, 3), dtype=np.uint8).view(_Crop)
        crop.offset = (xs.start, ys.start)
        return crop


class _Crop(np.ndarray):
    offset = (0, 0)


def naive_nms(dets, thr):
    """Reference class-wise greedy NMS with the full IoU matrix (as in PR #47)."""
    order = np.argsort(-dets[:, 4], kind='stable')
    d = dets[order]
    keep = np.ones(len(d), dtype=bool)
    iou = rc.box_iou(d[:, :4], d[:, :4])
    same = d[:, 5][:, None] == d[:, 5][None, :]
    for i in range(len(d)):
        if keep[i]:
            sup = (iou[i] > thr) & same[i]
            sup[:i + 1] = False
            keep &= ~sup
    return d[keep]


def random_dets(rng, n, classes=3, size=1000):
    xy = rng.uniform(0, size, (n, 2))
    wh = rng.uniform(5, 120, (n, 2))
    return np.concatenate([xy, xy + wh, rng.uniform(0, 1, (n, 1)), rng.integers(0, classes, (n, 1)),
                           np.zeros((n, 1))], axis=1)


class GeometryAndNmsTests(unittest.TestCase):
    def test_centred_crop_stays_inside(self):
        self.assertEqual(rc.centred_crop(10, 10, 640, 640, 4096, 3072), (0, 0, 640, 640))
        self.assertEqual(rc.centred_crop(4090, 3070, 640, 640, 4096, 3072), (3456, 2432, 640, 640))
        self.assertEqual(rc.centred_crop(100, 100, 5000, 5000, 4096, 3072), (0, 0, 4096, 3072))

    def test_magnify_views_keep_aspect_ratio(self):
        cfg = rc.check_cr(rc.merged(rc.CR_DEFAULTS, {'crop': {'mode': 'magnify', 'factors': [1.6, 2.5]}}))
        views = rc.cr_views([{'center': (2048, 1536)}], 4096, 3072, cfg)
        self.assertEqual([(v.w, v.h) for v in views], [(2560, 1920), (1638, 1229)])
        self.assertEqual([v.scale for v in views], [0, 1])

    def test_bad_cr_config_is_rejected(self):
        for bad in ({'band': [0.3, 0.2]}, {'crop': {'mode': 'magnify', 'factors': [0.8]}},
                    {'crop': {'mode': 'zoom'}}, {'max_regions': 0}):
            with self.assertRaises(ValueError):
                rc.check_cr(rc.merged(rc.CR_DEFAULTS, bad))

    def test_nms_matches_full_matrix_reference(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            dets = random_dets(rng, 200)
            for thr in (0.3, 0.5, 0.7):
                np.testing.assert_array_equal(rc.nms(dets, thr), naive_nms(dets, thr))

    def test_nms_then_threshold_equals_threshold_then_nms(self):
        rng = np.random.default_rng(1)
        dets = random_dets(rng, 300)
        a = rc.nms(dets, 0.5)
        np.testing.assert_array_equal(a[a[:, 4] >= 0.18], rc.nms(dets[dets[:, 4] >= 0.18], 0.5))


class V4eTests(unittest.TestCase):
    def setUp(self):
        self.h, self.w = 3072, 4096
        # A confident object, a weak one that zoom confirms, and a weak one too small to clear 0.10 anywhere.
        self.objects = [[500, 500, 560, 560, 1, 0.60], [2000, 1500, 2030, 1530, 1, 0.07],
                        [3500, 2500, 3510, 2510, 3, 0.01]]

    def run_pipeline(self, zoom_gain):
        det = SceneDetector((self.h, self.w), self.objects, zoom_gain)
        stages, trace = rc.run_v4e(det, OffsetImage(self.h, self.w), {'first_round': {'conf': 0.001}})
        return stages, trace, det

    def test_thresholded_stages_are_the_all_stages_cut_at_018(self):
        stages, _, _ = self.run_pipeline(zoom_gain=0.0)
        for s in ('sahi_base', 'v3e'):
            np.testing.assert_array_equal(stages[s], stages[f'{s}_all'][stages[f'{s}_all'][:, 4] >= 0.18])
        self.assertTrue((stages['v4e'][:, 4] >= 0.10).all())

    def test_weak_object_confirmed_by_recheck_is_appended(self):
        stages, trace, det = self.run_pipeline(zoom_gain=0.02)
        tiles = len(rc.base_views(self.w, self.h, rc.V4E_DEFAULTS)) - 1
        self.assertEqual(trace['base_views'], tiles + 1)
        self.assertGreaterEqual(len(trace['regions']), 1)
        added = stages['v4e'][len(stages['v3e']):]
        self.assertEqual(trace['v4e_added'], len(added))
        self.assertTrue(any(abs(r[0] - 2000) < 1 and r[5] == 1 for r in stages['v4e']))
        self.assertEqual(det.calls, sum(trace['timing']['crops'].values()))

    def test_all_stages_keep_low_scores(self):
        stages, _, _ = self.run_pipeline(zoom_gain=0.0)
        self.assertTrue((stages['v3e_all'][:, 4] < 0.18).any())


class CrTests(unittest.TestCase):
    def setUp(self):
        # Two porosity candidates far apart (weak), one confident spatter, one weak spatter covered by it.
        self.base = np.array([[100, 100, 130, 130, 0.30, 1], [3000, 2000, 3020, 2020, 0.20, 1],
                              [1000, 1000, 1100, 1100, 0.90, 3], [1005, 1002, 1098, 1101, 0.25, 3]], dtype=float)
        self.cfg = rc.check_cr(rc.merged(rc.CR_DEFAULTS, {'band': [0.15, 0.50], 'max_regions': 4,
                                                          'crop': {'mode': 'magnify', 'factors': [1.6, 2.5]}}))

    def test_regions_skip_covered_candidates_and_rank_by_score(self):
        member, regions = rc.cr_regions(self.base, self.cfg)
        self.assertEqual(member.tolist(), [0, 1, -1, -1])
        self.assertEqual([r['max_score'] for r in regions], [0.30, 0.20])

    def test_region_prefix_property(self):
        rng = np.random.default_rng(2)
        for _ in range(30):
            dets = random_dets(rng, 120, size=4000)[:, :6]
            full_m, full_r = rc.cr_regions(dets, rc.merged(self.cfg, {'max_regions': 4}))
            for k in (1, 2, 3):
                m, r = rc.cr_regions(dets, rc.merged(self.cfg, {'max_regions': k}))
                expect = np.where(full_m < k, full_m, -1)
                np.testing.assert_array_equal(m, expect)
                self.assertEqual([x['members'] for x in r], [x['members'] for x in full_r[:k]])

    def recheck_rows(self, rows):
        """views for 2 regions x 2 scales; rows: (view id, x1, y1, x2, y2, score, class)."""
        views = np.array([[0, 0, 0, 0, 0, 10, 10], [1, 0, 1, 0, 0, 10, 10],
                          [2, 1, 0, 0, 0, 10, 10], [3, 1, 1, 0, 0, 10, 10]], dtype=np.int64)
        rec = np.array([[x1, y1, x2, y2, s, c, v] for v, x1, y1, x2, y2, s, c in rows], dtype=float).reshape(-1, 7)
        member = np.array([0, 1, -1, -1])
        return member, views, rec

    def test_rescore_rerank_refine(self):
        member, views, rec = self.recheck_rows([(1, 102, 98, 131, 129, 0.70, 1)])  # region 0, scale 1
        out, n = rc.fuse_cr(self.base, member, views, rec, 'rescore', 2, [0, 1], self.cfg)
        self.assertEqual(n, 4)
        self.assertAlmostEqual(out[0, 4], 0.70)
        self.assertAlmostEqual(out[1, 4], 0.20)  # region 1 saw nothing: unchanged
        np.testing.assert_array_equal(out[0, :4], self.base[0, :4])
        out, _ = rc.fuse_cr(self.base, member, views, rec, 'rerank', 2, [0, 1], self.cfg)
        self.assertAlmostEqual(out[1, 4], 0.10)  # demoted x0.5
        out, _ = rc.fuse_cr(self.base, member, views, rec, 'refine', 2, [0, 1], self.cfg)
        np.testing.assert_array_equal(out[0, :4], [102, 98, 131, 129])
        self.assertEqual(len(out), len(self.base))

    def test_k_and_scales_select_views(self):
        member, views, rec = self.recheck_rows([(1, 102, 98, 131, 129, 0.70, 1)])
        out, n = rc.fuse_cr(self.base, member, views, rec, 'rescore', 2, [0], self.cfg)
        self.assertEqual(n, 2)
        self.assertAlmostEqual(out[0, 4], 0.30)  # the confirming box came from scale 1
        out, n = rc.fuse_cr(self.base, member, views, rec, 'rerank', 1, [0, 1], self.cfg)
        self.assertEqual(n, 2)
        self.assertAlmostEqual(out[1, 4], 0.20)  # region 1 not re-checked with k = 1: not demoted

    def test_unconfirmed_or_wrong_class_changes_nothing(self):
        member, views, rec = self.recheck_rows([(0, 102, 98, 131, 129, 0.08, 1), (0, 100, 100, 130, 130, 0.9, 2)])
        for fusion in ('rescore', 'refine', 'append'):
            out, _ = rc.fuse_cr(self.base, member, views, rec, fusion, 2, [0, 1], self.cfg)
            np.testing.assert_array_equal(out, self.base)

    def test_append_adds_only_new_boxes(self):
        # A confirmed box on top of the candidate (duplicate) and one beside it (IoU < 0.5 but IoM >= 0.5).
        member, views, rec = self.recheck_rows([(0, 101, 101, 129, 129, 0.8, 1), (0, 100, 100, 115, 115, 0.6, 1)])
        out, _ = rc.fuse_cr(self.base, member, views, rec, 'append', 2, [0, 1], self.cfg)
        self.assertEqual(len(out), len(self.base) + 1)
        np.testing.assert_array_equal(out[-1], [100, 100, 115, 115, 0.6, 1])

    def test_run_cr_with_fake_detector(self):
        h, w = 3072, 4096
        det = SceneDetector((h, w), [[100, 100, 130, 130, 1, 0.30], [3000, 2000, 3020, 2020, 1, 0.20]], 0.2)
        res, trace = rc.run_cr(det, OffsetImage(h, w), self.base, self.cfg)
        self.assertEqual(trace['regions'], 2)
        self.assertEqual(trace['views'], 4)
        self.assertEqual(det.calls, 4)
        self.assertEqual(res['views'].shape, (4, 7))
        out, _ = rc.fuse_cr(self.base, res['member_region'], res['views'], res['recheck'], 'rescore', 2, [0, 1],
                            self.cfg)
        self.assertGreater(out[0, 4], 0.30)
        self.assertGreater(out[1, 4], 0.20)


def fake_metrics(ap, rec_por, rec_spa):
    part = {'ap50_95': ap, 'ap50': ap, 'recall_1fppi': rec_por,
            'classes': {c: {'ap50_95': ap, 'ap50': ap, 'recall_1fppi': {'porosity': rec_por, 'spatter': rec_spa}.get(c),
                            'recall_p90': None} for c in CLASSES}}
    return part


class EvalLogicTests(unittest.TestCase):
    EV = {'grid': {'k': 2, 'fusions': ['append', 'rescore', 'rerank', 'refine']},
          'sweep': {'k': [1, 2, 4], 'fusions': ['rescore', 'refine']}, 'tta': {'nms_iou': 0.5, 'wbf_iou': 0.55},
          'gate': {'model': 'KDG18', 'reference': 'A6', 'ap_gain': 0.3, 'recall_gain': 2.0,
                   'recall_classes': ['porosity', 'spatter']}}

    def manifest(self, modes=('base', 's1600', 'cr', 'v4e')):
        cr = {'p': rc.merged(rc.CR_DEFAULTS, {'crop': {'mode': 'magnify', 'factors': [1.6, 2.5]}})}
        return {'modes': list(modes), 'config': {'cr': cr}}

    def test_variant_names(self):
        names = recheck_eval.variant_names(self.manifest(), self.EV)
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(names[:4], ['base', 's1600', 'tta_nms', 'tta_wbf'])
        cr = [n for n in names if n.startswith('cr:')]
        # grid 4 + sweep 2 fusions x 3 k x 3 scale sets, minus the 2 shared k2/s01 entries
        self.assertEqual(len(cr), 4 + 2 * 3 * 3 - 2)
        self.assertEqual(recheck_eval.parse_cr('cr:p:refine:k4:s01'), ('p', 'refine', 4, [0, 1]))
        self.assertEqual(recheck_eval.variant_names(self.manifest(('base', 'v4e')), self.EV)[1:],
                         [f'v4e:{s}' for s in rc.V4E_STAGES])

    def test_halves_partition_sorted_ids(self):
        h = recheck_eval.halves([5, 1, 3, 2, 4])
        self.assertEqual(h, {'all': [1, 2, 3, 4, 5], 'A': [1, 3, 5], 'B': [2, 4]})

    def test_cost(self):
        m = {'train_size': 1280, 'large_size': 1600,
             'timing': {'base_seconds': 0.04, 's1600_seconds': 0.06, 'v4e_seconds': 1.0, 'v4e_views_per_image': 25,
                        'cr': {'p': {'seconds_per_crop': 0.03}}}}
        self.assertAlmostEqual(recheck_eval.cost(m, 's1600', None)['canvases'], 1.5625)
        c = recheck_eval.cost(m, 'cr:p:rescore:k2:s01', [4, 2])
        self.assertAlmostEqual(c['canvases'], 4.0)
        self.assertAlmostEqual(c['seconds'], 0.04 + 3 * 0.03)

    def runs(self, deltas_a, deltas_b, large_b=0.0, large_cheaper=False):
        runs = {}
        for seed in (42, 43, 44):
            base = {p: fake_metrics(0.50, 0.30, 0.50) for p in ('all', 'A', 'B')}
            variants = {'base': {**base, 'cost': {'seconds': 0.04}}}
            for name in deltas_a:
                variants[name] = {'all': fake_metrics(0.50, 0.30, 0.50),
                                  'A': fake_metrics(0.50 + deltas_a[name] / 100, 0.30, 0.50),
                                  'B': fake_metrics(0.50 + deltas_b[name] / 100, 0.30, 0.50),
                                  'cost': {'seconds': 0.2}}
            variants['s1600'] = {'all': base['all'], 'A': base['A'], 'B': fake_metrics(0.50 + large_b / 100, 0.3, 0.5),
                                 'cost': {'seconds': 0.5 if large_cheaper is False else 0.1}}
            runs[f'KDG18_s{seed}_best'] = {'experiment': 'KDG18', 'seed': seed, 'variants': variants}
        return runs

    def test_gate_selects_on_a_and_checks_on_b(self):
        g = recheck_eval.gate(self.runs({'cr:x': 0.8, 'cr:y': 0.2}, {'cr:x': 0.1, 'cr:y': 0.9}), self.EV)
        self.assertEqual(g['ap']['selected_on_A'], 'cr:x')
        self.assertAlmostEqual(g['ap']['B_mean_delta'], 0.1)
        self.assertFalse(g['ap']['effect'])
        self.assertFalse(g['passed'])
        g = recheck_eval.gate(self.runs({'cr:x': 0.8, 'cr:y': 0.2}, {'cr:x': 0.5, 'cr:y': 0.0}), self.EV)
        self.assertTrue(g['ap']['effect'])
        self.assertTrue(g['passed'])

    def test_gate_needs_to_match_the_larger_input(self):
        runs = self.runs({'cr:x': 0.8}, {'cr:x': 0.5}, large_b=0.9, large_cheaper=True)
        g = recheck_eval.gate(runs, self.EV)
        self.assertTrue(g['ap']['effect'])
        self.assertFalse(g['ap']['versus_s1600']['ok'])  # slower than s1600 and worse
        self.assertFalse(g['passed'])


@unittest.skipUnless(HAS_COCO, 'pycocotools not installed')
class EvalCocoTests(unittest.TestCase):
    def test_rescore_lifts_ap_and_base_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            images = [{'id': i, 'file_name': f'{i}.jpg', 'width': 4096, 'height': 3072} for i in range(4)]
            anns, aid = [], 1
            for i in range(4):
                for j, cls in enumerate(range(6)):
                    anns.append({'id': aid, 'image_id': i, 'category_id': cls, 'iscrowd': 0, 'area': 3600,
                                 'bbox': [200 + 400 * j, 300, 60, 60]})
                    aid += 1
            gt = {'images': images, 'annotations': anns,
                  'categories': [{'id': k, 'name': n} for k, n in enumerate(CLASSES)]}
            (tmp / 'val.json').write_text(json.dumps(gt))
            # base: every GT found, porosity TP at 0.20 below a porosity false positive at 0.40
            base, member, views, rec = [], [], [], []
            for i in range(4):
                for j, cls in enumerate(range(6)):
                    s = 0.20 if cls == 1 else 0.9
                    base.append([i, 200 + 400 * j, 300, 260 + 400 * j, 360, s, cls])
                    member.append(0 if cls == 1 else -1)
                base.append([i, 3000, 2500, 3060, 2560, 0.40, 1])
                member.append(-1)
                views += [[i, 0, 0, 0, 0, 0, 2048, 1536], [i, 1, 0, 1, 0, 0, 1024, 768]]
                rec.append([i, 601, 301, 661, 361, 0.85, 1, 0])
            out = tmp / 'probe' / 'R_s42_best'
            out.mkdir(parents=True)
            cr_cfg = rc.merged(rc.CR_DEFAULTS, {'crop': {'mode': 'magnify', 'factors': [1.6, 2.5]}})
            np.savez_compressed(out / 'raw.npz', image_ids=np.arange(4), base=np.asarray(base, float),
                                cr__p__member=np.asarray(member), cr__p__views=np.asarray(views, float),
                                cr__p__recheck=np.asarray(rec, float),
                                cr__p__regions=np.zeros((0, 6)))
            manifest = {'run_name': 'R_s42', 'experiment': 'R', 'seed': 42, 'weights': 'best', 'modes': ['base', 'cr'],
                        'config': {'cr': {'p': cr_cfg}}, 'train_size': 1280, 'large_size': None,
                        'timing': {'base_seconds': 0.04, 'cr': {'p': {'seconds_per_crop': 0.03}}}}
            (out / 'manifest.json').write_text(json.dumps(manifest))
            recheck_eval._RUNS.clear()
            recheck_eval._init(tmp / 'val.json')
            ev = {'tta': {'nms_iou': 0.5, 'wbf_iou': 0.55}}
            _, _, b = recheck_eval.score_variant((str(out), 'base', ev))
            _, _, r = recheck_eval.score_variant((str(out), 'cr:p:rescore:k2:s01', ev))
            self.assertLess(b['all']['classes']['porosity']['ap50'], 0.99)
            self.assertAlmostEqual(r['all']['classes']['porosity']['ap50'], 1.0, places=6)
            self.assertAlmostEqual(r['all']['classes']['weld']['ap50'], b['all']['classes']['weld']['ap50'])
            self.assertEqual(r['cost']['views_per_image'], 2.0)
            self.assertEqual(r['A']['images'], 2)


if __name__ == '__main__':
    unittest.main()
