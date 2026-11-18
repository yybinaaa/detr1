"""The distillation entries differ only where they say, the distillation losses vanish when the student
matches its target, and on small real RT-DETR models the extra student passes reproduce the trainer's own
decoding, general distillation points are decoded by the teacher, the DSI projector trains with the model
and GAM adapts its weight, while gradients reach the student only."""
import copy
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import common  # noqa: E402

DESCRIPTIVE = {'id', 'title', 'role', 'base', 'change'}
DETECTOR_STUDENTS = ['DF18', 'DQ18', 'DFQ18', 'DFQ18K', 'KDG18', 'KDGK18', 'KDS18', 'KDGF18',
                     'KDP18', 'KDM18', 'KDR18', 'KDA18', 'TQI18', 'TQS18', 'TQIF18', 'FLI18', 'FLS18',
                     'DW18', 'DWC18', 'FGD18', 'FGDS18', 'FGDN18', 'PKD18', 'OCW18', 'OCW18W']
GT_AWARE = {'KDP18': {'gt_points': 10}, 'KDM18': {'matched_iou_weight': True}, 'KDR18': {'matched_iou_target': True},
            'KDA18': {'gt_points': 10, 'matched_iou_weight': True, 'matched_iou_target': True}}
# teacher quality floor: (base, its distill block changed to) -- FLI18 and FLS18 keep only KDG18's teacher
FLOORS = {'TQI18': ('KDG18', {'score_floor': 'teacher_iou'}), 'TQS18': ('KDG18', {'score_floor': 'teacher_score'}),
          'TQIF18': ('KDGF18', {'score_floor': 'teacher_iou'}),
          'FLI18': (None, {'feature_weight': 0, 'feature_tau': 1.0, 'logit_weight': 0, 'score_floor': 'teacher_iou'}),
          'FLS18': (None, {'feature_weight': 0, 'feature_tau': 1.0, 'logit_weight': 0, 'score_floor': 'teacher_score'})}
TEACHER_KEYS = ('teacher', 'teacher_native_config', 'teacher_weights', 'teacher_weights_sha256')
# from the small-defect literature (BCKD point weights, FGD focal distillation): (base, its distill block changed to)
LITERATURE = {'DW18': ('KDG18', {'point_weight': 'difference'}), 'DWC18': ('KDG18', {'point_weight': 'difference_cls'}),
              'FGD18': ('KDGF18', {'feature_weight': 1, 'feature_tau': 0.5, 'feature_loss': 'fgd'}),
              'FGDS18': ('KDGF18', {'feature_weight': 1, 'feature_tau': 0.5, 'feature_loss': 'fgd',
                                    'feature_levels': [0]}),
              # issue 106 skipped FGD18 / FGDS18 on their feature-loss scale: FGD on PKD-standardised maps, and PKD
              'FGDN18': ('KDGF18', {'feature_weight': 1, 'feature_tau': 0.5, 'feature_loss': 'fgd',
                                    'feature_norm': 'standardize'}),
              'PKD18': ('KDGF18', {'feature_weight': 10, 'feature_loss': 'pkd'})}
# after issue 110: KDGF18's CWD without the teacher's outlier cells (base, its distill block changed to)
OUTLIER_CWD = {'OCW18': ('KDGF18', {'feature_outlier_share': 0.01}),
               'OCW18W': ('KDGF18', {'feature_outlier_share': 0.01, 'feature_weight': 10})}
STUDENTS = DETECTOR_STUDENTS + ['VD18']
DINOV2_COMMIT = '7764ea0f912e53c92e82eb78a2a1631e92725fc8'
DINOV2_WEIGHTS_SHA256 = '0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73'  # reported in issue 92


def rtdetr_available():
    """torch plus rtdetr_pytorch's model package (DETR environment, or torchvision with datapoints)."""
    if importlib.util.find_spec('torch') is None:
        return False
    sys.path.insert(0, str(common.REPO / 'rtdetr_pytorch'))
    try:
        import src.zoo.rtdetr  # noqa: F401
    except Exception:
        return False
    return True


class DefinitionTests(unittest.TestCase):
    def test_r18a_is_a2_with_the_a6_augmentation_and_early_stopping(self):
        a2, r18a = common.experiment('A2'), common.experiment('R18A')
        self.assertEqual((r18a['augment'], r18a['early_stop_patience'], r18a['base']), ('official', 20, 'A2'))
        self.assertEqual(common.experiment('A6')['augment'], 'official')
        a2.pop('role')
        same = {k: v for k, v in r18a.items() if k not in DESCRIPTIVE | {'augment', 'early_stop_patience'}}
        self.assertEqual(same, {k: v for k, v in a2.items() if k not in DESCRIPTIVE | {'augment'}})

    def test_students_are_r18a_plus_a_distill_block(self):
        r18a = common.experiment('R18A')
        for exp_id in STUDENTS:
            with self.subTest(exp_id):
                e = common.experiment(exp_id)
                self.assertEqual(e['base'], 'R18A')
                distill = e.pop('distill')
                self.assertEqual({k: v for k, v in e.items() if k not in DESCRIPTIVE},
                                 {k: v for k, v in r18a.items() if k not in DESCRIPTIVE})
                import distill as kd
                kd.check_spec(distill)
                if 'teacher' in distill:  # FGD's temperature is 0.5
                    self.assertEqual(distill['feature_tau'], 0.5 if distill.get('feature_loss') == 'fgd' else 1.0)

    def test_weights_and_teachers(self):
        got = {e: (common.experiment(e)['distill']['feature_weight'], common.experiment(e)['distill']['logit_weight'],
                   common.experiment(e)['distill']['teacher'], common.experiment(e)['distill'].get('general_points', 0))
               for e in DETECTOR_STUDENTS}
        self.assertEqual(got, {'DF18': (5, 0, 'A6', 0), 'DQ18': (0, 1, 'A6', 0), 'DFQ18': (5, 1, 'A6', 0),
                               'DFQ18K': (5, 1, 'V3K', 0), 'KDG18': (0, 1, 'A6', 300), 'KDGK18': (0, 1, 'V3K', 300),
                               'KDS18': (0, 1, 'A6', 300), 'KDGF18': (5, 1, 'A6', 300),
                               **{e: (0, 1, 'A6', 300) for e in GT_AWARE},
                               'TQI18': (0, 1, 'A6', 300), 'TQS18': (0, 1, 'A6', 300), 'TQIF18': (5, 1, 'A6', 300),
                               'FLI18': (0, 0, 'A6', 0), 'FLS18': (0, 0, 'A6', 0),
                               'DW18': (0, 1, 'A6', 300), 'DWC18': (0, 1, 'A6', 300),
                               'FGD18': (1, 1, 'A6', 300), 'FGDS18': (1, 1, 'A6', 300),
                               'FGDN18': (1, 1, 'A6', 300), 'PKD18': (10, 1, 'A6', 300),
                               'OCW18': (5, 1, 'A6', 300), 'OCW18W': (10, 1, 'A6', 300)})
        for exp_id in DETECTOR_STUDENTS + ['KDG50']:
            d = common.experiment(exp_id)['distill']
            teacher = common.experiment(d['teacher'])
            self.assertEqual(d['teacher_native_config'], teacher['native_config'])
            self.assertEqual(d['teacher_weights'], f"outputs/rtdetr_vs_yolo26/{d['teacher']}_s42/best.pth")
        # The pinned hashes are the seed 42 best checkpoints recorded on the server earlier.
        self.assertEqual(common.experiment('DF18')['distill']['teacher_weights_sha256'],
                         '48ae4d391d07ddeb10473d606b721481ddab917df4c8894975e9a29eb7308c28')
        v3k = (common.REPO / 'results/runs/rtdetr_vs_yolo26/V3K_s42/best_validation_provenance.json').read_text()
        self.assertIn(common.experiment('DFQ18K')['distill']['teacher_weights_sha256'], v3k)

    def test_teacher_and_student_feature_maps_line_up(self):
        a6 = yaml.safe_load(common.repo_path(common.experiment('A6')['native_config']).read_text())
        r18 = yaml.safe_load(common.repo_path(common.experiment('R18A')['native_config']).read_text())
        for block, keys in (('HybridEncoder', ('hidden_dim', 'feat_strides', 'eval_spatial_size')),
                            ('RTDETRTransformer', ('hidden_dim', 'feat_strides', 'num_levels', 'num_queries',
                                                   'eval_spatial_size'))):
            for key in keys:
                self.assertEqual(a6[block][key], r18[block][key], (block, key))

    def test_kdg18_is_dq18_plus_general_points(self):
        dq18, kdg18 = common.experiment('DQ18'), common.experiment('KDG18')
        self.assertEqual(kdg18['distill'], {**dq18['distill'], 'general_points': 300})
        self.assertEqual({k: v for k, v in kdg18.items() if k not in DESCRIPTIVE | {'distill'}},
                         {k: v for k, v in dq18.items() if k not in DESCRIPTIVE | {'distill'}})

    def test_kdg18_follow_ups_change_one_thing_each(self):
        a6, kdg18 = common.experiment('A6'), common.experiment('KDG18')
        kdg50, kdgk18 = common.experiment('KDG50'), common.experiment('KDGK18')
        # KDG50: A6 itself as the student, with KDG18's teacher and distillation unchanged
        self.assertEqual(kdg50['base'], 'A6')
        self.assertEqual(kdg50['distill'], kdg18['distill'])
        self.assertEqual({k: v for k, v in kdg50.items() if k not in DESCRIPTIVE | {'distill', 'early_stop_patience'}},
                         {k: v for k, v in a6.items() if k not in DESCRIPTIVE})
        self.assertEqual(kdg50['early_stop_patience'], 20)
        # KDGK18: KDG18 with the V3K teacher DFQ18K already pinned
        teacher = {k: common.experiment('DFQ18K')['distill'][k]
                   for k in ('teacher', 'teacher_native_config', 'teacher_weights', 'teacher_weights_sha256')}
        self.assertEqual(kdgk18['distill'], {**kdg18['distill'], **teacher})
        self.assertEqual({k: v for k, v in kdgk18.items() if k not in DESCRIPTIVE | {'distill'}},
                         {k: v for k, v in kdg18.items() if k not in DESCRIPTIVE | {'distill'}})

    def test_porosity_follow_ups_change_one_thing_each(self):
        kdg18, kds18, kdgf18 = (common.experiment(e) for e in ('KDG18', 'KDS18', 'KDGF18'))
        self.assertEqual(kds18['distill'], {**kdg18['distill'], 'small_boost': 4})
        self.assertEqual(kdgf18['distill'], {**kdg18['distill'], 'feature_weight': 5})
        self.assertEqual(kdgf18['distill']['feature_tau'], common.experiment('DF18')['distill']['feature_tau'])
        for e in (kds18, kdgf18):
            self.assertEqual({k: v for k, v in e.items() if k not in DESCRIPTIVE | {'distill'}},
                             {k: v for k, v in kdg18.items() if k not in DESCRIPTIVE | {'distill'}})
        self.assertNotIn('small_boost', kdg18['distill'])

    def test_ground_truth_aware_follow_ups_change_one_thing_each(self):
        """KDP18, KDM18 and KDR18 each add one ground-truth option to KDG18, KDA18 all three."""
        kdg18 = common.experiment('KDG18')
        for exp_id, extra in GT_AWARE.items():
            with self.subTest(exp_id):
                e = common.experiment(exp_id)
                self.assertEqual(e['distill'], {**kdg18['distill'], **extra})
                self.assertEqual({k: v for k, v in e.items() if k not in DESCRIPTIVE | {'distill'}},
                                 {k: v for k, v in kdg18.items() if k not in DESCRIPTIVE | {'distill'}})
        for key in ('gt_points', 'matched_iou_weight', 'matched_iou_target'):
            self.assertNotIn(key, kdg18['distill'])

    def test_teacher_floor_follow_ups_change_one_thing_each(self):
        """TQI18, TQS18 and TQIF18 add a floor to KDG18 or KDGF18; FLI18 and FLS18 keep KDG18's teacher for the
        floor alone, without query or feature distillation."""
        kdg18 = common.experiment('KDG18')
        for exp_id, (base, change) in FLOORS.items():
            with self.subTest(exp_id):
                e = common.experiment(exp_id)
                if base:
                    self.assertEqual(e['distill'], {**common.experiment(base)['distill'], **change})
                else:
                    self.assertEqual(e['distill'], {**{k: kdg18['distill'][k] for k in TEACHER_KEYS}, **change})
                self.assertEqual({k: v for k, v in e.items() if k not in DESCRIPTIVE | {'distill'}},
                                 {k: v for k, v in kdg18.items() if k not in DESCRIPTIVE | {'distill'}})
        for exp_id in DETECTOR_STUDENTS + ['KDG50']:
            if exp_id not in FLOORS:
                self.assertNotIn('score_floor', common.experiment(exp_id)['distill'])

    def test_literature_follow_ups_change_one_thing_each(self):
        """DW18 and DWC18 change KDG18's point weights; FGD18 and FGDS18 swap KDGF18's CWD for FGD (with FGD's
        temperature and weight 1, which keeps FGD's own balance weights), FGDS18 at stride 8 only."""
        kdg18 = common.experiment('KDG18')
        for exp_id, (base, change) in LITERATURE.items():
            with self.subTest(exp_id):
                e = common.experiment(exp_id)
                self.assertEqual(e['distill'], {**common.experiment(base)['distill'], **change})
                self.assertEqual({k: v for k, v in e.items() if k not in DESCRIPTIVE | {'distill'}},
                                 {k: v for k, v in kdg18.items() if k not in DESCRIPTIVE | {'distill'}})
        for exp_id in DETECTOR_STUDENTS + ['KDG50']:
            if exp_id not in LITERATURE:
                d = common.experiment(exp_id)['distill']
                self.assertFalse({'point_weight', 'feature_loss', 'feature_levels', 'feature_norm'} & set(d), exp_id)

    def test_outlier_cwd_follow_ups_change_one_thing_each(self):
        """OCW18 is KDGF18 with the teacher's top 1% cells left out of CWD; OCW18W also doubles the weight."""
        kdgf18 = common.experiment('KDGF18')
        for exp_id, (base, change) in OUTLIER_CWD.items():
            with self.subTest(exp_id):
                e = common.experiment(exp_id)
                self.assertEqual(e['distill'], {**common.experiment(base)['distill'], **change})
                self.assertEqual({k: v for k, v in e.items() if k not in DESCRIPTIVE | {'distill'}},
                                 {k: v for k, v in kdgf18.items() if k not in DESCRIPTIVE | {'distill'}})
        for exp_id in DETECTOR_STUDENTS + ['KDG50']:
            if exp_id not in OUTLIER_CWD:
                self.assertNotIn('feature_outlier_share', common.experiment(exp_id)['distill'], exp_id)

    def test_vfm_entries(self):
        a6, vda6, vd18 = common.experiment('A6'), common.experiment('VDA6'), common.experiment('VD18')
        self.assertEqual(vda6['base'], 'A6')
        self.assertEqual({k: v for k, v in vda6.items() if k not in DESCRIPTIVE | {'distill', 'early_stop_patience'}},
                         {k: v for k, v in a6.items() if k not in DESCRIPTIVE})
        self.assertEqual(vda6['early_stop_patience'], 20)
        self.assertEqual(set(vd18['distill']), {'vfm'})
        self.assertEqual(set(vda6['distill']), {'vfm'})
        r18, r50 = vd18['distill']['vfm'], vda6['distill']['vfm']
        same = {k: v for k, v in r18.items() if k not in ('weight', 'gam')}
        self.assertEqual(same, {k: v for k, v in r50.items() if k not in ('weight', 'gam')})
        self.assertEqual((same['model'], same['repo_commit'], same['weights_sha256']),
                         ('dinov2_vitb14', DINOV2_COMMIT, DINOV2_WEIGHTS_SHA256))
        # RT-DETRv4's official GAM settings for the closest model size (configs/rtv4/*.yml): M for R18, L for R50
        self.assertEqual((r18['weight'], r18['gam']), (5, {'rho': 3.5, 'delta': 0.25}))
        self.assertEqual((r50['weight'], r50['gam']), (15, {'rho': 2.0, 'delta': 0.1}))
        r18_native = yaml.safe_load(common.repo_path(vd18['native_config']).read_text())
        self.assertEqual(r18_native['HybridEncoder']['use_encoder_idx'], [2])
        self.assertEqual(r18_native['HybridEncoder']['feat_strides'][-1], 32)

    @unittest.skipUnless(os.environ.get('DINOV2_REPO'), 'set DINOV2_REPO to a dinov2 checkout at the pinned commit')
    def test_pinned_dinov2_source(self):
        import distill
        self.assertEqual(distill.source_digest(os.environ['DINOV2_REPO']),
                         common.experiment('VD18')['distill']['vfm']['source_sha256'])

    def test_spec_checks(self):
        import distill as kd
        spec = dict(common.experiment('DFQ18')['distill'])
        for bad in ({'feature_weight': 0, 'logit_weight': 0}, {'feature_weight': -1}, {'feature_tau': 0},
                    {'general_points': -1}, {'general_points': 1.5}, {'general_points': 300, 'logit_weight': 0},
                    {'small_boost': 0.5}, {'small_boost': True}, {'small_boost': '4'}, {'small_boost': float('nan')},
                    {'small_boost': 4, 'logit_weight': 0}, {'gt_points': -1}, {'gt_points': 1.5},
                    {'gt_points': True}, {'gt_points': 10, 'logit_weight': 0}, {'matched_iou_weight': 1},
                    {'matched_iou_target': 'yes'}, {'matched_iou_weight': True, 'logit_weight': 0},
                    {'matched_iou_target': True, 'logit_weight': 0}, {'score_floor': 'iou'},
                    {'score_floor': None}, {'score_floor': True},
                    {'score_floor': 'teacher_iou', 'feature_weight': 0, 'logit_weight': 0, 'general_points': 300},
                    {'score_floor': 'teacher_iou', 'feature_weight': -1}, {'point_weight': 'diff'},
                    {'point_weight': None}, {'point_weight': 'difference', 'logit_weight': 0},
                    {'point_weight': 'difference', 'small_boost': 4},
                    {'point_weight': 'difference_cls', 'matched_iou_weight': True}, {'feature_loss': 'mse'},
                    {'feature_loss': 'fgd', 'feature_weight': 0}, {'feature_loss': 'cwd', 'feature_weight': 0},
                    {'feature_levels': []}, {'feature_levels': [1, 0]}, {'feature_levels': [0, 0]},
                    {'feature_levels': [-1]}, {'feature_levels': [True]}, {'feature_levels': 0},
                    {'feature_levels': [0], 'feature_weight': 0}, {'feature_norm': 'zscore'},
                    {'feature_norm': None}, {'feature_norm': 'standardize', 'feature_weight': 0},
                    {'feature_loss': 'pkd', 'feature_norm': 'standardize'}, {'feature_loss': 'pkd', 'feature_weight': 0},
                    {'feature_outlier_share': 0}, {'feature_outlier_share': 0.5}, {'feature_outlier_share': -0.01},
                    {'feature_outlier_share': True}, {'feature_outlier_share': '0.01'},
                    {'feature_outlier_share': float('nan')}, {'feature_outlier_share': 0.01, 'feature_weight': 0},
                    {'feature_outlier_share': 0.01, 'feature_loss': 'pkd'},
                    {'feature_outlier_share': 0.01, 'feature_loss': 'fgd'}):
            with self.subTest(bad), self.assertRaises(ValueError):
                kd.check_spec({**spec, **bad})
        for good in ({'point_weight': 'teacher_score', 'small_boost': 4}, {'point_weight': 'difference'},
                     {'point_weight': 'difference_cls', 'matched_iou_target': True}, {'feature_loss': 'cwd'},
                     {'feature_loss': 'fgd', 'feature_levels': [0]}, {'feature_levels': [0, 2]},
                     {'feature_loss': 'pkd'}, {'feature_loss': 'fgd', 'feature_norm': 'standardize'},
                     {'feature_norm': 'standardize'}, {'feature_loss': 'pkd', 'feature_levels': [0]},
                     {'feature_outlier_share': 0.01}, {'feature_outlier_share': 0.05, 'feature_loss': 'cwd'},
                     {'feature_outlier_share': 0.01, 'feature_norm': 'standardize', 'feature_levels': [0]}):
            kd.check_spec({**spec, **good})
        for good in (1, 1.0, 4, 2.5):
            kd.check_spec({**spec, 'small_boost': good})
        kd.check_spec({**spec, 'small_boost': 1, 'logit_weight': 0})  # 1 is the default, off
        kd.check_spec({**spec, 'gt_points': 0, 'matched_iou_weight': False, 'matched_iou_target': False,
                       'logit_weight': 0})  # the defaults, off
        kd.check_spec({**spec, 'gt_points': 10, 'matched_iou_weight': True, 'matched_iou_target': True})
        for floor in ('teacher_iou', 'teacher_score'):  # a floor is a use of the teacher on its own
            kd.check_spec({**spec, 'score_floor': floor})
            kd.check_spec({**spec, 'score_floor': floor, 'feature_weight': 0, 'logit_weight': 0})
        with self.assertRaises(ValueError):
            kd.check_spec({**spec, 'extra': 1})
        with self.assertRaises(ValueError):
            kd.check_spec({k: v for k, v in spec.items() if k != 'teacher_weights'})
        with self.assertRaises(ValueError):
            kd.check_spec({})
        vfm = dict(common.experiment('VD18')['distill']['vfm'])
        kd.check_spec({'vfm': vfm})
        kd.check_spec({**spec, 'vfm': vfm})  # both teachers at once
        for bad in ({'model': 'dinov3_vitb16'}, {'weights_sha256': 'abc'}, {'source_sha256': None}, {'weight': 0},
                    {'gam': {'rho': 2.0}}, {'gam': {'rho': 2.0, 'delta': 2.0}}):
            with self.subTest(bad), self.assertRaises(ValueError):
                kd.check_spec({'vfm': {**vfm, **bad}})
        kd.check_spec({'vfm': {**vfm, 'gam': None, 'weights_sha256': 'a' * 64}})


@unittest.skipUnless(importlib.util.find_spec('torch'), 'needs torch')
class LossTests(unittest.TestCase):
    def setUp(self):
        import torch
        import distill
        self.torch, self.kd = torch, distill
        torch.manual_seed(0)

    def test_cwd_is_zero_for_equal_maps_and_positive_otherwise(self):
        torch = self.torch
        t = torch.randn(2, 4, 5, 6)
        self.assertAlmostEqual(float(self.kd.cwd_loss(t, t, 1.0)), 0.0, places=6)
        self.assertGreater(float(self.kd.cwd_loss(torch.randn(2, 4, 5, 6), t, 1.0)), 0.0)
        # tau^2 scaling and the per-channel spatial softmax: a constant shift per channel changes nothing
        self.assertAlmostEqual(float(self.kd.cwd_loss(t + torch.randn(2, 4, 1, 1), t, 2.0)), 0.0, places=5)

    def test_cwd_without_outlier_cells(self):
        """feature_outlier_share 0 is the plain CWD; with a share the teacher's largest cells by mean_c |f| leave both
        softmaxes, so a student that gets only those cells wrong costs nothing, and the rest is CWD on the kept cells."""
        torch = self.torch
        t = torch.randn(2, 4, 10, 10)
        s = torch.randn(2, 4, 10, 10)
        self.assertEqual(float(self.kd.cwd_loss(s, t, 1.0, 0.0)), float(self.kd.cwd_loss(s, t, 1.0)))
        t[0, :, 0, 0] = 50.0  # one outlier cell per image, as the corner of A6's maps
        t[1, :, 9, 3] = -40.0
        wrong = t.clone()
        wrong[0, :, 0, 0] = -50.0
        wrong[1, :, 9, 3] = 40.0
        self.assertGreater(float(self.kd.cwd_loss(wrong, t, 1.0)), 1.0)
        self.assertAlmostEqual(float(self.kd.cwd_loss(wrong, t, 1.0, 0.01)), 0.0, places=6)  # 1% of 100 cells: 1
        keep = torch.ones(2, 100, dtype=torch.bool)
        keep[0, 0], keep[1, 93] = False, False
        want = sum(self.kd.cwd_loss(s[i].reshape(1, 4, 100)[..., keep[i]].reshape(1, 4, 99, 1),
                                    t[i].reshape(1, 4, 100)[..., keep[i]].reshape(1, 4, 99, 1), 2.0) for i in range(2)) / 2
        self.assertAlmostEqual(float(self.kd.cwd_loss(s, t, 2.0, 0.01)), float(want), places=5)
        # 5% of 100 cells: the five largest of every image go, whatever the student does there
        top = t.abs().mean(1).flatten(1).topk(5).indices
        moved = s.clone().flatten(2)
        for i in range(2):
            moved[i][:, top[i]] += 30.0
        self.assertAlmostEqual(float(self.kd.cwd_loss(moved.reshape(s.shape), t, 1.0, 0.05)),
                               float(self.kd.cwd_loss(s, t, 1.0, 0.05)), places=5)
        grad = s.clone().requires_grad_()
        self.kd.cwd_loss(grad, t, 1.0, 0.01).backward()
        self.assertTrue(torch.isfinite(grad.grad).all())
        self.assertEqual(float(grad.grad[0, :, 0, 0].abs().sum()), 0.0)
        self.assertGreater(float(grad.grad[0, :, 5, 5].abs().sum()), 0.0)

    def test_sigmoid_kl_matches_its_definition(self):
        torch = self.torch
        s, t = torch.randn(50), torch.rand(50)
        q = torch.sigmoid(s)
        direct = t * (t / q).log() + (1 - t) * ((1 - t) / (1 - q)).log()
        self.assertTrue(torch.allclose(self.kd.sigmoid_kl(s, t), direct, atol=1e-5))
        self.assertTrue(torch.allclose(self.kd.sigmoid_kl(torch.logit(t), t), torch.zeros(50), atol=1e-5))
        self.assertTrue(torch.isfinite(self.kd.sigmoid_kl(s, torch.tensor([0.0, 1.0] * 25))).all())

    def test_paired_giou_is_the_diagonal_of_the_pairwise_giou(self):
        torch = self.torch
        a = torch.cat([torch.rand(20, 2), torch.rand(20, 2) * 0.5 + 0.01], 1)
        b = torch.cat([torch.rand(20, 2), torch.rand(20, 2) * 0.5 + 0.01], 1)
        xyxy = self.kd.box_cxcywh_to_xyxy
        lt = torch.max(xyxy(a)[:, None, :2], xyxy(b)[None, :, :2])
        rb = torch.min(xyxy(a)[:, None, 2:], xyxy(b)[None, :, 2:])
        inter = (rb - lt).clamp(min=0).prod(-1)
        area = lambda x: (x[:, 2] * x[:, 3])  # noqa: E731
        union = area(a)[:, None] + area(b)[None] - inter
        elt = torch.min(xyxy(a)[:, None, :2], xyxy(b)[None, :, :2])
        erb = torch.max(xyxy(a)[:, None, 2:], xyxy(b)[None, :, 2:])
        enclose = (erb - elt).prod(-1)
        pairwise = inter / union - (enclose - union) / enclose
        self.assertTrue(torch.allclose(self.kd.paired_giou(a, b), pairwise.diagonal(), atol=1e-6))
        self.assertTrue(torch.allclose(self.kd.paired_giou(a, a), torch.ones(20), atol=1e-6))

    def test_gam_rule(self):
        gam = self.kd.gam_update
        self.assertEqual(gam(5.0, 3.6, 3.5, 0.25), (5.0, 'in_range'))
        self.assertEqual(gam(5.0, 0.0, 3.5, 0.25), (5.0, 'no_gradient'))
        # below the band: weight grows so that the share would move to the upper bound
        new, reason = gam(5.0, 2.0, 3.5, 0.25)
        self.assertAlmostEqual(new, 5.0 * (0.0375 * 0.98) / (0.02 * (1 - 0.0375)))
        self.assertEqual(reason, 'towards_3.75%')
        new, reason = gam(15.0, 4.0, 2.0, 0.1)
        self.assertAlmostEqual(new, 15.0 * (0.019 * 0.96) / (0.04 * (1 - 0.019)))
        self.assertEqual(reason, 'towards_1.9%')
        self.assertAlmostEqual(gam(1.0, 0.01, 2.0, 0.1)[0], 10.0)   # at most 10x per epoch
        self.assertAlmostEqual(gam(1.0, 90.0, 2.0, 0.1)[0], 0.1)    # at least 1/10 per epoch

    def test_dsi_loss_is_one_minus_cosine(self):
        torch = self.torch
        t = torch.randn(2, 8, 3, 4)
        flat = t.flatten(2).transpose(1, 2)
        self.assertAlmostEqual(float(self.kd.dsi_loss(3 * flat, t)), 0.0, places=5)
        self.assertAlmostEqual(float(self.kd.dsi_loss(-flat, t)), 2.0, places=5)
        a = torch.zeros(1, 2, 1, 1)
        a[0, 0] = 1
        b = torch.tensor([[[0.0, 5.0]]])
        self.assertAlmostEqual(float(self.kd.dsi_loss(b, a)), 1.0, places=6)
        with self.assertRaises(ValueError):
            self.kd.dsi_loss(flat[:, :-1], t)

    def test_query_losses_vanish_when_the_student_copies_the_teacher(self):
        torch = self.torch
        t_logits, t_boxes = torch.randn(2, 7, 6), torch.rand(2, 7, 4) * 0.5 + 0.1
        valid = torch.ones(2, 7)
        cls, box = self.kd.query_losses(t_logits[None].repeat(3, 1, 1, 1), t_boxes[None].repeat(3, 1, 1, 1),
                                        t_logits, t_boxes, valid)
        self.assertAlmostEqual(float(cls), 0.0, places=5)
        self.assertAlmostEqual(float(box), 0.0, places=5)
        s_boxes = (t_boxes + 0.05)[None]
        cls, box = self.kd.query_losses(t_logits[None], s_boxes, t_logits, t_boxes, valid)
        self.assertGreater(float(box), 0.0)
        cls0, box0 = self.kd.query_losses(t_logits[None], s_boxes, t_logits, t_boxes, torch.zeros(2, 7))
        self.assertEqual((float(cls0), float(box0)), (0.0, 0.0))

    def test_query_losses_weight_each_point_by_the_teachers_top_score(self):
        """Issue #89 review: the score term once only divided by the summed weight. Two valid points with
        teacher top scores 0.01 and 0.99 and an error on each must not count as two whole points, and an
        error on the low-score point alone must count about 0.01 of it; the invalid third point never counts."""
        torch = self.torch
        top = torch.tensor([0.01, 0.99, 0.5], dtype=torch.float64)
        t_logits = torch.full((1, 3, 6), -30.0)
        t_logits[0, torch.arange(3), torch.tensor([1, 2, 3])] = torch.logit(top).float()
        t_boxes = torch.tensor([[[0.3, 0.3, 0.2, 0.2], [0.6, 0.6, 0.2, 0.2], [0.5, 0.5, 0.3, 0.3]]])
        valid = torch.tensor([[1.0, 1.0, 0.0]])
        weight = torch.tensor([0.01, 0.99, 0.0], dtype=torch.float64)

        def reference(s_logits, s_boxes):
            """Float64 sum over layers and points of weight times per-point loss, over the summed weight."""
            t, s = torch.sigmoid(t_logits.double()), torch.sigmoid(s_logits.double())
            kl = (torch.xlogy(t, t) - torch.xlogy(t, s) + torch.xlogy(1 - t, 1 - t) - torch.xlogy(1 - t, 1 - s)).sum(-1)
            giou = self.kd.paired_giou(s_boxes.double(), t_boxes.double().expand_as(s_boxes))
            per_box = 5 * (s_boxes.double() - t_boxes.double()).abs().sum(-1) + 2 * (1 - giou)
            norm = max(float(weight.sum()), 1.0)
            return (float((weight * kl).sum() / norm), float((weight * per_box).sum() / norm),
                    float((valid.double() * kl).sum() / norm))

        # an error on every point, in two decoder layers; the invalid point's error is large
        g = torch.Generator().manual_seed(5)
        s_logits = t_logits[None].repeat(2, 1, 1, 1) + torch.randn(2, 1, 3, 6, generator=g)
        s_logits[:, 0, 2] += 20
        s_boxes = (t_boxes + 0.03)[None].repeat(2, 1, 1, 1)
        s_boxes[:, 0, 2] = torch.tensor([0.9, 0.1, 0.05, 0.05])
        cls, box = self.kd.query_losses(s_logits, s_boxes, t_logits, t_boxes, valid)
        want_cls, want_box, unweighted_cls = reference(s_logits, s_boxes)
        self.assertAlmostEqual(float(cls), want_cls, places=4)
        self.assertAlmostEqual(float(box), want_box, places=4)
        self.assertGreater(abs(unweighted_cls - want_cls), 0.1 * want_cls)  # the two readings really differ

        # an error on the low-score point only: about 0.01 of that point's loss, not all of it
        s_logits = t_logits[None].clone()
        s_logits[0, 0, 0, 1] += 3.0
        s_boxes = t_boxes[None].clone()
        s_boxes[0, 0, 0] += 0.05
        cls, box = self.kd.query_losses(s_logits, s_boxes, t_logits, t_boxes, valid)
        want_cls, want_box, unweighted_cls = reference(s_logits, s_boxes)
        self.assertAlmostEqual(float(cls), want_cls, places=5)
        self.assertAlmostEqual(float(box), want_box, places=5)
        self.assertAlmostEqual(float(cls), 0.01 * unweighted_cls, places=5)

    def test_small_boost_multiplies_the_weight_of_points_on_small_boxes(self):
        """KDS18: same teacher score 0.8 on four points whose teacher boxes have sides of 128, 32, 16 and 4 px
        at 1280 (normalised 0.1, 1/40, 1/80, 1/320): with small_boost 4 they count 1, 1, 2 and 4 times, with
        small_boost 2 the last one is capped at 2, and small_boost 1 is the plain top-score weight."""
        torch = self.torch
        sides = torch.tensor([0.1, 1 / 40, 1 / 80, 1 / 320], dtype=torch.float64)
        t_logits = torch.full((1, 4, 6), -30.0)
        t_logits[0, :, 1] = float(torch.logit(torch.tensor(0.8)))
        t_boxes = torch.stack([torch.full((4,), 0.5, dtype=torch.float64), torch.full((4,), 0.5, dtype=torch.float64),
                               sides, sides], -1)[None].float()
        valid = torch.ones(1, 4)
        g = torch.Generator().manual_seed(9)
        s_logits = t_logits[None].repeat(2, 1, 1, 1) + torch.randn(2, 1, 4, 6, generator=g)
        s_boxes = (t_boxes * torch.tensor([1.0, 1.0, 1.3, 0.8]))[None].repeat(2, 1, 1, 1)

        def reference(factors):
            t, s = torch.sigmoid(t_logits.double()), torch.sigmoid(s_logits.double())
            kl = (torch.xlogy(t, t) - torch.xlogy(t, s) + torch.xlogy(1 - t, 1 - t) - torch.xlogy(1 - t, 1 - s)).sum(-1)
            giou = self.kd.paired_giou(s_boxes.double(), t_boxes.double().expand_as(s_boxes))
            per_box = 5 * (s_boxes.double() - t_boxes.double()).abs().sum(-1) + 2 * (1 - giou)
            weight = 0.8 * torch.tensor(factors, dtype=torch.float64)
            norm = max(float(weight.sum()), 1.0)
            return float((weight * kl).sum() / norm), float((weight * per_box).sum() / norm)

        for boost, factors in ((1, [1, 1, 1, 1]), (4, [1, 1, 2, 4]), (2, [1, 1, 2, 2])):
            with self.subTest(boost=boost):
                cls, box = self.kd.query_losses(s_logits, s_boxes, t_logits, t_boxes, valid, small_boost=boost)
                want_cls, want_box = reference(factors)
                self.assertAlmostEqual(float(cls), want_cls, places=4)
                self.assertAlmostEqual(float(box), want_box, places=4)
        plain = self.kd.query_losses(s_logits, s_boxes, t_logits, t_boxes, valid)
        self.assertEqual([float(v) for v in plain],
                         [float(v) for v in self.kd.query_losses(s_logits, s_boxes, t_logits, t_boxes, valid, 1.0)])
        self.assertNotAlmostEqual(reference([1, 1, 2, 4])[0], reference([1, 1, 1, 1])[0], places=3)
        # a degenerate (zero-area) box at a valid point gets the full boost, at an invalid one nothing
        t_boxes0 = t_boxes.clone()
        t_boxes0[0, 3, 2:] = 0
        cls, box = self.kd.query_losses(s_logits, s_boxes, t_logits, t_boxes0, torch.tensor([[1.0, 1.0, 1.0, 0.0]]), 4)
        self.assertTrue(torch.isfinite(cls) and torch.isfinite(box))

    def test_pairwise_iou(self):
        torch = self.torch
        a = torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.1, 0.1, 0.1, 0.1]])
        b = torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.55, 0.5, 0.2, 0.2], [0.9, 0.9, 0.1, 0.1]])
        want = torch.tensor([[1.0, 0.15 / 0.25, 0.0], [0.0, 0.0, 0.0]])  # overlap 0.15x0.2 of 0.04+0.04-0.03
        self.assertTrue(torch.allclose(self.kd.pairwise_iou(a, b), want, atol=1e-6))
        self.assertTrue(torch.allclose(self.kd.pairwise_iou(a, b).diagonal(), self.kd.paired_giou(a, b[:2]).clamp(min=0)))

    def test_matched_points_take_the_iou_as_weight_and_target_floor(self):
        """KDM18/KDR18: four points with teacher top scores 0.3, 0.9, 0.2, 0.6 (classes 1, 2, 3, 1); the
        first two are matched to ground truth of classes 1 and 0 with IoU 0.8 and 0.5. With iou_weight
        the weights are 0.8, 0.5, 0.2, 0.6; with iou_target the target for class 1 of point 1 becomes 0.8
        and for class 0 of point 2 (teacher score ~0) 0.5, nothing else changes; without either, or
        without a match, the losses are the plain ones."""
        torch = self.torch
        top = torch.tensor([0.3, 0.9, 0.2, 0.6])
        t_logits = torch.full((1, 4, 6), -30.0)
        t_logits[0, torch.arange(4), torch.tensor([1, 2, 3, 1])] = torch.logit(top)
        t_boxes = torch.tensor([[[0.3, 0.3, 0.02, 0.02], [0.6, 0.6, 0.2, 0.2], [0.5, 0.5, 0.3, 0.3],
                                 [0.2, 0.7, 0.1, 0.1]]])
        valid = torch.ones(1, 4)
        matched = (torch.tensor([[1, 0, -1, -1]]), torch.tensor([[0.8, 0.5, 0.0, 0.0]]))
        g = torch.Generator().manual_seed(11)
        s_logits = t_logits[None].repeat(2, 1, 1, 1) + torch.randn(2, 1, 4, 6, generator=g)
        s_boxes = (t_boxes * torch.tensor([1.0, 1.0, 1.2, 0.9]))[None].repeat(2, 1, 1, 1)

        def reference(weight, target):
            t, s = target.double(), torch.sigmoid(s_logits.double())
            kl = (torch.xlogy(t, t) - torch.xlogy(t, s) + torch.xlogy(1 - t, 1 - t) - torch.xlogy(1 - t, 1 - s)).sum(-1)
            giou = self.kd.paired_giou(s_boxes.double(), t_boxes.double().expand_as(s_boxes))
            per_box = 5 * (s_boxes.double() - t_boxes.double()).abs().sum(-1) + 2 * (1 - giou)
            w = torch.tensor(weight, dtype=torch.float64)
            norm = max(float(w.sum()), 1.0)
            return float((w * kl).sum() / norm), float((w * per_box).sum() / norm)
        plain_target = torch.sigmoid(t_logits.double())
        floored = plain_target.clone()
        floored[0, 0, 1], floored[0, 1, 0] = 0.8, 0.5
        cases = {(False, False): ([0.3, 0.9, 0.2, 0.6], plain_target), (True, False): ([0.8, 0.5, 0.2, 0.6], plain_target),
                 (False, True): ([0.3, 0.9, 0.2, 0.6], floored), (True, True): ([0.8, 0.5, 0.2, 0.6], floored)}
        results = {}
        for (iou_weight, iou_target), (weight, target) in cases.items():
            with self.subTest(iou_weight=iou_weight, iou_target=iou_target):
                cls, box = self.kd.query_losses(s_logits, s_boxes, t_logits, t_boxes, valid, matched=matched,
                                                iou_weight=iou_weight, iou_target=iou_target)
                want = reference(weight, target)
                self.assertAlmostEqual(float(cls), want[0], places=4)
                self.assertAlmostEqual(float(box), want[1], places=4)
                results[iou_weight, iou_target] = (float(cls), float(box))
        self.assertEqual(len({v[0] for v in results.values()}), 4)  # the four readings really differ
        plain = [float(v) for v in self.kd.query_losses(s_logits, s_boxes, t_logits, t_boxes, valid)]
        self.assertEqual(plain, list(results[False, False]))
        none = (torch.full((1, 4), -1), torch.zeros(1, 4))  # nothing matched: the plain losses
        self.assertEqual(plain, [float(v) for v in self.kd.query_losses(
            s_logits, s_boxes, t_logits, t_boxes, valid, matched=none, iou_weight=True, iou_target=True)])
        # a teacher score above the IoU is kept: the target is a floor, not a replacement
        high = (torch.tensor([[1, -1, -1, -1]]), torch.tensor([[0.1, 0.0, 0.0, 0.0]]))
        self.assertEqual(plain[0], float(self.kd.query_losses(s_logits, s_boxes, t_logits, t_boxes, valid,
                                                              matched=high, iou_target=True)[0]))

    def test_difference_weights_follow_the_score_gap(self):
        """DW18, DWC18 (BCKD): every class of every point in the score term is weighted by |teacher score -
        student score| of that layer, the box term by the largest of those (difference) or still by the teacher's
        top score (difference_cls); the divisor stays the summed top-score weight, the weights carry no
        gradient, and a student that scores like the teacher gets no score term and, with difference, no box
        term either."""
        torch = self.torch
        g = torch.Generator().manual_seed(11)
        t_logits = torch.randn(2, 5, 6, generator=g) * 2
        t_boxes = torch.rand(2, 5, 4, generator=g) * 0.4 + 0.1
        valid = torch.ones(2, 5)
        valid[1, 4] = 0
        s_logits = (t_logits[None] + torch.randn(3, 2, 5, 6, generator=g)).requires_grad_()
        s_boxes = t_boxes[None] + 0.02 * torch.randn(3, 2, 5, 4, generator=g)
        t, s = torch.sigmoid(t_logits.double()), torch.sigmoid(s_logits.detach().double())
        kl = torch.xlogy(t, t) - torch.xlogy(t, s) + torch.xlogy(1 - t, 1 - t) - torch.xlogy(1 - t, 1 - s)
        diff = (s - t).abs() * valid.double()[..., None]
        top = t.max(-1).values * valid.double()
        norm = max(float(top.sum()), 1.0)
        giou = self.kd.paired_giou(s_boxes.double(), t_boxes.double().expand_as(s_boxes))
        per_box = 5 * (s_boxes.double() - t_boxes.double()).abs().sum(-1) + 2 * (1 - giou)
        for mode, box_weight in (('difference', diff.amax(-1)), ('difference_cls', top)):
            with self.subTest(mode):
                cls, box = self.kd.query_losses(s_logits, s_boxes, t_logits, t_boxes, valid, point_weight=mode)
                self.assertAlmostEqual(float(cls.detach()), float((diff * kl).sum() / norm), places=5)
                self.assertAlmostEqual(float(box), float((box_weight * per_box).sum() / norm), places=5)
                grad, = torch.autograd.grad(cls, s_logits)  # the weight is a constant: w (sigmoid(s) - t) / norm
                self.assertTrue(torch.allclose(grad.double(), diff * (s - t) / norm, atol=1e-6))
        same = t_logits[None].repeat(3, 1, 1, 1)
        cls, box = self.kd.query_losses(same, s_boxes, t_logits, t_boxes, valid, point_weight='difference')
        self.assertAlmostEqual(float(cls), 0.0, places=6)
        self.assertAlmostEqual(float(box), 0.0, places=6)
        _, box = self.kd.query_losses(same, s_boxes, t_logits, t_boxes, valid, point_weight='difference_cls')
        self.assertGreater(float(box), 0.01)
        plain = self.kd.query_losses(s_logits.detach(), s_boxes, t_logits, t_boxes, valid)
        named = self.kd.query_losses(s_logits.detach(), s_boxes, t_logits, t_boxes, valid, point_weight='teacher_score')
        self.assertEqual([float(v) for v in plain], [float(v) for v in named])
        self.assertGreater(abs(float(plain[0]) - float((diff * kl).sum() / norm)), 1e-3)
        with self.assertRaises(ValueError):
            self.kd.query_losses(s_logits, s_boxes, t_logits, t_boxes, valid, point_weight='other')

    def test_fgd_masks_give_every_box_the_same_weight(self):
        """FGD's scale mask on a 40 x 40 map: a 3 x 3-cell box has 1/9 on each of its cells (sum 1), a
        21 x 21-cell one 1/441, the smaller box wins where they overlap, the background shares 1, and an
        image without boxes is all background. Box edges sit at half cells so floor/ceil are unambiguous."""
        torch = self.torch
        c = 1 / 40
        boxes = torch.tensor([[4 * c, 4 * c, c, c],             # edges 3.5 and 4.5: cells 3..5
                              [24 * c, 24 * c, 19 * c, 19 * c],   # edges 14.5 and 33.5: cells 14..34
                              [24 * c, 24 * c, c, c]])            # inside the large one: cells 23..25
        fg, bg = self.kd.fgd_masks(boxes, 40, 40)
        self.assertTrue(torch.allclose(fg[3:6, 3:6], torch.full((3, 3), 1 / 9)))
        self.assertAlmostEqual(float(fg[:10, :10].sum()), 1.0, places=6)
        self.assertTrue(torch.allclose(fg[23:26, 23:26], torch.full((3, 3), 1 / 9)))
        self.assertAlmostEqual(float(fg[14, 14]), 1 / 441, places=8)
        self.assertAlmostEqual(float(fg[34, 34]), 1 / 441, places=8)
        self.assertEqual(float(fg[35, 35]), 0.0)
        self.assertEqual(int((fg > 0).sum()), 9 + 21 * 21)
        self.assertAlmostEqual(float(bg.sum()), 1.0, places=5)
        self.assertTrue(torch.equal(bg > 0, fg == 0))
        fg, bg = self.kd.fgd_masks(torch.zeros(0, 4), 8, 5)
        self.assertEqual(float(fg.abs().sum()), 0.0)
        self.assertTrue(torch.allclose(bg, torch.full((8, 5), 1 / 40)))

    @staticmethod
    def released_fgd(preds_S, preds_T, gt_bboxes, img_hw, temp):
        """FeatureLoss.forward of yzd-v/FGD (mmdet/distillation/losses/fgd.py) line for line, without the
        adapter (same widths) and the relation term: (fg_loss, bg_loss, mask_loss); gt_bboxes in pixels, xyxy."""
        import torch
        import torch.nn.functional as F

        def get_attention(preds, temp):
            N, C, H, W = preds.shape
            value = torch.abs(preds)
            fea_map = value.mean(axis=1, keepdim=True)
            S_attention = (H * W * F.softmax((fea_map / temp).view(N, -1), dim=1)).view(N, H, W)
            channel_map = value.mean(axis=2, keepdim=False).mean(axis=2, keepdim=False)
            C_attention = C * F.softmax(channel_map / temp, dim=1)
            return S_attention, C_attention

        N, C, H, W = preds_S.shape
        S_attention_t, C_attention_t = get_attention(preds_T, temp)
        S_attention_s, C_attention_s = get_attention(preds_S, temp)
        Mask_fg = torch.zeros_like(S_attention_t)
        Mask_bg = torch.ones_like(S_attention_t)
        for i in range(N):
            new_boxxes = torch.ones_like(gt_bboxes[i])
            new_boxxes[:, 0] = gt_bboxes[i][:, 0] / img_hw[1] * W
            new_boxxes[:, 2] = gt_bboxes[i][:, 2] / img_hw[1] * W
            new_boxxes[:, 1] = gt_bboxes[i][:, 1] / img_hw[0] * H
            new_boxxes[:, 3] = gt_bboxes[i][:, 3] / img_hw[0] * H
            wmin, wmax = torch.floor(new_boxxes[:, 0]).int(), torch.ceil(new_boxxes[:, 2]).int()
            hmin, hmax = torch.floor(new_boxxes[:, 1]).int(), torch.ceil(new_boxxes[:, 3]).int()
            area = 1.0 / (hmax.view(1, -1) + 1 - hmin.view(1, -1)) / (wmax.view(1, -1) + 1 - wmin.view(1, -1))
            for j in range(len(gt_bboxes[i])):
                Mask_fg[i][hmin[j]:hmax[j] + 1, wmin[j]:wmax[j] + 1] = \
                    torch.maximum(Mask_fg[i][hmin[j]:hmax[j] + 1, wmin[j]:wmax[j] + 1], area[0][j])
            Mask_bg[i] = torch.where(Mask_fg[i] > 0, 0, 1)
            if torch.sum(Mask_bg[i]):
                Mask_bg[i] /= torch.sum(Mask_bg[i])
        loss_mse = torch.nn.MSELoss(reduction='sum')
        Mask_fg, Mask_bg = Mask_fg.unsqueeze(dim=1), Mask_bg.unsqueeze(dim=1)
        C_t, S_t = C_attention_t.unsqueeze(dim=-1).unsqueeze(dim=-1), S_attention_t.unsqueeze(dim=1)
        fea_t = torch.mul(torch.mul(preds_T, torch.sqrt(S_t)), torch.sqrt(C_t))
        fea_s = torch.mul(torch.mul(preds_S, torch.sqrt(S_t)), torch.sqrt(C_t))
        fg_loss = loss_mse(torch.mul(fea_s, torch.sqrt(Mask_fg)), torch.mul(fea_t, torch.sqrt(Mask_fg))) / len(Mask_fg)
        bg_loss = loss_mse(torch.mul(fea_s, torch.sqrt(Mask_bg)), torch.mul(fea_t, torch.sqrt(Mask_bg))) / len(Mask_bg)
        mask_loss = (torch.sum(torch.abs(C_attention_s - C_attention_t)) / len(C_attention_s)
                     + torch.sum(torch.abs(S_attention_s - S_attention_t)) / len(S_attention_s))
        return fg_loss, bg_loss, mask_loss

    def test_fgd_loss_is_the_released_code(self):
        """fgd_masks + fgd_loss give the released FeatureLoss's three terms on a batch with a pore-sized box, a
        large box around another small one, a box at the image edge and an image without boxes; equal maps give
        zero."""
        torch = self.torch
        g = torch.Generator().manual_seed(4)
        size, h, w = 1280, 20, 20  # a stride-64-like map keeps the test small; the mapping is size-free
        cell = size / w
        px = [torch.tensor([[2.5, 2.5, 4.5, 4.5], [7.5, 7.5, 15.5, 13.5], [9.5, 9.5, 10.5, 10.5],
                            [16.5, 0.5, 20.0, 3.5]]) * cell, torch.zeros(0, 4)]
        norm = [torch.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1)
                / size for b in px]
        s, t = torch.randn(2, 8, h, w, generator=g), torch.randn(2, 8, h, w, generator=g)
        masks = [self.kd.fgd_masks(b, h, w) for b in norm]
        fg, bg = torch.stack([m[0] for m in masks]), torch.stack([m[1] for m in masks])
        for temp in (0.5, 1.0):
            with self.subTest(temp=temp):
                got = self.kd.fgd_loss(s, t, fg, bg, temp)
                want = self.released_fgd(s, t, px, (size, size), temp)
                for a, b in zip(got, want):
                    self.assertAlmostEqual(float(a), float(b), delta=1e-5 * abs(float(b)) + 1e-7)
        self.assertTrue(all(float(v) == 0.0 for v in self.kd.fgd_loss(t, t, fg, bg, 0.5)))

    @staticmethod
    def released_pkd(pred_S, pred_T):
        """PKDLoss.norm and the per-level term of PKDLoss.forward of open-mmlab/mmrazor
        (mmrazor/models/losses/pkd_loss.py) line for line, same map sizes, loss_weight 1."""
        import torch.nn.functional as F

        def norm(feat):
            N, C, H, W = feat.shape
            feat = feat.permute(1, 0, 2, 3).reshape(C, -1)
            mean = feat.mean(dim=-1, keepdim=True)
            std = feat.std(dim=-1, keepdim=True)
            feat = (feat - mean) / (std + 1e-6)
            return feat.reshape(C, N, H, W).permute(1, 0, 2, 3)
        return F.mse_loss(norm(pred_S), norm(pred_T)) / 2

    def test_pkd_is_the_released_code_and_ignores_the_scale(self):
        """pkd_norm / pkd_loss give mmrazor's PKD term; standardised channels have mean 0 and variance 1 over the
        batch and the positions; rescaling or shifting either model's map (per channel) changes neither PKD nor
        FGD on standardised maps, while FGD on the raw maps changes; equal maps give zero; a map that is the
        other negated gives 2 (r = -1)."""
        torch = self.torch
        g = torch.Generator().manual_seed(7)
        s, t = torch.randn(2, 8, 10, 12, generator=g), torch.randn(2, 8, 10, 12, generator=g)
        self.assertAlmostEqual(float(self.kd.pkd_loss(s, t)), float(self.released_pkd(s, t)), places=6)
        z = self.kd.pkd_norm(t)
        flat = z.permute(1, 0, 2, 3).reshape(8, -1)
        self.assertTrue(torch.allclose(flat.mean(1), torch.zeros(8), atol=1e-5))
        self.assertTrue(torch.allclose(flat.std(1), torch.ones(8), atol=1e-4))
        scale = torch.linspace(5, 40, 8)[None, :, None, None]
        shift = torch.linspace(-3, 3, 8)[None, :, None, None]
        self.assertAlmostEqual(float(self.kd.pkd_loss(s, t * scale + shift)), float(self.kd.pkd_loss(s, t)), places=4)
        self.assertEqual(float(self.kd.pkd_loss(t, t)), 0.0)
        self.assertAlmostEqual(float(self.kd.pkd_loss(-t, t)), 2.0, delta=0.02)
        fg, bg = (torch.stack([m[k] for m in [self.kd.fgd_masks(torch.tensor([[0.3, 0.4, 0.2, 0.2]]), 10, 12)] * 2])
                  for k in (0, 1))
        on_std = self.kd.fgd_loss(self.kd.pkd_norm(s), self.kd.pkd_norm(t), fg, bg, 0.5)
        on_std_scaled = self.kd.fgd_loss(self.kd.pkd_norm(s * 30), self.kd.pkd_norm(t * scale + shift), fg, bg, 0.5)
        for a, b in zip(on_std, on_std_scaled):
            self.assertAlmostEqual(float(a), float(b), delta=1e-3 * abs(float(a)) + 1e-6)
        raw, raw_scaled = self.kd.fgd_loss(s, t, fg, bg, 0.5), self.kd.fgd_loss(s * 30, t * 30, fg, bg, 0.5)
        self.assertGreater(abs(float(raw_scaled[1]) - float(raw[1])), 10 * float(raw[1]))

    def test_gt_points_follow_each_box_rank_by_rank(self):
        """gt_point_index: six positions, two ground-truth boxes; each box's best position comes before
        either box's second best, a position shared by both boxes is taken once, invalid positions never,
        and the cap keeps the first ones."""
        torch = self.torch
        inf = float('inf')
        boxes = torch.tensor([[0.3, 0.3, 0.1, 0.1], [0.31, 0.3, 0.1, 0.1], [0.7, 0.7, 0.2, 0.2],
                              [0.72, 0.7, 0.2, 0.2], [0.5, 0.5, 0.9, 0.9], [0.3, 0.3, 0.1, 0.1]])
        proposals = torch.logit(boxes)
        proposals[5] = inf  # an invalid anchor with the best possible box for the first ground truth
        gt = torch.tensor([[0.3, 0.3, 0.1, 0.1], [0.7, 0.7, 0.2, 0.2]])
        self.assertEqual(self.kd.gt_point_index(proposals, gt, 1).tolist(), [0, 2])
        self.assertEqual(self.kd.gt_point_index(proposals, gt, 2).tolist(), [0, 2, 1, 3])
        self.assertEqual(self.kd.gt_point_index(proposals, gt, 2, cap=3).tolist(), [0, 2, 1])
        # both boxes' third best is the big box 4: taken once
        self.assertEqual(self.kd.gt_point_index(proposals, gt, 3).tolist(), [0, 2, 1, 3, 4])
        self.assertEqual(self.kd.gt_point_index(proposals, gt[:0], 3).tolist(), [])
        index, mask = self.kd.gt_point_batch(proposals[None].repeat(2, 1, 1), [{'boxes': gt}, {'boxes': gt[:0]}], 2, pad=4)
        self.assertEqual(index.tolist(), [[0, 2, 1, 3], [4, 4, 4, 4]])
        self.assertEqual(mask.tolist(), [[1, 1, 1, 1], [0, 0, 0, 0]])
        index, mask = self.kd.gt_point_batch(proposals[None], [{'boxes': gt[:0]}], 2, pad=4)
        self.assertEqual((index.tolist(), mask.tolist()), ([[4]], [[0.0]]))


@unittest.skipUnless(rtdetr_available(), 'needs torch and rtdetr_pytorch')
class SmallModelTests(unittest.TestCase):
    """R18 student and R50 teacher from the real configs, run at 160x160 on the CPU."""
    SIZE = 160

    @classmethod
    def setUpClass(cls):
        import torch
        from src.core import YAMLConfig
        cls.torch = torch
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)

        def small(exp_id):
            return cls.small_config(common.experiment(exp_id)['native_config'], exp_id)
        teacher_cfg = small('A6')
        torch.manual_seed(1)
        teacher = YAMLConfig(str(teacher_cfg)).model
        # RT-DETR initialises the last box layers to zero; a trained teacher's are not, and with zeros
        # an untrained student and teacher would return the same boxes.
        for head in [*teacher.decoder.dec_bbox_head, teacher.decoder.enc_bbox_head]:
            torch.nn.init.normal_(head.layers[-1].weight, std=0.05)
        weights = tmp / 'teacher.pth'
        torch.save({'ema': teacher.state_dict(), 'epoch': 62, 'best_ap': 0.497}, weights)
        # As in training, the student (and its criterion) is built last and the teacher only later.
        torch.manual_seed(0)
        student_cfg = YAMLConfig(str(small('R18A')))
        cls.student_model, cls.criterion = student_cfg.model, student_cfg.criterion
        cls.spec = {'teacher': 'A6', 'teacher_native_config': str(teacher_cfg), 'teacher_weights': str(weights),
                    'teacher_weights_sha256': hashlib.sha256(weights.read_bytes()).hexdigest(),
                    'feature_weight': 5, 'feature_tau': 1.0, 'logit_weight': 1}

    @classmethod
    def small_config(cls, native_config, name):
        """A native config at SIZE x SIZE, written to the class's temporary folder."""
        cfg = yaml.safe_load(common.repo_path(native_config).read_text())
        for block in ('HybridEncoder', 'RTDETRTransformer'):
            cfg[block]['eval_spatial_size'] = [cls.SIZE, cls.SIZE]
        # rtdetr_pytorch merges every config into one shared registry: without this, a model built earlier in the
        # same process with the upstream learnt_init_query (test_static_query_experiments) would turn it on here.
        cfg['RTDETRTransformer'].setdefault('learnt_init_query', False)
        path = Path(cls.tmp.name) / f'{name}.yml'
        path.write_text(yaml.safe_dump(cfg))
        return path

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def batch(self):
        torch = self.torch
        g = torch.Generator().manual_seed(3)
        images = torch.rand(2, 3, self.SIZE, self.SIZE, generator=g)
        targets = [{'labels': torch.tensor([1, 4]), 'boxes': torch.tensor([[0.3, 0.4, 0.1, 0.1], [0.6, 0.5, 0.3, 0.2]])},
                   {'labels': torch.tensor([5]), 'boxes': torch.tensor([[0.5, 0.5, 0.4, 0.6]])}]
        return images, targets

    def student(self, spec=None, state_path=None):
        import distill
        torch = self.torch
        torch.manual_seed(0)
        spec = spec or self.spec
        model = copy.deepcopy(self.student_model).train()
        if 'vfm' in spec:  # rtdetr_lib.configure does this when the trainer builds the model
            distill.attach_projector(model, spec['vfm'])
        ema = copy.deepcopy(model).eval()  # the trainer copies the model before the first step
        return model, ema, distill.Distiller(spec, state_path=state_path)

    def vfm_spec(self, **detector):
        vfm = dict(common.experiment('VD18')['distill']['vfm'])
        return {**detector, 'vfm': {**vfm, 'repo': 'unused', 'weights': 'unused'}}

    def stub_vfm(self):
        """Stands in for DINOv2: a fixed random 1x1 convolution of the stride-32 average-pooled image."""
        torch = self.torch
        import distill

        class StubVFM(torch.nn.Module):
            def __init__(self, vfm, stride=32):
                super().__init__()
                torch.manual_seed(7)
                self.stride, self.dim = stride, 768
                self.proj = torch.nn.Conv2d(3, 768, 1).requires_grad_(False)
                self.record = {'model': 'stub'}

            def forward(self, images):
                with torch.no_grad():
                    return self.proj(torch.nn.functional.avg_pool2d(images, self.stride))
        from unittest import mock
        return mock.patch.object(distill, 'VFMTeacher', StubVFM)

    def wrapped(self, d):
        def base_forward(name, m, x, t, args, training):
            return m(x, t if training else None), None

        def base_loss_for(name, crit, outputs, t, extra):
            return crit(outputs, t)
        return d.wrap_forward(base_forward), d.wrap_loss(base_loss_for)

    def test_teacher_selection_matches_the_teachers_own_decoder_input(self):
        torch = self.torch
        model, _, d = self.student()
        images, targets = self.batch()
        d.attach(model, images.device)
        kd = d.teacher_targets(images)
        t = d.teacher
        with torch.no_grad():
            memory, shapes, _ = t.decoder._get_encoder_input(t.encoder(t.backbone(images)))
            _, ref_unact, enc_boxes, enc_logits = t.decoder._get_decoder_input(memory, shapes)
        self.assertTrue(torch.equal(kd['ref_unact'], ref_unact))
        self.assertTrue(torch.equal(kd['t_enc_logits'], enc_logits))
        self.assertTrue(torch.allclose(kd['t_enc_boxes'], enc_boxes))
        self.assertEqual(tuple(kd['t_logits'].shape), (2, 300, 6))

    def test_extra_pass_on_the_students_own_selection_reproduces_its_outputs(self):
        torch = self.torch
        model, _, d = self.student()
        images, targets = self.batch()
        d.attach(model, images.device)
        import distill
        with torch.no_grad():
            out = model(images, targets)  # with denoising queries, which the matching queries cannot see
            dec, s = model.decoder, d.s
            _, topk = torch.topk(s['enc_logits'].max(-1).values, dec.num_queries, dim=1)
            _, shapes, _ = distill.flatten_levels([s[f'proj{i}'] for i in range(3)])
            anchors, _ = dec._generate_anchors(shapes)
            ref = distill.gather_rows(s['enc_box'] + anchors, topk)
            mine = d.student_queries({'topk': topk, 'ref_unact': ref})
        self.assertTrue(torch.allclose(mine['s_logits'][-1], out['pred_logits'], atol=1e-5))
        self.assertTrue(torch.allclose(mine['s_boxes'][-1], out['pred_boxes'], atol=1e-5))
        for layer, aux in enumerate(out['aux_outputs'][:-1]):
            self.assertTrue(torch.allclose(mine['s_logits'][layer], aux['pred_logits'], atol=1e-5))
        self.assertTrue(torch.allclose(mine['s_enc_logits'], out['aux_outputs'][-1]['pred_logits'], atol=1e-6))
        self.assertTrue(torch.allclose(mine['s_enc_boxes'], out['aux_outputs'][-1]['pred_boxes'], atol=1e-6))

    def test_training_step_adds_losses_and_only_the_student_learns(self):
        torch = self.torch
        model, ema, d = self.student()
        criterion = self.criterion.train()
        images, targets = self.batch()
        forward, loss_for = self.wrapped(d)
        outputs, extra = forward('rtdetr', model, images, targets, None, True)
        self.assertIn('kd', outputs)
        losses = loss_for('rtdetr', criterion, outputs, targets, extra)
        self.assertTrue({'loss_kd_feat', 'loss_kd_cls', 'loss_kd_box', 'loss_vfl'} <= set(losses))
        for key in ('loss_kd_feat', 'loss_kd_cls', 'loss_kd_box'):
            value = losses[key].detach()
            self.assertTrue(torch.isfinite(value) and float(value) > 0, key)
        sum(losses[k] for k in ('loss_kd_feat', 'loss_kd_cls', 'loss_kd_box')).backward()
        for name in ('backbone.conv1.conv1_1.conv.weight', 'decoder.enc_score_head.weight',
                     'decoder.dec_score_head.0.weight', 'decoder.dec_bbox_head.2.layers.2.weight',
                     'encoder.input_proj.0.0.weight'):
            grad = dict(model.named_parameters())[name].grad
            self.assertTrue(grad is not None and grad.abs().sum() > 0, name)
        self.assertFalse(any(p.requires_grad or p.grad is not None for p in d.teacher.parameters()))
        self.assertFalse(d.teacher.training)
        # the EMA copy made before the first step is not hooked, and evaluation bypasses the teacher
        with torch.no_grad():
            evaluated, _ = forward('rtdetr', ema, images, None, None, False)
        self.assertNotIn('kd', evaluated)
        self.assertEqual((d.s, d.t), ({}, {}))
        self.assertNotIn('teacher', dict(model.named_children()))
        with self.assertRaises(RuntimeError):
            d.attach(ema, images.device)

    def test_general_points_are_decoded_by_the_teacher(self):
        import distill
        torch = self.torch
        model, _, d = self.student({**self.spec, 'general_points': 40})
        images, targets = self.batch()
        d.attach(model, images.device)
        kd = d.teacher_targets(images)
        gidx = kd['gidx']
        self.assertEqual(tuple(gidx.shape), (2, 40))
        self.assertTrue(all(len(set(row.tolist())) == 40 for row in gidx))
        t = d.teacher
        dec = t.decoder
        with torch.no_grad():
            memory, shapes, starts = dec._get_encoder_input(t.encoder(t.backbone(images)))
            anchors, valid_mask = dec.anchors, dec.valid_mask
            out_memory = dec.enc_output(valid_mask.to(memory.dtype) * memory)
            ref = distill.gather_rows(dec.enc_bbox_head(out_memory) + anchors, gidx)
            boxes, logits = dec.decoder(distill.gather_rows(out_memory, gidx), ref, memory, shapes, starts,
                                        dec.dec_bbox_head, dec.dec_score_head, dec.query_pos_head, attn_mask=None)
        self.assertTrue(torch.isfinite(distill.gather_rows(anchors.repeat(2, 1, 1), gidx)).all())
        self.assertTrue(torch.allclose(kd['g_ref_unact'], ref, atol=1e-6))
        self.assertTrue(torch.allclose(kd['g_t_logits'], logits[-1], atol=1e-5))
        self.assertTrue(torch.allclose(kd['g_t_boxes'], boxes[-1], atol=1e-5))
        self.assertTrue(torch.equal(kd['g_valid'], torch.ones(2, 40)))
        # the student decodes the same points: specific ones first, then the general ones
        model(images, targets)
        mine = d.student_queries(kd)
        self.assertEqual(tuple(mine['s_logits'].shape), (3, 2, 340, 6))
        self.assertEqual(tuple(mine['s_enc_boxes'].shape), (2, 340, 4))
        d.s.clear()

    def test_query_distillation_weights_specific_and_general_points_in_both_heads(self):
        """loss_kd_cls and loss_kd_box equal a float64 reference that weights every specific and general
        point by the teacher's top score, in the decoder (teacher's final-layer scores) and in the encoder
        head (teacher's encoder-head scores), with points at invalid anchors left out."""
        self.check_query_weights(1)

    def test_small_boost_reaches_both_heads(self):
        """KDS18: the same reference with every weight also times clamp((1/40) / side, 1, 4) of the
        teacher's box at the point (final box in the decoder term, encoder box in the encoder-head term)."""
        self.check_query_weights(4)

    def check_query_weights(self, boost):
        torch = self.torch
        spec = {**self.spec, 'general_points': 40, **({'small_boost': boost} if boost != 1 else {})}
        model, _, d = self.student(spec)
        forward, loss_for = self.wrapped(d)
        images, targets = self.batch()
        outputs, extra = forward('rtdetr', model, images, targets, None, True)
        kd = outputs['kd']
        kd['valid'][:, :5] = 0  # as if five of the teacher's specific points sat at invalid anchors
        # the untrained teacher's boxes are all large; shrink some, as on porosity (factors 2.5 and 4)
        kd['t_boxes'][:, 5:15, 2:] = 0.01
        kd['g_t_enc_boxes'][:, :10, 2:] = 0.004
        ref = {k: v.detach().double() for k, v in kd.items() if torch.is_tensor(v) and v.is_floating_point()}
        losses = loss_for('rtdetr', self.criterion.train(), outputs, targets, extra)
        import distill as d_mod

        def reference(s_logits, s_boxes, t_logits, t_boxes, valid, weighted=True, boost=boost):
            t, s = torch.sigmoid(t_logits), torch.sigmoid(s_logits)
            kl = (torch.xlogy(t, t) - torch.xlogy(t, s) + torch.xlogy(1 - t, 1 - t) - torch.xlogy(1 - t, 1 - s)).sum(-1)
            side = (t_boxes[..., 2] * t_boxes[..., 3]).sqrt()
            weight = t.max(-1).values * valid * ((1 / 40) / side).clamp(1.0, float(boost))
            norm = weight.sum().clamp(min=1.0)
            per_box = 5 * (s_boxes - t_boxes).abs().sum(-1) + 2 * (1 - d_mod.paired_giou(s_boxes, t_boxes.expand_as(s_boxes)))
            return (((weight if weighted else valid) * kl).sum() / norm, (weight * per_box).sum() / norm)
        cat = lambda a, b: torch.concat([ref[a], ref[b]], 1)
        valid = cat('valid', 'g_valid')
        self.assertEqual(tuple(ref['s_logits'].shape), (3, 2, 340, 6))
        self.assertEqual(float(valid.sum()), 2 * 340 - 2 * 5)
        dec = reference(ref['s_logits'], ref['s_boxes'], cat('t_logits', 'g_t_logits'), cat('t_boxes', 'g_t_boxes'), valid)
        enc = reference(ref['s_enc_logits'][None], ref['s_enc_boxes'][None], cat('t_enc_logits', 'g_t_enc_logits'),
                        cat('t_enc_boxes', 'g_t_enc_boxes'), valid)
        logit_weight = float(self.spec['logit_weight'])
        want_cls = logit_weight * float(dec[0] + enc[0])
        self.assertAlmostEqual(float(losses['loss_kd_cls'].detach()), want_cls, delta=1e-4 * want_cls)
        want_box = logit_weight * float(dec[1] + enc[1])
        self.assertAlmostEqual(float(losses['loss_kd_box'].detach()), want_box, delta=1e-4 * want_box)
        # dividing by the summed weight without weighting each point would be a different number
        unweighted = logit_weight * float(
            reference(ref['s_logits'], ref['s_boxes'], cat('t_logits', 'g_t_logits'), cat('t_boxes', 'g_t_boxes'),
                      valid, weighted=False)[0]
            + reference(ref['s_enc_logits'][None], ref['s_enc_boxes'][None], cat('t_enc_logits', 'g_t_enc_logits'),
                        cat('t_enc_boxes', 'g_t_enc_boxes'), valid, weighted=False)[0])
        self.assertGreater(unweighted, 2 * want_cls)
        if boost != 1:  # without the boost both losses are ten times the tolerance above away from these
            plain = [logit_weight * float(a + b) for a, b in zip(
                reference(ref['s_logits'], ref['s_boxes'], cat('t_logits', 'g_t_logits'), cat('t_boxes', 'g_t_boxes'),
                          valid, boost=1),
                reference(ref['s_enc_logits'][None], ref['s_enc_boxes'][None], cat('t_enc_logits', 'g_t_enc_logits'),
                          cat('t_enc_boxes', 'g_t_enc_boxes'), valid, boost=1))]
            self.assertGreater(abs(plain[0] - want_cls), 1e-3 * want_cls)
            self.assertGreater(abs(plain[1] - want_box), 1e-3 * want_box)

    def test_difference_weights_reach_both_heads(self):
        """DW18: loss_kd_cls and loss_kd_box equal a float64 reference with BCKD's weights in the decoder term
        (every layer against the teacher's final scores) and in the encoder-head term, points at invalid
        anchors left out, divided by the summed top-score weight as in KDG18."""
        torch = self.torch
        import distill as d_mod
        model, _, d = self.student({**self.spec, 'general_points': 40, 'point_weight': 'difference'})
        forward, loss_for = self.wrapped(d)
        images, targets = self.batch()
        outputs, extra = forward('rtdetr', model, images, targets, None, True)
        kd = outputs['kd']
        kd['valid'][:, :5] = 0
        ref = {k: v.detach().double() for k, v in kd.items() if torch.is_tensor(v) and v.is_floating_point()}
        losses = loss_for('rtdetr', self.criterion.train(), outputs, targets, extra)

        def reference(s_logits, s_boxes, t_logits, t_boxes, valid):
            t, s = torch.sigmoid(t_logits), torch.sigmoid(s_logits)
            kl = torch.xlogy(t, t) - torch.xlogy(t, s) + torch.xlogy(1 - t, 1 - t) - torch.xlogy(1 - t, 1 - s)
            diff = (s - t).abs() * valid[..., None]
            norm = (t.max(-1).values * valid).sum().clamp(min=1.0)
            giou = d_mod.paired_giou(s_boxes, t_boxes.expand_as(s_boxes))
            per_box = 5 * (s_boxes - t_boxes).abs().sum(-1) + 2 * (1 - giou)
            return (diff * kl).sum() / norm, (diff.amax(-1) * per_box).sum() / norm
        cat = lambda a, b: torch.concat([ref[a], ref[b]], 1)  # noqa: E731
        valid = cat('valid', 'g_valid')
        dec = reference(ref['s_logits'], ref['s_boxes'], cat('t_logits', 'g_t_logits'), cat('t_boxes', 'g_t_boxes'), valid)
        enc = reference(ref['s_enc_logits'][None], ref['s_enc_boxes'][None], cat('t_enc_logits', 'g_t_enc_logits'),
                        cat('t_enc_boxes', 'g_t_enc_boxes'), valid)
        want_cls, want_box = float(dec[0] + enc[0]), float(dec[1] + enc[1])
        self.assertAlmostEqual(float(losses['loss_kd_cls'].detach()), want_cls, delta=1e-4 * want_cls)
        self.assertAlmostEqual(float(losses['loss_kd_box'].detach()), want_box, delta=1e-4 * want_box)

    def test_fgd_uses_the_batch_boxes_and_reaches_the_student(self):
        """FGD18 / FGDS18: loss_kd_feat is FGD's alpha, beta, gamma combination of the released code's terms
        on the encoder maps and the batch's boxes, summed over the chosen levels; the batch boxes travel in
        kd['gt']; the gradient reaches the student's encoder and backbone; the log row carries the terms."""
        torch = self.torch
        import distill as d_mod
        for levels in (None, [0]):
            with self.subTest(levels=levels):
                spec = {**self.spec, 'feature_weight': 1, 'feature_tau': 0.5, 'feature_loss': 'fgd',
                        **({'feature_levels': levels} if levels else {})}
                model, _, d = self.student(spec)
                forward, loss_for = self.wrapped(d)
                images, _ = self.batch()
                # box edges 4 px off a multiple of 8, so no edge falls on a cell border at stride 8, 16 or 32
                px = [torch.tensor([[20.0, 36.0, 44.0, 60.0], [60.0, 20.0, 124.0, 100.0]]),
                      torch.tensor([[36.0, 44.0, 100.0, 124.0]])]
                targets = [{'labels': torch.tensor(labels),
                            'boxes': torch.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2,
                                                  b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1) / self.SIZE}
                           for labels, b in zip(([1, 4], [5]), px)]
                outputs, extra = forward('rtdetr', model, images, targets, None, True)
                kd = outputs['kd']
                self.assertEqual([g['boxes'].tolist() for g in kd['gt']], [t['boxes'].tolist() for t in targets])
                pairs = [(s.detach(), t) for s, t in zip(kd['s_feats'], kd['t_feats'])]
                losses = loss_for('rtdetr', self.criterion.train(), outputs, targets, extra)
                want = 0.0
                for i in (levels or range(len(pairs))):
                    fg, bg, att = LossTests.released_fgd(*pairs[i], px, (self.SIZE, self.SIZE), 0.5)
                    want += float(d_mod.FGD_ALPHA * fg + d_mod.FGD_BETA * bg + d_mod.FGD_GAMMA * att)
                got = losses['loss_kd_feat']
                self.assertAlmostEqual(float(got.detach()), want, delta=1e-4 * want)
                self.assertEqual(set(d.fgd_stats), {'fgd_fg', 'fgd_bg', 'fgd_att', 'fgd_top_cell'})
                t0 = pairs[(levels or [0])[0]][1]
                top = d_mod.fgd_attention(t0, 0.5)[0].flatten(1).amax(1) / t0[0, 0].numel()
                self.assertAlmostEqual(d.fgd_stats['fgd_top_cell'], round(float(top.mean()), 5), places=5)
                got.backward()
                for name in ('backbone.conv1.conv1_1.conv.weight', 'encoder.input_proj.0.0.weight'):
                    grad = dict(model.named_parameters())[name].grad
                    self.assertTrue(grad is not None and grad.abs().sum() > 0, name)
                self.assertFalse(any(p.grad is not None for p in d.teacher.parameters()))
        with self.assertRaises(ValueError):  # a level the encoder does not have
            model, _, d = self.student({**spec, 'feature_levels': [3]})
            d.attach(model, images.device)

    def test_standardised_fgd_and_pkd_reach_the_student(self):
        """FGDN18: loss_kd_feat is FGD's combination of the released code's terms on the PKD-standardised maps;
        PKD18: feature_weight times mmrazor's PKD term summed over the levels; both reach the student's encoder
        and backbone, not the teacher; the start line names feature_norm only when it is set."""
        torch = self.torch
        import distill as d_mod
        px = [torch.tensor([[20.0, 36.0, 44.0, 60.0], [60.0, 20.0, 124.0, 100.0]]),
              torch.tensor([[36.0, 44.0, 100.0, 124.0]])]
        targets = [{'labels': torch.tensor(labels),
                    'boxes': torch.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2,
                                          b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1) / self.SIZE}
                   for labels, b in zip(([1, 4], [5]), px)]
        for name, change in (('FGDN18', {'feature_weight': 1, 'feature_tau': 0.5, 'feature_loss': 'fgd',
                                         'feature_norm': 'standardize'}),
                             ('PKD18', {'feature_weight': 10, 'feature_loss': 'pkd'})):
            with self.subTest(name):
                model, _, d = self.student({**self.spec, **change})
                forward, loss_for = self.wrapped(d)
                images, _ = self.batch()
                outputs, extra = forward('rtdetr', model, images, targets, None, True)
                kd = outputs['kd']
                pairs = [(s.detach(), t) for s, t in zip(kd['s_feats'], kd['t_feats'])]
                losses = loss_for('rtdetr', self.criterion.train(), outputs, targets, extra)
                if name == 'FGDN18':
                    want = 0.0
                    for s, t in pairs:
                        fg, bg, att = LossTests.released_fgd(d_mod.pkd_norm(s), d_mod.pkd_norm(t), px,
                                                             (self.SIZE, self.SIZE), 0.5)
                        want += float(d_mod.FGD_ALPHA * fg + d_mod.FGD_BETA * bg + d_mod.FGD_GAMMA * att)
                else:
                    want = 10 * sum(float(LossTests.released_pkd(s, t)) for s, t in pairs)
                got = losses['loss_kd_feat']
                self.assertAlmostEqual(float(got.detach()), want, delta=1e-4 * want)
                got.backward()
                for param in ('backbone.conv1.conv1_1.conv.weight', 'encoder.input_proj.0.0.weight'):
                    grad = dict(model.named_parameters())[param].grad
                    self.assertTrue(grad is not None and grad.abs().sum() > 0, param)
                self.assertFalse(any(p.grad is not None for p in d.teacher.parameters()))

    def test_outlier_cwd_reaches_the_student(self):
        """OCW18: loss_kd_feat is feature_weight times CWD on every level without the teacher's top 1% cells; it
        reaches the student's encoder and backbone, not the teacher, and the start line names the share."""
        import contextlib
        import io
        torch = self.torch
        import distill as d_mod
        model, _, d = self.student({**self.spec, 'feature_outlier_share': 0.01})
        forward, loss_for = self.wrapped(d)
        images, targets = self.batch()
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            outputs, extra = forward('rtdetr', model, images, targets, None, True)
        line = json.loads(next(x for x in log.getvalue().splitlines() if x.startswith('DISTILL_TEACHER')).split(' ', 1)[1])
        self.assertEqual(line['feature_outlier_share'], 0.01)
        kd = outputs['kd']
        pairs = [(s.detach(), t) for s, t in zip(kd['s_feats'], kd['t_feats'])]
        losses = loss_for('rtdetr', self.criterion.train(), outputs, targets, extra)
        want = 5 * sum(float(d_mod.cwd_loss(s, t, 1.0, 0.01)) for s, t in pairs)
        plain = 5 * sum(float(d_mod.cwd_loss(s, t, 1.0)) for s, t in pairs)
        got = losses['loss_kd_feat']
        self.assertAlmostEqual(float(got.detach()), want, delta=1e-5 * want)
        self.assertNotAlmostEqual(want, plain, delta=1e-6 * plain)
        got.backward()
        for param in ('backbone.conv1.conv1_1.conv.weight', 'encoder.input_proj.0.0.weight'):
            grad = dict(model.named_parameters())[param].grad
            self.assertTrue(grad is not None and grad.abs().sum() > 0, param)
        self.assertFalse(any(p.grad is not None for p in d.teacher.parameters()))
        model, _, d = self.student(self.spec)  # without the share the start line stays as it was
        forward, _ = self.wrapped(d)
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            forward('rtdetr', model, images, targets, None, True)
        self.assertNotIn('feature_outlier_share', log.getvalue())

    def test_gt_points_are_decoded_by_the_teacher(self):
        """KDP18: for every ground-truth box the 3 positions whose teacher proposal overlaps it most, rank by
        rank, padded per batch (image 0 has two boxes, image 1 one), decoded by the teacher like the general
        points; the student decodes specific, general and ground-truth points in that order."""
        import distill
        torch = self.torch
        model, _, d = self.student({**self.spec, 'general_points': 40, 'gt_points': 3})
        images, targets = self.batch()
        d.attach(model, images.device)
        with self.assertRaises(ValueError):
            d.teacher_targets(images)  # the ground-truth points need the targets
        kd = d.teacher_targets(images, targets)
        t = d.teacher
        dec = t.decoder
        with torch.no_grad():
            memory, shapes, starts = dec._get_encoder_input(t.encoder(t.backbone(images)))
            anchors, valid_mask = dec.anchors, dec.valid_mask
            out_memory = dec.enc_output(valid_mask.to(memory.dtype) * memory)
            proposals = dec.enc_bbox_head(out_memory) + anchors
        finite = torch.isfinite(anchors[0]).all(-1)
        for b, target in enumerate(targets):
            iou = distill.pairwise_iou(torch.sigmoid(proposals[b]), target['boxes'])
            iou[~finite] = -1
            ranked = [iou[:, j].argsort(descending=True)[:3].tolist() for j in range(len(target['boxes']))]
            want = []
            for r in range(3):
                for column in ranked:
                    if column[r] not in want:
                        want.append(column[r])
            row = kd['oidx'][b][kd['o_valid'][b] > 0].tolist()
            self.assertEqual(row, want)
        self.assertEqual(tuple(kd['oidx'].shape), (2, 6))
        self.assertEqual(kd['o_valid'].sum(1).tolist(), [6.0, 3.0])
        self.assertTrue(torch.isfinite(distill.gather_rows(anchors.repeat(2, 1, 1), kd['oidx'])).all())
        ref = distill.gather_rows(proposals, kd['oidx'])
        with torch.no_grad():
            boxes, logits = dec.decoder(distill.gather_rows(out_memory, kd['oidx']), ref, memory, shapes, starts,
                                        dec.dec_bbox_head, dec.dec_score_head, dec.query_pos_head, attn_mask=None)
        self.assertTrue(torch.allclose(kd['o_ref_unact'], ref, atol=1e-6))
        self.assertTrue(torch.allclose(kd['o_t_logits'], logits[-1], atol=1e-5))
        self.assertTrue(torch.allclose(kd['o_t_boxes'], boxes[-1], atol=1e-5))
        model(images, targets)
        mine = d.student_queries(kd)
        self.assertEqual(tuple(mine['s_logits'].shape), (3, 2, 346, 6))
        self.assertEqual(tuple(mine['s_enc_boxes'].shape), (2, 346, 4))
        d.s.clear()

    def test_matching_never_takes_points_at_invalid_anchors(self):
        torch = self.torch
        model, _, d = self.student({**self.spec, 'logit_weight': 1, 'matched_iou_weight': True})
        images, targets = self.batch()
        d.attach(model, images.device)
        t_logits = torch.full((2, 5, 6), -5.0)
        t_logits[0, 0, 1] = t_logits[0, 1, 4] = t_logits[1, 0, 5] = 3.0
        t_boxes = torch.tensor([[0.5, 0.5, 0.2, 0.2]]).repeat(2, 5, 1)
        t_boxes[0, 0], t_boxes[0, 1], t_boxes[1, 0] = targets[0]['boxes'][0], targets[0]['boxes'][1], targets[1]['boxes'][0]
        valid = torch.ones(2, 5)
        valid[0, 0] = 0  # the perfect prediction for image 0's first box sits at an invalid anchor
        (cls, dec_iou), (enc_cls, enc_iou) = d.match(t_logits, t_boxes, t_boxes * 1.1, valid, targets)
        self.assertTrue(torch.equal(cls, enc_cls))
        self.assertEqual(int(cls[0, 0]), -1)
        self.assertEqual((cls >= 0).sum(1).tolist(), [2, 1])  # every box still matched, at valid points
        self.assertEqual((int(cls[0, 1]), int(cls[1, 0])), (4, 5))
        self.assertAlmostEqual(float(dec_iou[0, 1]), 1.0, places=5)
        self.assertLess(float(enc_iou[0, 1]), 1.0)
        self.assertEqual(d.match_stats['matched'], 3)

    def test_ground_truth_aware_losses_reach_both_heads(self):
        """KDA18: with ground-truth points, IoU weights and IoU target floors, loss_kd_cls and loss_kd_box equal
        a float64 reference built from an independent Hungarian matching (A6's costs) of the teacher's final
        predictions at all points: matched points weighted by the IoU of the teacher's box (final box in the
        decoder term, encoder box in the encoder-head term) and their class target floored at it; and the
        student, not the teacher, gets the gradients."""
        torch = self.torch
        import distill as d_mod
        from src.zoo.rtdetr.matcher import HungarianMatcher
        spec = {**self.spec, 'general_points': 40, 'gt_points': 3, 'matched_iou_weight': True,
                'matched_iou_target': True}
        model, _, d = self.student(spec)
        forward, loss_for = self.wrapped(d)
        images, targets = self.batch()
        outputs, extra = forward('rtdetr', model, images, targets, None, True)
        kd = outputs['kd']
        ref = {k: v.detach().double() for k, v in kd.items() if torch.is_tensor(v) and v.is_floating_point()}
        losses = loss_for('rtdetr', self.criterion.train(), outputs, targets, extra)
        cat = lambda *keys: torch.concat([ref[k] for k in keys], 1)
        t_logits, t_boxes = cat('t_logits', 'g_t_logits', 'o_t_logits'), cat('t_boxes', 'g_t_boxes', 'o_t_boxes')
        t_enc_logits = cat('t_enc_logits', 'g_t_enc_logits', 'o_t_enc_logits')
        t_enc_boxes = cat('t_enc_boxes', 'g_t_enc_boxes', 'o_t_enc_boxes')
        valid = cat('valid', 'g_valid', 'o_valid')
        self.assertEqual(tuple(ref['s_logits'].shape), (3, 2, 346, 6))
        self.assertEqual(float(valid.sum()), 2 * 340 + 9)  # image 1's padding does not count
        matcher = HungarianMatcher({'cost_class': 2, 'cost_bbox': 5, 'cost_giou': 2}, use_focal_loss=True)
        pairs = matcher({'pred_logits': t_logits.float(), 'pred_boxes': t_boxes.float()}, targets)
        m_class = torch.full(valid.shape, -1, dtype=torch.long)
        dec_iou, enc_iou = torch.zeros(valid.shape, dtype=torch.float64), torch.zeros(valid.shape, dtype=torch.float64)
        for b, (i, j) in enumerate(pairs):
            self.assertTrue(bool((valid[b, i] > 0).all()))  # untouched validity: the matching is the plain one
            m_class[b, i] = targets[b]['labels'][j]
            for q, g in zip(i.tolist(), j.tolist()):
                box = targets[b]['boxes'][g].double()[None]
                dec_iou[b, q] = d_mod.pairwise_iou(t_boxes[b, q][None], box)[0, 0]
                enc_iou[b, q] = d_mod.pairwise_iou(t_enc_boxes[b, q][None], box)[0, 0]
        hit = m_class >= 0
        self.assertEqual(int(hit.sum()), 3)
        self.assertEqual(d.match_stats['matched'], 3)

        def reference(s_logits, s_boxes, t_logits, t_boxes, iou):
            t = torch.sigmoid(t_logits)
            weight = torch.where(hit, iou, t.max(-1).values) * valid
            own = torch.nn.functional.one_hot(m_class.clamp(min=0), 6).bool() & hit[..., None]
            t = torch.where(own, torch.maximum(t, iou[..., None]), t)
            s = torch.sigmoid(s_logits)
            kl = (torch.xlogy(t, t) - torch.xlogy(t, s) + torch.xlogy(1 - t, 1 - t) - torch.xlogy(1 - t, 1 - s)).sum(-1)
            norm = weight.sum().clamp(min=1.0)
            per_box = 5 * (s_boxes - t_boxes).abs().sum(-1) + 2 * (1 - d_mod.paired_giou(s_boxes, t_boxes.expand_as(s_boxes)))
            return (weight * kl).sum() / norm, (weight * per_box).sum() / norm
        dec = reference(ref['s_logits'], ref['s_boxes'], t_logits, t_boxes, dec_iou)
        enc = reference(ref['s_enc_logits'][None], ref['s_enc_boxes'][None], t_enc_logits, t_enc_boxes, enc_iou)
        want_cls, want_box = float(dec[0] + enc[0]), float(dec[1] + enc[1])
        self.assertAlmostEqual(float(losses['loss_kd_cls'].detach()), want_cls, delta=1e-4 * want_cls)
        self.assertAlmostEqual(float(losses['loss_kd_box'].detach()), want_box, delta=1e-4 * want_box)
        # the plain KD-DETR weights on the same points give other numbers
        plain_cls = d_mod.query_losses(ref['s_logits'].float(), ref['s_boxes'].float(), t_logits.float(),
                                       t_boxes.float(), valid.float())[0]
        self.assertGreater(abs(float(plain_cls) - float(dec[0])), 1e-3 * float(dec[0]))
        (losses['loss_kd_cls'] + losses['loss_kd_box']).backward()
        grad = dict(model.named_parameters())['decoder.dec_score_head.0.weight'].grad
        self.assertTrue(grad is not None and grad.abs().sum() > 0)
        self.assertFalse(any(p.requires_grad or p.grad is not None for p in d.teacher.parameters()))

    def vfl_case(self):
        """Student outputs for the criterion's VFL: two images, five queries, six classes, three
        ground-truth boxes, matched as indices say."""
        torch = self.torch
        g = torch.Generator().manual_seed(5)
        outputs = {'pred_logits': torch.randn(2, 5, 6, generator=g),
                   'pred_boxes': torch.rand(2, 5, 4, generator=g) * 0.3 + 0.2}
        _, targets = self.batch()
        indices = [(torch.tensor([3, 0]), torch.tensor([1, 0])), (torch.tensor([2]), torch.tensor([0]))]
        return outputs, targets, indices

    def test_floored_vfl_is_rtdetrs_vfl_with_the_target_raised(self):
        """Without a floor, or with a floor of 0, floored_vfl gives RT-DETR's own loss_labels_vfl exactly;
        with one, a float64 reference of the VFL whose matched target (and positive weight) is
        max(IoU, floor), so a floor below the IoU changes nothing."""
        torch = self.torch
        import distill
        from src.zoo.rtdetr.box_ops import box_cxcywh_to_xyxy, box_iou
        criterion = copy.deepcopy(self.criterion)
        outputs, targets, indices = self.vfl_case()
        plain = criterion.loss_labels_vfl(outputs, targets, indices, 3.0)['loss_vfl']
        for floors in (None, [torch.zeros(2), torch.zeros(1)]):
            t = targets if floors is None else [{**x, 'score_floor': f} for x, f in zip(targets, floors)]
            loss, stats = distill.floored_vfl(criterion, outputs, t, indices, 3.0)
            self.assertTrue(torch.equal(loss, plain))
            self.assertEqual(stats['vfl_raised'], 0.0)
        idx = criterion._get_src_permutation_idx(indices)
        boxes = torch.cat([x['boxes'][j] for x, (_, j) in zip(targets, indices)])
        iou = box_iou(box_cxcywh_to_xyxy(outputs['pred_boxes'][idx]), box_cxcywh_to_xyxy(boxes))[0].diagonal()
        labels = torch.cat([x['labels'][j] for x, (_, j) in zip(targets, indices)])

        def reference(target_iou):
            x = outputs['pred_logits'].double()
            onehot = torch.zeros_like(x)
            onehot[idx[0], idx[1], labels] = 1.0
            score = torch.zeros_like(x)
            score[idx[0], idx[1], labels] = target_iou.double()
            p = torch.sigmoid(x)
            weight = criterion.alpha * p.pow(criterion.gamma) * (1 - onehot) + score
            bce = -(score * torch.log(p) + (1 - score) * torch.log(1 - p))
            return float((weight * bce).mean(1).sum() * x.shape[1] / 3.0)
        self.assertAlmostEqual(float(plain), reference(iou), places=5)
        # image 0: box 0 (query 0) floor 0.9, box 1 (query 3) floor 0; image 1: box 0 (query 2) floor 0.95
        floors = [torch.tensor([0.9, 0.0]), torch.tensor([0.95])]
        loss, stats = distill.floored_vfl(criterion, outputs, [{**x, 'score_floor': f} for x, f in zip(targets, floors)],
                                          indices, 3.0)
        floor = torch.cat([f[j] for f, (_, j) in zip(floors, indices)])
        self.assertTrue(bool((floor > iou)[[1, 2]].all()) and float(floor[0]) == 0.0)  # two of three raised
        self.assertAlmostEqual(float(loss), reference(torch.maximum(iou, floor)), places=5)
        self.assertNotAlmostEqual(float(loss), float(plain), places=3)
        self.assertEqual(stats['vfl_raised'], round(2 / 3, 5))
        self.assertAlmostEqual(stats['vfl_target'], float(torch.maximum(iou, floor).mean()), places=4)
        self.assertAlmostEqual(stats['vfl_iou'], float(iou.mean()), places=4)

    def test_floors_come_from_the_teachers_matched_predictions(self):
        """Each ground-truth box's floor is the IoU of the teacher prediction matched to it (A6's costs) or
        the teacher's score for its class there; a perfect prediction at an invalid anchor is not used."""
        torch = self.torch
        images, targets = self.batch()
        t_logits = torch.full((2, 5, 6), -5.0)
        t_logits[0, 0, 1], t_logits[0, 1, 4], t_logits[1, 0, 5], t_logits[1, 3, 5] = 2.0, 1.0, 3.0, 4.0
        t_boxes = torch.tensor([[0.5, 0.5, 0.2, 0.2]]).repeat(2, 5, 1)
        t_boxes[0, 0] = targets[0]['boxes'][0] * torch.tensor([1.0, 1.0, 1.2, 1.0])  # IoU 1 / 1.2
        t_boxes[0, 1] = targets[0]['boxes'][1]
        t_boxes[1, 0], t_boxes[1, 3] = targets[1]['boxes'][0], targets[1]['boxes'][0] * torch.tensor([1.0, 1.0, 0.5, 1.0])
        valid = torch.ones(2, 5)
        valid[1, 0] = 0  # image 1's perfect box sits at an invalid anchor: the half-width one is matched instead
        kd = {'t_logits': t_logits, 't_boxes': t_boxes, 'valid': valid,
              'gt': [{'labels': t['labels'], 'boxes': t['boxes']} for t in targets]}
        want = {'teacher_iou': [[1 / 1.2, 1.0], [0.5]],
                'teacher_score': [[float(torch.sigmoid(torch.tensor(2.0))), float(torch.sigmoid(torch.tensor(1.0)))],
                                  [float(torch.sigmoid(torch.tensor(4.0)))]]}
        for floor, expected in want.items():
            with self.subTest(floor):
                model, _, d = self.student({**self.spec, 'feature_weight': 0, 'logit_weight': 0, 'score_floor': floor})
                d.attach(model, images.device)
                got = d.floors(kd)
                self.assertEqual([len(f) for f in got], [2, 1])
                for f, e in zip(got, expected):
                    self.assertTrue(torch.allclose(f, torch.tensor(e), atol=1e-5), (floor, f, e))
                self.assertEqual(d.floor_stats['floor_boxes'], 3)

    def test_a_floor_alone_floors_every_vfl_term_and_nothing_else(self):
        """FLI18: no query or feature distillation, so no distillation loss; the teacher still decodes
        the batch, and with floors above every IoU each VFL term of the criterion (final layer, auxiliary
        layers, encoder head, denoising) differs from the plain criterion's on the same outputs, while the
        box terms are the same. A run without a floor leaves its criterion as it was."""
        torch = self.torch
        from unittest import mock
        images, targets = self.batch()
        model, _, plain_d = self.student({**self.spec, 'logit_weight': 1, 'general_points': 40})
        criterion = copy.deepcopy(self.criterion).train()
        forward, loss_for = self.wrapped(plain_d)
        outputs, extra = forward('rtdetr', model, images, targets, None, True)
        loss_for('rtdetr', criterion, outputs, targets, extra)
        self.assertNotIn('loss_labels_vfl', criterion.__dict__)  # KDG18 and the other runs: RT-DETR's own VFL

        spec = {**self.spec, 'feature_weight': 0, 'logit_weight': 0, 'score_floor': 'teacher_iou'}
        model, _, d = self.student(spec)
        forward, loss_for = self.wrapped(d)
        outputs, extra = forward('rtdetr', model, images, targets, None, True)
        self.assertEqual(tuple(outputs['kd']['t_logits'].shape), (2, 300, 6))
        self.assertNotIn('s_logits', outputs['kd'])  # no extra student pass without query distillation
        plain = copy.deepcopy(self.criterion).train()({k: v for k, v in outputs.items() if k != 'kd'}, targets)
        floored = copy.deepcopy(self.criterion).train()
        high = [torch.full((len(t['labels']),), 0.999) for t in targets]

        def floors(kd):
            d.floor_stats = {'floor_boxes': 3}
            return high
        with mock.patch.object(d, 'floors', side_effect=floors):
            losses = loss_for('rtdetr', floored, outputs, targets, extra)
        self.assertEqual(set(losses), set(plain))
        self.assertFalse(any(k.startswith('loss_kd') for k in losses))
        vfl = [k for k in plain if k.startswith('loss_vfl')]
        self.assertEqual(len(vfl), 1 + 3 + 3)  # final layer; two auxiliary layers and the encoder head; denoising
        for k in plain:
            with self.subTest(k):
                if k in vfl:
                    self.assertGreater(abs(float(losses[k].detach()) - float(plain[k].detach())), 1e-4)
                else:
                    self.assertEqual(float(losses[k].detach()), float(plain[k].detach()))
        self.assertEqual(d.floor_stats['vfl_raised'], 1.0)
        self.assertEqual(targets[0].keys(), {'labels', 'boxes'})  # the batch's own targets are left as they were
        # the real floors: the same plumbing, the teacher's own matching
        outputs, extra = forward('rtdetr', model, images, targets, None, True)
        losses = loss_for('rtdetr', floored, outputs, targets, extra)
        self.assertEqual(d.floor_stats['floor_boxes'], 3)
        self.assertTrue(torch.isfinite(sum(losses.values())))
        sum(losses.values()).backward()
        self.assertFalse(any(p.requires_grad or p.grad is not None for p in d.teacher.parameters()))
        # a criterion without VFL cannot take a floor
        other = copy.deepcopy(self.criterion)
        other.losses = ['focal', 'boxes']
        with self.assertRaises(ValueError):
            d.install_floor(other)

    def test_training_step_with_general_points_and_the_vfm_teacher(self):
        torch = self.torch
        with tempfile.TemporaryDirectory() as tmp, self.stub_vfm():
            state = Path(tmp) / 'distill_gam.json'
            spec = self.vfm_spec(**{**self.spec, 'general_points': 40})
            model, ema, d = self.student(spec, state_path=state)
            forward, loss_for = self.wrapped(d)
            images, targets = self.batch()
            outputs, extra = forward('rtdetr', model, images, targets, None, True)
            kd = outputs['kd']
            self.assertEqual(tuple(kd['vfm'].shape), (2, 768, 5, 5))
            self.assertEqual(tuple(kd['s_aifi'].shape), (2, 25, 256))
            losses = loss_for('rtdetr', self.criterion.train(), outputs, targets, extra)
            for key in ('loss_kd_feat', 'loss_kd_cls', 'loss_kd_box', 'loss_kd_dsi'):
                value = losses[key].detach()
                self.assertTrue(torch.isfinite(value) and float(value) > 0, key)
            self.assertLess(float(losses['loss_kd_dsi'].detach()), 5 * 2.0 + 1e-6)  # weight 5 times (1 - cos) <= 2
            sum(losses.values()).backward()
            grads = dict(model.named_parameters())
            for name in ('encoder.dsi_projector.weight', 'encoder.encoder.0.layers.0.linear1.weight',
                         'backbone.conv1.conv1_1.conv.weight', 'decoder.dec_score_head.0.weight'):
                self.assertTrue(grads[name].grad is not None and grads[name].grad.abs().sum() > 0, name)
            self.assertIn('encoder.dsi_projector.weight', ema.state_dict())  # the EMA and checkpoints carry it
            # GAM: one step's AIFI gradient share, then the epoch-end update and its saved state
            d.epoch_end()
            self.assertEqual(len(d.gam_history), 1)
            row = d.gam_history[0]
            self.assertEqual(row['steps'], 1)
            self.assertTrue(0 < row['aifi_grad_percent'] < 100)
            import distill
            expected, _ = distill.gam_update(5.0, row['aifi_grad_percent'], 3.5, 0.25)
            self.assertAlmostEqual(d.vfm_weight, expected)
            self.assertAlmostEqual(json.loads(state.read_text())['weight'], expected)
            d.epoch_end()  # nothing trained since: no second row
            self.assertEqual(len(d.gam_history), 1)
            # a resumed run continues from the adapted weight
            model2, _, d2 = self.student(spec, state_path=state)
            d2.attach(model2, images.device)
            self.assertAlmostEqual(d2.vfm_weight, expected)
            self.assertEqual(len(d2.gam_history), 1)
            # evaluation bypasses the teachers
            with torch.no_grad():
                evaluated, _ = forward('rtdetr', ema, images, None, None, False)
            self.assertNotIn('kd', evaluated)

    def test_vfm_only_needs_the_projector(self):
        import distill
        with self.stub_vfm():
            spec = self.vfm_spec()
            model, _, d = self.student(spec)
            forward, loss_for = self.wrapped(d)
            images, targets = self.batch()
            outputs, extra = forward('rtdetr', model, images, targets, None, True)
            losses = loss_for('rtdetr', self.criterion.train(), outputs, targets, extra)
            self.assertEqual({k for k in losses if k.startswith('loss_kd')}, {'loss_kd_dsi'})
            self.assertIsNone(d.teacher)
            bare = copy.deepcopy(self.student_model).train()
            with self.assertRaises(RuntimeError):
                distill.Distiller(spec).attach(bare, images.device)

    def test_coco_loading_leaves_only_the_projector_fresh(self):
        torch = self.torch
        try:
            import rtdetr_lib
        except Exception as error:  # the trainer's imports are not available here
            self.skipTest(f'rtdetr_lib: {error}')
        import distill
        vfm = common.experiment('VD18')['distill']['vfm']
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'coco.pth'
            torch.save({'model': self.student_model.state_dict()}, path)
            model = distill.attach_projector(copy.deepcopy(self.student_model), vfm)
            report = rtdetr_lib.load_coco_weights_from(path, fresh_prefixes=('encoder.dsi_projector.',))('rtdetr', model)
            self.assertEqual(sorted(report['reinitialized_keys']),
                             ['encoder.dsi_projector.bias', 'encoder.dsi_projector.weight'])
            with self.assertRaises(AssertionError):
                rtdetr_lib.load_coco_weights_from(path)('rtdetr', copy.deepcopy(model))

    def test_global_config_is_restored_after_building_the_teacher(self):
        from src.core import yaml_utils
        before = yaml.safe_dump({k: v.get('depth') for k, v in yaml_utils.GLOBAL_CONFIG.items()
                                 if isinstance(v, dict) and 'depth' in v})
        model, _, d = self.student()
        d.attach(model, self.torch.device('cpu'))
        after = yaml.safe_dump({k: v.get('depth') for k, v in yaml_utils.GLOBAL_CONFIG.items()
                                if isinstance(v, dict) and 'depth' in v})
        self.assertEqual(before, after)
        self.assertEqual(yaml_utils.GLOBAL_CONFIG['PResNet']['depth'], 18)

    def test_a_teacher_with_other_losses_leaves_the_student_alone(self):
        """Issue 94: KDGK18's V3K teacher (VFL weight 3, class matching cost 1, same network as A6) turned
        the R18 student's VFL weight from 1 into 3. rtdetr_pytorch merges configs into shared dicts in place
        and the built criterion keeps a reference to its weight_dict."""
        from src.core import yaml_utils
        exp = common.experiment('KDGK18')
        v3k = self.small_config(exp['distill']['teacher_native_config'], 'V3K')
        spec = {**self.spec, 'teacher': 'V3K', 'teacher_native_config': str(v3k)}

        def settings(c):
            m = c.matcher
            return {'weight_dict': dict(c.weight_dict), 'losses': list(c.losses), 'alpha': c.alpha,
                    'gamma': c.gamma, 'num_classes': c.num_classes, 'empty_weight': c.empty_weight.tolist(),
                    'matcher': [m.cost_class, m.cost_bbox, m.cost_giou, m.use_focal_loss, m.alpha, m.gamma]}
        before = settings(self.criterion)
        self.assertEqual(before['weight_dict'], {'loss_vfl': 1, 'loss_bbox': 5, 'loss_giou': 2})
        self.assertEqual(before['matcher'][:3], [2, 5, 2])
        registry = dict(yaml_utils.GLOBAL_CONFIG)

        def snapshot(value):
            # Copies of the dicts and lists, the very same leaf objects: a deep copy would also copy
            # sentinels such as torch.optim's `required` (older SGD's lr default), which then compare unequal.
            if isinstance(value, dict):
                return {k: snapshot(v) for k, v in value.items()}
            if isinstance(value, list):
                return [snapshot(v) for v in value]
            return value
        values = snapshot({k: v for k, v in registry.items() if isinstance(v, dict)})
        model, _, d = self.student(spec)
        d.attach(model, self.torch.device('cpu'))
        self.assertEqual(d.record['teacher'], 'V3K')  # the checkpoint loaded strictly into V3K's network
        self.assertEqual(settings(self.criterion), before)
        # The registry is back to the very objects it held, with the values they had.
        self.assertEqual(set(yaml_utils.GLOBAL_CONFIG), set(registry))
        for key, entry in registry.items():
            self.assertIs(yaml_utils.GLOBAL_CONFIG[key], entry, key)
        self.assertEqual({k: v for k, v in yaml_utils.GLOBAL_CONFIG.items() if isinstance(v, dict)}, values)

    def test_wrong_teacher_hash_stops_before_training(self):
        import distill
        with self.assertRaises(SystemExit):
            distill.verify_teacher({**self.spec, 'teacher_weights_sha256': '0' * 64})


if __name__ == '__main__':
    unittest.main()
