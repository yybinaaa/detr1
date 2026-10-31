"""R18A, DF18, DQ18, DFQ18 and DFQ18K differ only where their entries say, the distillation losses vanish
when the student matches the teacher, and on small real RT-DETR models the extra student pass reproduces
the trainer's own decoding while gradients reach the student only."""
import copy
import hashlib
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import common  # noqa: E402

DESCRIPTIVE = {'id', 'title', 'role', 'base', 'change'}
STUDENTS = ['DF18', 'DQ18', 'DFQ18', 'DFQ18K']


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
                self.assertEqual(distill['feature_tau'], 1.0)

    def test_weights_and_teachers(self):
        got = {e: (common.experiment(e)['distill']['feature_weight'], common.experiment(e)['distill']['logit_weight'],
                   common.experiment(e)['distill']['teacher']) for e in STUDENTS}
        self.assertEqual(got, {'DF18': (5, 0, 'A6'), 'DQ18': (0, 1, 'A6'), 'DFQ18': (5, 1, 'A6'),
                               'DFQ18K': (5, 1, 'V3K')})
        for exp_id in STUDENTS:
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

    def test_spec_checks(self):
        import distill as kd
        spec = dict(common.experiment('DFQ18')['distill'])
        for bad in ({'feature_weight': 0, 'logit_weight': 0}, {'feature_weight': -1}, {'feature_tau': 0}):
            with self.subTest(bad), self.assertRaises(ValueError):
                kd.check_spec({**spec, **bad})
        with self.assertRaises(ValueError):
            kd.check_spec({**spec, 'extra': 1})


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
            cfg = yaml.safe_load(common.repo_path(common.experiment(exp_id)['native_config']).read_text())
            for block in ('HybridEncoder', 'RTDETRTransformer'):
                cfg[block]['eval_spatial_size'] = [cls.SIZE, cls.SIZE]
            path = tmp / f'{exp_id}.yml'
            path.write_text(yaml.safe_dump(cfg))
            return path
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
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def batch(self):
        torch = self.torch
        g = torch.Generator().manual_seed(3)
        images = torch.rand(2, 3, self.SIZE, self.SIZE, generator=g)
        targets = [{'labels': torch.tensor([1, 4]), 'boxes': torch.tensor([[0.3, 0.4, 0.1, 0.1], [0.6, 0.5, 0.3, 0.2]])},
                   {'labels': torch.tensor([5]), 'boxes': torch.tensor([[0.5, 0.5, 0.4, 0.6]])}]
        return images, targets

    def student(self):
        import distill
        torch = self.torch
        torch.manual_seed(0)
        model = copy.deepcopy(self.student_model).train()
        ema = copy.deepcopy(model).eval()  # the trainer copies the model before the first step
        return model, ema, distill.Distiller(self.spec)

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

        def base_forward(name, m, x, t, args, training):
            return m(x, t if training else None), None

        def base_loss_for(name, crit, outputs, t, extra):
            return crit(outputs, t)
        forward, loss_for = d.wrap_forward(base_forward), d.wrap_loss(base_loss_for)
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

    def test_wrong_teacher_hash_stops_before_training(self):
        import distill
        with self.assertRaises(SystemExit):
            distill.verify_teacher({**self.spec, 'teacher_weights_sha256': '0' * 64})


if __name__ == '__main__':
    unittest.main()
