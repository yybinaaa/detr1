"""SQ1-R18, KDG18-SQ1 and KDG18-SQ1E: SQ1's static content queries on the R18 student, without and with KDG18's
query distillation. The entries and the native config change only what they say; on small real models the R18
COCO weights load with only the static vectors fresh, and with student_query_content static the student's pass on
its own selection reproduces its detection outputs, while the default (encoder) keeps KDG18's passes."""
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
R18_SQ = 'rtdetr_vs_yolo26/configs/rtdetr_r18_native_sq_replace.yml'
STATIC_KEYS = {'static_fusion': 'replace', 'num_static_queries': 300, 'static_attn_heads': 8}
NEW = ('SQ1-R18', 'KDG18-SQ1', 'KDG18-SQ1E')
# Every StaticQueryTransformer option at its default, and the upstream learnt_init_query off (see small_config)
DECODER_DEFAULTS = {'learnt_init_query': False}
STATIC_DEFAULTS = {'static_layer_scale': None, 'num_global_tokens': 0, 'global_image_token': False,
                   'train_content_group': False, 'class_content': False, 'layer_rank_content': False,
                   'class_content_alpha': 1.0, 'class_content_gate': 'none',
                   'class_content_target': 'decoder_input', 'class_content_embed': 'denoising'}


def native(path):
    return yaml.safe_load(common.repo_path(path).read_text())


def torch_available():
    return importlib.util.find_spec('torch') is not None


def rtdetr_available():
    """torch plus rtdetr_pytorch's model package (DETR environment, or torchvision with datapoints)."""
    if not torch_available():
        return False
    sys.path.insert(0, str(common.REPO / 'rtdetr_pytorch'))
    try:
        import src.zoo.rtdetr  # noqa: F401
    except Exception:
        return False
    return True


def rest(entry, *drop):
    return {k: v for k, v in entry.items() if k not in DESCRIPTIVE | {'native_config', *drop}}


class DefinitionTests(unittest.TestCase):
    def test_native_config_is_the_r18_config_with_sq1s_decoder_change(self):
        """The same change SQ1 makes to A6's config: the decoder's name and the three static keys."""
        r18 = native(common.experiment('R18A')['native_config'])
        sq = native(R18_SQ)
        self.assertEqual(sq['RTDETR'].pop('decoder'), 'StaticQueryTransformer')
        self.assertEqual(r18['RTDETR'].pop('decoder'), 'RTDETRTransformer')
        block = sq.pop('StaticQueryTransformer')
        self.assertEqual({k: block.pop(k) for k in STATIC_KEYS}, STATIC_KEYS)
        self.assertEqual(block, r18.pop('RTDETRTransformer'))
        self.assertEqual(sq, r18)
        # SQ1 adds exactly these keys to A6's decoder block
        a6, sq1 = native(common.experiment('A6')['native_config']), native(common.experiment('SQ1')['native_config'])
        added = {k: v for k, v in sq1['StaticQueryTransformer'].items() if k not in a6['RTDETRTransformer']}
        self.assertEqual(added, STATIC_KEYS)
        self.assertEqual(native(R18_SQ)['StaticQueryTransformer']['num_decoder_layers'], 3)

    def test_sq1_r18_is_r18a_with_the_static_query_config(self):
        e, r18a = common.experiment('SQ1-R18'), common.experiment('R18A')
        self.assertEqual((e['base'], e['native_config']), ('R18A', R18_SQ))
        self.assertEqual(rest(e), rest(r18a))
        self.assertNotIn('distill', e)

    def test_kdg18_sq1_entries_are_kdg18_with_the_static_query_student(self):
        kdg18 = common.experiment('KDG18')
        for exp_id in ('KDG18-SQ1', 'KDG18-SQ1E'):
            with self.subTest(exp_id):
                e = common.experiment(exp_id)
                self.assertEqual((e['base'], e['native_config']), ('KDG18', R18_SQ))
                self.assertEqual(rest(e, 'distill'), rest(kdg18, 'distill'))
        self.assertEqual(common.experiment('KDG18-SQ1E')['distill'], kdg18['distill'])
        self.assertEqual(common.experiment('KDG18-SQ1')['distill'], {**kdg18['distill'], 'student_query_content': 'static'})
        # only the static-query students set the option (KDG18-SQ1 here; the SQ9 and teacher-side grid in
        # test_query_factorial.py)
        mx = common.matrix()
        for exp_id, entry in {**mx['experiments'], **mx['improvements']}.items():
            if exp_id not in ('KDG18-SQ1', 'KDG18-SQ1TS', 'KDG18-SQ9', 'KDG18-SQ9TS', 'KDG18-SQ1SH',
                              'KDG18-SQ1TI'):  # the last two: test_query_factorial.py
                self.assertNotIn('student_query_content', entry.get('distill') or {}, exp_id)

    def test_new_entries_are_single_seed_with_early_stopping(self):
        for exp_id in NEW:
            with self.subTest(exp_id):
                e = common.experiment(exp_id)
                self.assertNotIn(exp_id, common.matrix()['experiments'])
                self.assertEqual((e['epochs'], e['lr_drop'], e['early_stop_patience'], e['scale']), (120, 100, 20, 'r18'))

    @unittest.skipUnless(torch_available(), 'needs torch')
    def test_spec_check(self):
        import distill
        spec = dict(common.experiment('KDG18-SQ1')['distill'])
        distill.check_spec(spec)
        for bad in ('learned', 'Static', None):
            with self.assertRaises(ValueError):
                distill.check_spec({**spec, 'student_query_content': bad})
        with self.assertRaises(ValueError):  # only the query losses decode distillation points
            distill.check_spec({**spec, 'logit_weight': 0, 'feature_weight': 5, 'general_points': 0})


@unittest.skipUnless(rtdetr_available(), 'needs torch and rtdetr_pytorch')
class SmallModelTests(unittest.TestCase):
    """A6 teacher, R18A and SQ1-R18 students from the real configs at 160x160 on the CPU."""
    SIZE = 160

    @classmethod
    def setUpClass(cls):
        import torch
        import static_query  # noqa: F401  (registers StaticQueryTransformer)
        from src.core import YAMLConfig
        cls.torch = torch
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        torch.manual_seed(1)
        teacher = YAMLConfig(str(cls.small_config(common.experiment('A6')['native_config'], 'A6'))).model
        for head in [*teacher.decoder.dec_bbox_head, teacher.decoder.enc_bbox_head]:
            torch.nn.init.normal_(head.layers[-1].weight, std=0.05)  # untrained zeros would match any student
        weights = tmp / 'teacher.pth'
        torch.save({'ema': teacher.state_dict(), 'epoch': 62, 'best_ap': 0.497}, weights)
        torch.manual_seed(0)
        r18 = YAMLConfig(str(cls.small_config(common.experiment('R18A')['native_config'], 'R18A')))
        cls.r18a = r18.model
        torch.manual_seed(0)
        sq = YAMLConfig(str(cls.small_config(R18_SQ, 'SQ1-R18')))
        cls.sq_model, cls.criterion = sq.model, sq.criterion
        base = dict(common.experiment('KDG18')['distill'])
        cls.spec = {**base, 'teacher_native_config': str(tmp / 'A6.yml'), 'teacher_weights': str(weights),
                    'teacher_weights_sha256': hashlib.sha256(weights.read_bytes()).hexdigest(), 'general_points': 40}

    @classmethod
    def small_config(cls, native_config, name):
        cfg = yaml.safe_load(common.repo_path(native_config).read_text())
        for block in ('HybridEncoder', 'RTDETRTransformer', 'StaticQueryTransformer'):
            if block in cfg:
                cfg[block]['eval_spatial_size'] = [cls.SIZE, cls.SIZE]
        # rtdetr_pytorch merges every config into one shared registry, so an option a config leaves out keeps the
        # value of the config built before it in this process (test_static_query_experiments builds upstream
        # learnt_init_query and SQ9's class content); training builds one config per process.
        for block, defaults in (('RTDETRTransformer', DECODER_DEFAULTS),
                                ('StaticQueryTransformer', {**DECODER_DEFAULTS, **STATIC_DEFAULTS})):
            for key, value in defaults.items():
                if block in cfg:
                    cfg[block].setdefault(key, value)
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

    def student(self, content=None, model=None):
        import distill
        self.torch.manual_seed(0)
        spec = dict(self.spec)
        if content:
            spec['student_query_content'] = content
        return copy.deepcopy(model if model is not None else self.sq_model).train(), distill.Distiller(spec)

    def test_decoder_and_fresh_tensors(self):
        import static_query
        dec = self.sq_model.decoder
        self.assertIsInstance(dec, static_query.StaticQueryTransformer)
        self.assertEqual((dec.static_query.mode, len(dec.decoder.layers)), ('replace', 3))
        # the R18 checkpoint (an R18A model here) loads; only the static vectors are missing
        missing, unexpected = copy.deepcopy(self.sq_model).load_state_dict(self.r18a.state_dict(), strict=False)
        self.assertEqual((missing, unexpected), (['decoder.static_query.embed.weight'], []))

    def test_trainer_starts_only_the_static_vectors_fresh(self):
        try:  # imported inside the test: rtdetr_lib puts benchmarks/weld_only first on sys.path (#137)
            import rtdetr_lib
        except Exception as error:  # the trainer's imports are not available here
            self.skipTest(f'rtdetr_lib: {error}')
        for exp_id in NEW:
            self.assertEqual(rtdetr_lib.native_fresh_prefixes(common.experiment(exp_id)), ('decoder.static_query.',))
        for exp_id in ('R18A', 'KDG18'):
            self.assertEqual(rtdetr_lib.native_fresh_prefixes(common.experiment(exp_id)), ())

    def own_selection(self, model, d):
        """The student's training forward and the points of its own selection (positions, initial boxes)."""
        import distill
        torch = self.torch
        images, targets = self.batch()
        d.attach(model, images.device)
        out = model(images, targets)
        dec, s = model.decoder, d.s
        _, topk = torch.topk(s['enc_logits'].max(-1).values, dec.num_queries, dim=1)
        _, shapes, _ = distill.flatten_levels([s[f'proj{i}'] for i in range(3)])
        anchors, _ = dec._generate_anchors(shapes)
        ref = distill.gather_rows(s['enc_box'] + anchors, topk)
        return out, d.student_queries({'topk': topk, 'ref_unact': ref})

    def test_static_content_pass_reproduces_the_students_own_queries(self):
        torch = self.torch
        model, d = self.student('static')
        with torch.no_grad():
            out, mine = self.own_selection(model, d)
        self.assertTrue(torch.allclose(mine['s_logits'][-1], out['pred_logits'], atol=1e-5))
        self.assertTrue(torch.allclose(mine['s_boxes'][-1], out['pred_boxes'], atol=1e-5))
        for layer, aux in enumerate(out['aux_outputs'][:-1]):
            self.assertTrue(torch.allclose(mine['s_logits'][layer], aux['pred_logits'], atol=1e-5))
        d.s.clear()

    def test_encoder_content_pass_is_kdg18s_and_not_the_students_own_queries(self):
        """The default decodes the encoder content at each point (KDG18's pass), which is not how the static
        student builds its own queries."""
        import distill
        torch = self.torch
        model, d = self.student()
        with torch.no_grad():
            out, mine = self.own_selection(model, d)
            dec, s = model.decoder, d.s
            _, topk = torch.topk(s['enc_logits'].max(-1).values, dec.num_queries, dim=1)
            memory, shapes, starts = distill.flatten_levels([s[f'proj{i}'] for i in range(3)])
            anchors, _ = dec._generate_anchors(shapes)
            ref = distill.gather_rows(s['enc_box'] + anchors, topk)
            _, logits = dec.decoder(distill.gather_rows(s['memory_out'], topk), ref, memory, shapes, starts,
                                    dec.dec_bbox_head, dec.dec_score_head, dec.query_pos_head, attn_mask=None)
        self.assertEqual(d.student_content, distill.STUDENT_CONTENTS[0])
        self.assertTrue(torch.allclose(mine['s_logits'], logits, atol=1e-6))
        self.assertFalse(torch.allclose(mine['s_logits'][-1], out['pred_logits'], atol=1e-3))
        d.s.clear()

    def test_training_step_and_gradients_of_the_static_vectors(self):
        """Both variants train with finite distillation losses; only static sends them to the static vectors."""
        torch = self.torch
        images, targets = self.batch()
        criterion = self.criterion.train()

        def base_forward(name, m, x, t, args, training):
            return m(x, t if training else None), None

        def base_loss_for(name, crit, outputs, t, extra):
            return crit(outputs, t)
        for content, reaches in (('static', True), (None, False)):
            with self.subTest(content or 'encoder'):
                model, d = self.student(content)
                outputs, extra = d.wrap_forward(base_forward)('rtdetr', model, images, targets, None, True)
                self.assertEqual(tuple(outputs['kd']['s_logits'].shape), (3, 2, 340, 6))
                losses = d.wrap_loss(base_loss_for)('rtdetr', criterion, outputs, targets, extra)
                kd = sum(losses[k] for k in ('loss_kd_cls', 'loss_kd_box'))
                self.assertTrue(torch.isfinite(kd) and float(kd) > 0)
                kd.backward(retain_graph=True)
                grad = model.decoder.static_query.embed.weight.grad
                self.assertEqual(grad is not None and bool(grad.abs().sum() > 0), reaches)
                model.zero_grad(set_to_none=True)
                losses['loss_vfl'].backward()  # the detection loss trains them in either case, as in SQ1
                grad = model.decoder.static_query.embed.weight.grad
                self.assertTrue(grad is not None and grad.abs().sum() > 0)
                self.assertFalse(any(p.grad is not None for p in d.teacher.parameters()))

    def test_static_needs_a_static_query_student(self):
        model, d = self.student('static', model=self.r18a)
        with self.assertRaises(ValueError):
            d.attach(model, self.torch.device('cpu'))


if __name__ == '__main__':
    unittest.main()
