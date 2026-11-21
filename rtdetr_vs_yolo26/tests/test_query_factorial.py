"""Teacher × student query grid on the R18 student (SQ9-R18, KDG18-SQ9, KDG18-SQ1T, KDG18-SQ1TS, KDG18-SQ9T,
KDG18-SQ9TS): SQ1's static content or SQ9's static content plus class prior on the teacher side, the student
side or both, with KDG18's query distillation. The entries change only what they say and pin the archived
teacher checkpoints; on small real models each static decoder's own content rule reproduces its detection
queries on its own selection (student and teacher side, SQ1 and SQ9), and a training step runs with both.

The fusion follow-ups of KDG18-SQ1TS change one option each: KDG18-SQ1SH shares the teacher's content at every
distillation point (student_query_content teacher), KDG18-SQ1TI starts the student's static vectors from the
teacher's (static_init teacher)."""
import copy
import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import common  # noqa: E402

DESCRIPTIVE = {'id', 'title', 'role', 'base', 'change'}
R18 = 'rtdetr_vs_yolo26/configs/rtdetr_r18_native.yml'
R18_SQ1 = 'rtdetr_vs_yolo26/configs/rtdetr_r18_native_sq_replace.yml'
R18_SQ9 = 'rtdetr_vs_yolo26/configs/rtdetr_r18_native_sq_replace_class.yml'
TEACHER_KEYS = ('teacher', 'teacher_native_config', 'teacher_weights', 'teacher_weights_sha256')
# exp_id: (teacher, student native config, student_query_content static, teacher_query_content static)
GRID = {
    'KDG18-SQ9': ('A6', R18_SQ9, True, False),
    'KDG18-SQ1T': ('SQ1', R18, False, True),
    'KDG18-SQ1TS': ('SQ1', R18_SQ1, True, True),
    'KDG18-SQ9T': ('SQ9', R18, False, True),
    'KDG18-SQ9TS': ('SQ9', R18_SQ9, True, True),
}
# KDG18-SQ1TS plus one option each: (where the option sits, the option)
FUSION = {'KDG18-SQ1SH': ('distill', {'student_query_content': 'teacher'}),
          'KDG18-SQ1TI': ('entry', {'static_init': 'teacher'})}
DECODER_DEFAULTS = {'learnt_init_query': False}
STATIC_DEFAULTS = {'static_layer_scale': None, 'num_global_tokens': 0, 'global_image_token': False,
                   'train_content_group': False, 'class_content': False, 'layer_rank_content': False,
                   'class_content_alpha': 1.0, 'class_content_gate': 'none',
                   'class_content_target': 'decoder_input', 'class_content_embed': 'denoising'}


def native(path):
    return yaml.safe_load(common.repo_path(path).read_text())


def rest(entry, *drop):
    return {k: v for k, v in entry.items() if k not in DESCRIPTIVE | {'native_config', *drop}}


def base_forward(name, m, x, t, args, training):
    return m(x, t if training else None), None


def base_loss_for(name, crit, outputs, t, extra):
    return crit(outputs, t)


def torch_available():
    return importlib.util.find_spec('torch') is not None


def rtdetr_available():
    if not torch_available():
        return False
    sys.path.insert(0, str(common.REPO / 'rtdetr_pytorch'))
    try:
        import src.zoo.rtdetr  # noqa: F401
    except Exception:
        return False
    return True


class DefinitionTests(unittest.TestCase):
    def test_r18_sq9_config_adds_only_the_class_prior(self):
        """The same change as SQ9 makes to SQ1 at R50: class_content: true."""
        sq1, sq9 = native(R18_SQ1), native(R18_SQ9)
        self.assertIs(sq9['StaticQueryTransformer'].pop('class_content'), True)
        self.assertEqual(sq9, sq1)
        r50_sq1 = native(common.experiment('SQ1')['native_config'])
        r50_sq9 = native(common.experiment('SQ9')['native_config'])
        self.assertIs(r50_sq9['StaticQueryTransformer'].pop('class_content'), True)
        self.assertEqual(r50_sq9, r50_sq1)

    def test_sq9_r18_is_r18a_with_the_sq9_decoder(self):
        e = common.experiment('SQ9-R18')
        self.assertEqual((e['base'], e['native_config']), ('R18A', R18_SQ9))
        self.assertEqual(rest(e), rest(common.experiment('R18A')))
        self.assertNotIn('distill', e)

    def test_grid_entries_are_kdg18_with_their_teacher_and_student(self):
        kdg18 = common.experiment('KDG18')
        base = {k: v for k, v in kdg18['distill'].items() if k not in TEACHER_KEYS}
        for exp_id, (teacher, student, student_static, teacher_static) in GRID.items():
            with self.subTest(exp_id):
                e = common.experiment(exp_id)
                self.assertEqual((e['base'], e['native_config']), ('KDG18', student))
                self.assertEqual(rest(e, 'distill'), rest(kdg18, 'distill'))
                d = dict(e['distill'])
                self.assertEqual(d.pop('student_query_content', None), 'static' if student_static else None)
                self.assertEqual(d.pop('teacher_query_content', None), 'static' if teacher_static else None)
                t = common.experiment(teacher)
                self.assertEqual(d['teacher'], teacher)
                self.assertEqual(d['teacher_native_config'], t['native_config'])
                self.assertEqual(d['teacher_weights'], f'outputs/rtdetr_vs_yolo26/{teacher}_s42/best.pth')
                self.assertEqual({k: v for k, v in d.items() if k not in TEACHER_KEYS}, base)
        # the A6-teacher cells already run: KDG18 (neither), KDG18-SQ1 (student SQ1)
        self.assertEqual(common.experiment('KDG18-SQ1')['native_config'], R18_SQ1)

    def test_teacher_checkpoints_are_the_archived_seed_42_best(self):
        """The pinned SHA256 of each teacher is the one its archived best evaluation recorded."""
        for teacher in ('A6', 'SQ1', 'SQ9'):
            with self.subTest(teacher):
                record = json.loads((common.REPO / f'results/runs/rtdetr_vs_yolo26/{teacher}_s42/'
                                     'best_validation_provenance.json').read_text())
                pinned = {common.experiment(e)['distill']['teacher_weights_sha256'] for e in GRID
                          if common.experiment(e)['distill']['teacher'] == teacher}
                if teacher == 'A6':
                    pinned.add(common.experiment('KDG18')['distill']['teacher_weights_sha256'])
                self.assertEqual(pinned, {record['checkpoint_sha256']})

    def test_fusion_entries_are_kdg18_sq1ts_with_one_option(self):
        ts = common.experiment('KDG18-SQ1TS')
        for exp_id, (where, option) in FUSION.items():
            with self.subTest(exp_id):
                e = common.experiment(exp_id)
                self.assertEqual((e['base'], e['native_config']), ('KDG18-SQ1TS', ts['native_config']))
                if where == 'distill':
                    self.assertEqual(rest(e, 'distill'), rest(ts, 'distill'))
                    self.assertEqual(e['distill'], {**ts['distill'], **option})
                else:
                    self.assertEqual(rest(e, *option), rest(ts))
                    self.assertEqual({k: e[k] for k in option}, option)
        mx = common.matrix()
        owners = [k for k, v in {**mx['experiments'], **mx['improvements']}.items() if 'static_init' in v]
        self.assertEqual(owners, ['KDG18-SQ1TI'])

    def test_teacher_init_runs_only_on_a_fresh_start_before_the_ema(self):
        """train.py loads the COCO weights (and with them the teacher's static vectors) only when not resuming,
        and copies the EMA afterwards, so the EMA starts from them too and a resumed run keeps its own."""
        src = (common.REPO / 'benchmarks/weld_only/train.py').read_text()
        load = src.index("report['pretrained']=load_coco_weights(cli.model,model)")
        self.assertIn('if cfg["initialization"]=="coco" and not cli.resume:', src[max(0, load - 120):load])
        self.assertLess(load, src.index('ema=copy.deepcopy(model)'))

    def test_new_entries_are_single_seed_r18_with_early_stopping(self):
        for exp_id in ('SQ9-R18', *GRID, *FUSION):
            with self.subTest(exp_id):
                e = common.experiment(exp_id)
                self.assertNotIn(exp_id, common.matrix()['experiments'])
                self.assertEqual((e['scale'], e['epochs'], e['lr_drop'], e['early_stop_patience']), ('r18', 120, 100, 20))

    @unittest.skipUnless(torch_available(), 'needs torch')
    def test_spec_check(self):
        import distill
        for exp_id in GRID:
            distill.check_spec(dict(common.experiment(exp_id)['distill']))
        spec = dict(common.experiment('KDG18-SQ1T')['distill'])
        for bad in ('learned', 'Static', None):
            with self.assertRaises(ValueError):
                distill.check_spec({**spec, 'teacher_query_content': bad})
        with self.assertRaises(ValueError):  # without general or ground-truth points the option changes nothing
            distill.check_spec({**spec, 'general_points': 0})
        shared = dict(common.experiment('KDG18-SQ1SH')['distill'])
        distill.check_spec(shared)
        for teacher_content in ('encoder', None):  # the shared content is a static teacher's at every set
            bad = {k: v for k, v in shared.items() if k != 'teacher_query_content'}
            if teacher_content:
                bad['teacher_query_content'] = teacher_content
            with self.assertRaises(ValueError):
                distill.check_spec(bad)

    @unittest.skipUnless(torch_available(), 'needs torch')
    def test_static_init_source(self):
        try:
            import rtdetr_lib
        except Exception as error:  # the trainer's imports are not available here
            self.skipTest(f'rtdetr_lib: {error}')
        ti = common.experiment('KDG18-SQ1TI')
        self.assertEqual(rtdetr_lib.static_init_source(ti), ti['distill'])
        self.assertIsNone(rtdetr_lib.static_init_source(common.experiment('KDG18-SQ1TS')))
        for bad in ({**ti, 'static_init': 'coco'}, {k: v for k, v in ti.items() if k != 'distill'},
                    {**common.experiment('KDG18-SQ1T'), 'static_init': 'teacher'}):  # last: no static student
            with self.assertRaises(ValueError):
                rtdetr_lib.static_init_source(bad)


@unittest.skipUnless(rtdetr_available(), 'needs torch and rtdetr_pytorch')
class SmallModelTests(unittest.TestCase):
    """SQ1 / SQ9 teachers and R18A / SQ1-R18 / SQ9-R18 students from the real configs at 160x160 on the CPU."""
    SIZE = 160

    @classmethod
    def setUpClass(cls):
        import torch
        import static_query  # noqa: F401  (registers StaticQueryTransformer)
        from src.core import YAMLConfig
        cls.torch = torch
        cls.tmp = tempfile.TemporaryDirectory()
        cls.teachers, cls.students = {}, {}
        for name in ('A6', 'SQ1', 'SQ9'):
            torch.manual_seed(1)
            cfg = cls.small_config(common.experiment(name)['native_config'], name)
            model = YAMLConfig(str(cfg)).model
            for head in [*model.decoder.dec_bbox_head, model.decoder.enc_bbox_head]:
                torch.nn.init.normal_(head.layers[-1].weight, std=0.05)  # untrained zeros would match any student
            weights = Path(cls.tmp.name) / f'{name}.pth'
            torch.save({'ema': model.state_dict(), 'epoch': 50, 'best_ap': 0.5}, weights)
            cls.teachers[name] = {'teacher': name, 'teacher_native_config': str(cfg), 'teacher_weights': str(weights),
                                  'teacher_weights_sha256': hashlib.sha256(weights.read_bytes()).hexdigest()}
        for name, path in (('R18A', R18), ('SQ1-R18', R18_SQ1), ('SQ9-R18', R18_SQ9)):
            torch.manual_seed(0)
            built = YAMLConfig(str(cls.small_config(path, name)))
            cls.students[name] = (built.model, built.criterion)

    @classmethod
    def small_config(cls, native_config, name):
        cfg = yaml.safe_load(common.repo_path(native_config).read_text())
        for block in ('HybridEncoder', 'RTDETRTransformer', 'StaticQueryTransformer'):
            if block in cfg:
                cfg[block]['eval_spatial_size'] = [cls.SIZE, cls.SIZE]
        # rtdetr_pytorch merges every config into one shared registry, so an option a config leaves out keeps the
        # value of the config built before it in this process; training builds one config per process.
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

    def distiller(self, teacher, student, student_static=False, teacher_static=False, student_content=None):
        import distill
        spec = {**common.experiment('KDG18')['distill'], **self.teachers[teacher], 'general_points': 40}
        if student_static:
            spec['student_query_content'] = 'static'
        if student_content:
            spec['student_query_content'] = student_content
        if teacher_static:
            spec['teacher_query_content'] = 'static'
        self.torch.manual_seed(0)
        model, criterion = self.students[student]
        return copy.deepcopy(model).train(), criterion, distill.Distiller(spec)

    def own_rule_reproduces(self, model, store, train):
        """Run the model, then decode its own selection with own_content_rule; compare with its outputs."""
        import distill
        torch = self.torch
        images, targets = self.batch()
        model.train(train)
        out = model(images, targets if train else None)
        dec = model.decoder
        _, topk = torch.topk(store['enc_logits'].max(-1).values, dec.num_queries, dim=1)
        memory, shapes, starts = distill.flatten_levels([store[f'proj{i}'] for i in range(dec.num_levels)])
        anchors, _ = dec._generate_anchors(shapes)
        ref = distill.gather_rows(store['enc_box'] + anchors, topk)
        boxes, logits = distill.decode_points(dec, store['memory_out'], topk, ref, memory, shapes, starts,
                                              distill.own_content_rule(dec, store))
        return (torch.allclose(logits[-1], out['pred_logits'], atol=1e-5)
                and torch.allclose(boxes[-1], out['pred_boxes'], atol=1e-5))

    def test_own_rule_reproduces_the_student_queries(self):
        """Student side, training mode (with denoising queries): SQ1-R18 and SQ9-R18."""
        for student in ('SQ1-R18', 'SQ9-R18'):
            with self.subTest(student), self.torch.no_grad():
                model, _, d = self.distiller('A6', student, student_static=True)
                d.attach(model, self.torch.device('cpu'))
                self.assertTrue(self.own_rule_reproduces(model, d.s, train=True))
                d.s.clear()

    def test_own_rule_reproduces_the_teacher_queries(self):
        """Teacher side, eval mode as the teacher runs: SQ1 and SQ9 at R50."""
        for teacher in ('SQ1', 'SQ9'):
            with self.subTest(teacher), self.torch.no_grad():
                model, _, d = self.distiller(teacher, 'R18A', teacher_static=True)
                d.attach(model, self.torch.device('cpu'))
                self.assertEqual(d.teacher_content, 'static')
                self.assertEqual(d.teacher_slots, 300)
                self.assertTrue(self.own_rule_reproduces(d.teacher, d.t, train=False))
                d.t.clear()

    def test_class_prior_is_part_of_the_sq9_rule(self):
        """Without the class prior the SQ9 student's own selection is not reproduced, so the rule needs it."""
        import distill
        torch = self.torch
        model, _, d = self.distiller('A6', 'SQ9-R18', student_static=True)
        with torch.no_grad():
            d.attach(model, torch.device('cpu'))
            images, targets = self.batch()
            out = model(images, targets)
            dec, s = model.decoder, d.s
            _, topk = torch.topk(s['enc_logits'].max(-1).values, dec.num_queries, dim=1)
            memory, shapes, starts = distill.flatten_levels([s[f'proj{i}'] for i in range(3)])
            anchors, _ = dec._generate_anchors(shapes)
            ref = distill.gather_rows(s['enc_box'] + anchors, topk)
            _, logits = distill.decode_points(dec, s['memory_out'], topk, ref, memory, shapes, starts,
                                              lambda content, index: dec.static_query(content))
        self.assertFalse(torch.allclose(logits[-1], out['pred_logits'], atol=1e-3))
        d.s.clear()

    def test_teacher_content_changes_only_the_general_point_targets(self):
        """For an SQ1 teacher the specific-point targets are its detection outputs either way; the general-point
        targets differ between the encoder content and the teacher's own rule."""
        torch = self.torch
        images, targets = self.batch()
        got = {}
        for static in (False, True):
            model, _, d = self.distiller('SQ1', 'R18A', teacher_static=static)
            d.attach(model, torch.device('cpu'))
            torch.manual_seed(7)  # the same general points both times
            got[static] = d.teacher_targets(images, targets)
        self.assertTrue(torch.equal(got[False]['gidx'], got[True]['gidx']))
        self.assertTrue(torch.allclose(got[False]['t_logits'], got[True]['t_logits']))
        self.assertFalse(torch.allclose(got[False]['g_t_logits'], got[True]['g_t_logits'], atol=1e-3))

    def test_static_needs_a_static_query_teacher(self):
        model, _, d = self.distiller('A6', 'R18A', teacher_static=True)
        with self.assertRaises(ValueError):
            d.attach(model, self.torch.device('cpu'))

    def test_training_step_with_both_sides_static(self):
        """KDG18-SQ9TS-like: an SQ9 teacher and an SQ9-R18 student, both with their own rule."""
        torch = self.torch
        images, targets = self.batch()
        for teacher, student in (('SQ9', 'SQ9-R18'), ('SQ1', 'SQ1-R18'), ('SQ1', 'R18A')):
            with self.subTest(f'{teacher} -> {student}'):
                model, criterion, d = self.distiller(teacher, student, student_static=student != 'R18A',
                                                     teacher_static=True)
                outputs, extra = d.wrap_forward(base_forward)('rtdetr', model, images, targets, None, True)
                self.assertEqual(tuple(outputs['kd']['s_logits'].shape), (3, 2, 340, 6))
                losses = d.wrap_loss(base_loss_for)('rtdetr', criterion.train(), outputs, targets, extra)
                kd = sum(losses[k] for k in ('loss_kd_cls', 'loss_kd_box'))
                self.assertTrue(torch.isfinite(kd) and float(kd) > 0)
                kd.backward()
                self.assertFalse(any(p.grad is not None for p in d.teacher.parameters()))
                if student != 'R18A':
                    grad = model.decoder.static_query.embed.weight.grad
                    self.assertTrue(grad is not None and grad.abs().sum() > 0)

    def test_shared_content_is_the_teachers_static_vectors(self):
        """KDG18-SQ1SH: at every point set the student decodes the teacher's S_i (SQ1: replace), i.e. exactly
        what its own rule gives once its static vectors are the teacher's, and not what its own S_i give; the
        teacher's targets do not change."""
        torch = self.torch
        images, targets = self.batch()
        got = {}
        with torch.no_grad():
            for name in ('shared', 'copied', 'own'):
                model, _, d = self.distiller('SQ1', 'SQ1-R18', teacher_static=True,
                                             student_content='teacher' if name == 'shared' else 'static')
                d.attach(model, torch.device('cpu'))
                teacher_static = d.teacher.decoder.static_query.embed.weight
                if name == 'copied':
                    model.decoder.static_query.embed.weight.copy_(teacher_static)
                model(images, targets)  # fills the student's hooks (encoder side only)
                torch.manual_seed(7)  # the same general points every time
                kd = d.teacher_targets(images, targets)
                got[name] = (kd, d.student_queries(kd), teacher_static.clone())
                d.s.clear()
        kd, shared, static = got['shared']
        self.assertTrue(torch.equal(kd['t_content'], static[None, :300].expand(2, -1, -1)))
        self.assertTrue(torch.equal(kd['g_t_content'], static[None, :40].expand(2, -1, -1)))
        self.assertNotIn('t_content', got['own'][0])
        for key in ('t_logits', 'g_t_logits', 'g_t_boxes'):
            self.assertTrue(torch.allclose(kd[key], got['own'][0][key]))
        for key in ('s_logits', 's_boxes'):
            self.assertTrue(torch.allclose(shared[key], got['copied'][1][key], atol=1e-5), key)
        self.assertFalse(torch.allclose(shared['s_logits'], got['own'][1]['s_logits'], atol=1e-3))

    def test_shared_content_needs_a_static_teacher_and_student(self):
        for teacher, student in (('SQ1', 'R18A'), ('A6', 'SQ1-R18')):
            with self.subTest(f'{teacher} -> {student}'):
                model, _, d = self.distiller(teacher, student, teacher_static=True, student_content='teacher')
                with self.assertRaises(ValueError):
                    d.attach(model, self.torch.device('cpu'))

    def test_training_step_with_shared_content(self):
        """The distillation loss trains the student's decoder on the teacher's content; the student's own static
        vectors take no part in it (only the detection loss updates them)."""
        torch = self.torch
        images, targets = self.batch()
        model, criterion, d = self.distiller('SQ1', 'SQ1-R18', teacher_static=True, student_content='teacher')
        outputs, extra = d.wrap_forward(base_forward)('rtdetr', model, images, targets, None, True)
        self.assertEqual(tuple(outputs['kd']['s_logits'].shape), (3, 2, 340, 6))
        losses = d.wrap_loss(base_loss_for)('rtdetr', criterion.train(), outputs, targets, extra)
        kd = sum(losses[k] for k in ('loss_kd_cls', 'loss_kd_box'))
        self.assertTrue(torch.isfinite(kd) and float(kd) > 0)
        kd.backward()
        self.assertFalse(any(p.grad is not None for p in d.teacher.parameters()))
        grad = model.decoder.static_query.embed.weight.grad
        self.assertTrue(grad is None or float(grad.abs().sum()) == 0)
        layers = [p.grad for p in model.decoder.decoder.parameters() if p.grad is not None]
        self.assertTrue(layers and any(float(g.abs().sum()) > 0 for g in layers))

    def test_teacher_init_copies_the_static_queries(self):
        """KDG18-SQ1TI: after the COCO load the student's static vectors are the pinned teacher's exactly (and so
        is the EMA copied from the model afterwards); without static_init they keep their own initialisation."""
        torch = self.torch
        try:
            import rtdetr_lib
        except Exception as error:  # the trainer's imports are not available here
            self.skipTest(f'rtdetr_lib: {error}')
        spec = self.teachers['SQ1']
        static = torch.load(spec['teacher_weights'], map_location='cpu')['ema']['decoder.static_query.embed.weight']
        fresh = ('decoder.static_query.',)
        with tempfile.TemporaryDirectory() as tmp:
            coco = Path(tmp) / 'coco.pth'  # an R18 detector without static queries, as the COCO checkpoint
            torch.save({'ema': {'module': self.students['R18A'][0].state_dict()}}, coco)
            for init in (None, spec):
                with self.subTest(static_init=bool(init)):
                    model = copy.deepcopy(self.students['SQ1-R18'][0])
                    own = model.decoder.static_query.embed.weight.detach().clone()
                    self.assertFalse(torch.equal(own, static))
                    report = rtdetr_lib.load_coco_weights_from(coco, fresh_prefixes=fresh,
                                                               static_init=init)('rtdetr', model)
                    self.assertTrue(report['reinitialized_keys'])
                    self.assertTrue(all(k.startswith(fresh[0]) for k in report['reinitialized_keys']))
                    weight = model.decoder.static_query.embed.weight
                    if init is None:
                        self.assertNotIn('static_init', report)
                        self.assertTrue(torch.equal(weight, own))
                    else:
                        self.assertTrue(torch.equal(weight, static))
                        self.assertTrue(weight.requires_grad)
                        self.assertEqual(report['static_init']['keys'], ['decoder.static_query.embed.weight'])
                        self.assertEqual(report['static_init']['sha256'], spec['teacher_weights_sha256'])
                        self.assertTrue(torch.equal(copy.deepcopy(model).decoder.static_query.embed.weight, static))
        with self.assertRaises(SystemExit):  # not the pinned checkpoint
            rtdetr_lib.copy_static_queries(copy.deepcopy(self.students['SQ1-R18'][0]),
                                           {**spec, 'teacher_weights_sha256': '0' * 64})
        with self.assertRaises(ValueError):  # a student without static queries
            rtdetr_lib.copy_static_queries(copy.deepcopy(self.students['R18A'][0]), spec)


if __name__ == '__main__':
    unittest.main()
