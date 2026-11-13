"""SQ1-SQ10 differ from A6 only in the decoder's static queries (static_query.py), and stop early after 20 epochs."""
import copy
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import common  # noqa: E402

A6_NATIVE = common.REPO / 'benchmarks/weld_only/configs/rtdetr_native.yml'
DESCRIPTIVE = {'id', 'title', 'role', 'base', 'change', 'native_config'}
MODES = {'SQ1': 'replace', 'SQ2': 'add', 'SQ3': 'concat_linear', 'SQ4': 'concat_gate', 'SQ5': 'cross_attn_gate'}
STATIC_KEYS = {'num_static_queries': 300, 'static_attn_heads': 8}
# Follow-ups: (base entry, options added to the base's StaticQueryTransformer block, or to A6 for SQ6)
FOLLOWUPS = {'SQ4Z': ('SQ4', {'static_layer_scale': 0.0}),
             'SQ5Z': ('SQ5', {'static_layer_scale': 0.0}),
             'SQ6': ('A6', {'static_fusion': 'none', **STATIC_KEYS, 'num_global_tokens': 16}),
             'SQ7': ('SQ6', {'global_image_token': True}),
             'SQ8': ('SQ1', {'train_content_group': True}),
             'SQ9': ('SQ1', {'class_content': True}),
             'SQ10': ('SQ1', {'layer_rank_content': True})}
ABLATIONS = {
    'SQ9-A025': {'class_content_alpha': 0.25, 'class_content_gate': 'none', 'class_content_target': 'decoder_input'},
    'SQ9-A050': {'class_content_alpha': 0.5, 'class_content_gate': 'none', 'class_content_target': 'decoder_input'},
    'SQ9-Gate': {'class_content_alpha': 0.5, 'class_content_gate': 'max_confidence', 'class_content_target': 'decoder_input'},
    'SQ9-ClsOnly': {'class_content_alpha': 1.0, 'class_content_gate': 'none', 'class_content_target': 'classification_head'},
}
FOLLOWUPS.update({name: ('SQ9', options) for name, options in ABLATIONS.items()})
# #127: the prior's class embedding of its own (one more tensor, so not among the parameter-identical ABLATIONS)
OWN_EMBED = {'class_content_alpha': 1.0, 'class_content_gate': 'none', 'class_content_target': 'decoder_input',
             'class_content_embed': 'own'}
FOLLOWUPS['SQ9-OwnE'] = ('SQ9', OWN_EMBED)
ALL = [*MODES, *FOLLOWUPS]
OPTION_DEFAULTS = {'static_layer_scale': None, 'num_global_tokens': 0, 'global_image_token': False,
                   'train_content_group': False, 'class_content': False, 'layer_rank_content': False,
                   'class_content_alpha': 1.0, 'class_content_gate': 'none',
                   'class_content_target': 'decoder_input', 'class_content_embed': 'denoising'}
# decoder.static_query.* tensors per entry; SQ1-SQ5 must keep exactly the modules they were trained with in #112
STATIC_TENSORS = {
    'SQ1': {'embed.weight'}, 'SQ2': {'embed.weight'},
    'SQ3': {'embed.weight', 'proj.weight', 'proj.bias'},
    'SQ4': {'embed.weight', 'gate.weight', 'gate.bias'},
    'SQ5': {'embed.weight', 'gate.weight', 'gate.bias', 'attn.in_proj_weight', 'attn.in_proj_bias',
            'attn.out_proj.weight', 'attn.out_proj.bias'},
}
STATIC_TENSORS.update(SQ4Z=STATIC_TENSORS['SQ4'] | {'gamma'}, SQ5Z=STATIC_TENSORS['SQ5'] | {'gamma'},
                      SQ6={'tokens'}, SQ7={'tokens', 'image_proj.weight', 'image_proj.bias'},
                      SQ8={'embed.weight'}, SQ9={'embed.weight'}, SQ10={'embed.weight', 'rank_embed'})

STATIC_TENSORS.update({name: {'embed.weight'} for name in ABLATIONS})
STATIC_TENSORS['SQ9-OwnE'] = {'embed.weight', 'class_embed'}


def native(path):
    return yaml.safe_load(common.repo_path(path).read_text())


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
    def test_native_configs_change_only_the_decoder_content(self):
        a6 = native(A6_NATIVE)
        for exp_id, mode in MODES.items():
            with self.subTest(exp_id):
                sq = native(common.experiment(exp_id)['native_config'])
                self.assertEqual(sq['RTDETR'].pop('decoder'), 'StaticQueryTransformer')
                block = sq.pop('StaticQueryTransformer')
                self.assertEqual(block.pop('static_fusion'), mode)
                self.assertEqual({k: block.pop(k) for k in STATIC_KEYS}, STATIC_KEYS)
                self.assertFalse(block.get('learnt_init_query', False))
                self.assertEqual(block, a6['RTDETRTransformer'])
                self.assertEqual({k: v for k, v in a6.items() if k != 'RTDETRTransformer'},
                                 {**sq, 'RTDETR': {**sq['RTDETR'], 'decoder': 'RTDETRTransformer'}})

    def test_entries_differ_from_a6_only_where_stated(self):
        a6 = common.experiment('A6')
        for exp_id, mode in MODES.items():
            with self.subTest(exp_id):
                e = common.experiment(exp_id)
                self.assertNotIn(exp_id, common.matrix()['experiments'])
                self.assertEqual(e['base'], 'A6')
                self.assertEqual(e['native_config'], f'rtdetr_vs_yolo26/configs/rtdetr_native_sq_{mode}.yml')
                self.assertEqual({**{k: v for k, v in a6.items() if k not in DESCRIPTIVE}, 'early_stop_patience': 20},
                                 {k: v for k, v in e.items() if k not in DESCRIPTIVE})

    def test_followups_add_one_option_to_their_base(self):
        for exp_id, (base, added) in FOLLOWUPS.items():
            with self.subTest(exp_id):
                e = common.experiment(exp_id)
                self.assertEqual(e['base'], base)
                cfg, ref = native(e['native_config']), native(common.experiment(base)['native_config'])
                if base == 'A6':
                    ref['RTDETR']['decoder'] = 'StaticQueryTransformer'
                    ref['StaticQueryTransformer'] = ref.pop('RTDETRTransformer')
                block = cfg['StaticQueryTransformer']
                self.assertEqual({k: block.pop(k) for k in added}, added)
                self.assertEqual(cfg, ref)

    def test_sq1_v3k_is_sq1_with_v3k_losses(self):
        """#125 direction B: SQ1's network and V3K's loss recipe (VFL weight 3, class cost 1), nothing else."""
        e = common.experiment('SQ1-V3K')
        self.assertEqual(e['base'], 'SQ1')
        self.assertNotIn('SQ1-V3K', common.matrix()['experiments'])
        cfg, a6 = native(e['native_config']), native(A6_NATIVE)
        sq1, v3k = (native(common.experiment(x)['native_config']) for x in ('SQ1', 'V3K'))
        self.assertEqual((v3k['SetCriterion']['weight_dict']['loss_vfl'], v3k['SetCriterion']['matcher']['weight_dict']
                          ['cost_class']), (3, 1))
        self.assertEqual(cfg['SetCriterion'], v3k['SetCriterion'])
        self.assertEqual(sq1['SetCriterion'], a6['SetCriterion'])
        rest = lambda c: {k: v for k, v in c.items() if k != 'SetCriterion'}  # noqa: E731
        self.assertEqual(rest(cfg), rest(sq1))
        self.assertEqual(rest(v3k), rest(a6))
        a6_entry = common.experiment('A6')
        self.assertEqual({**{k: v for k, v in a6_entry.items() if k not in DESCRIPTIVE}, 'early_stop_patience': 20},
                         {k: v for k, v in e.items() if k not in DESCRIPTIVE})

    def test_followup_entries_differ_from_a6_only_where_stated(self):
        a6 = common.experiment('A6')
        for exp_id in FOLLOWUPS:
            with self.subTest(exp_id):
                e = common.experiment(exp_id)
                self.assertNotIn(exp_id, common.matrix()['experiments'])
                self.assertEqual({**{k: v for k, v in a6.items() if k not in DESCRIPTIVE}, 'early_stop_patience': 20},
                                 {k: v for k, v in e.items() if k not in DESCRIPTIVE})


@unittest.skipUnless(rtdetr_available(), 'needs torch and rtdetr_pytorch')
class SmallModelTests(unittest.TestCase):
    """A6 and SQ1-SQ5 from the real configs at 160x160 on the CPU, sharing A6's weights."""
    SIZE = 160

    @classmethod
    def setUpClass(cls):
        import torch
        from src.core import YAMLConfig
        import static_query
        cls.torch, cls.static_query = torch, static_query
        cls.tmp = tempfile.TemporaryDirectory()
        torch.manual_seed(0)
        a6 = YAMLConfig(str(cls.small_config(A6_NATIVE, 'A6')))
        cls.a6, cls.criterion = a6.model.eval(), a6.criterion
        # Non-zero last box layers, as in a trained model, so boxes depend on the content.
        for head in [*cls.a6.decoder.dec_bbox_head, cls.a6.decoder.enc_bbox_head]:
            torch.nn.init.normal_(head.layers[-1].weight, std=0.05)
        cls.models = {}
        for exp_id in ALL:
            torch.manual_seed(1)
            model = YAMLConfig(str(cls.small_config(common.experiment(exp_id)['native_config'], exp_id))).model
            missing, unexpected = model.load_state_dict(cls.a6.state_dict(), strict=False)
            assert not unexpected and missing and all(k.startswith('decoder.static_query.') for k in missing), missing
            cls.models[exp_id] = model.eval()
        torch.manual_seed(2)
        cls.images = torch.rand(2, 3, cls.SIZE, cls.SIZE)
        cls.targets = [{'labels': torch.tensor([0, 3]), 'boxes': torch.tensor([[0.3, 0.4, 0.2, 0.1], [0.7, 0.6, 0.05, 0.05]])},
                       {'labels': torch.tensor([1]), 'boxes': torch.tensor([[0.5, 0.5, 0.4, 0.3]])}]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def small_config(cls, native_config, name):
        cfg = native(native_config)
        for block in ('HybridEncoder', 'RTDETRTransformer', 'StaticQueryTransformer'):
            if block in cfg:
                cfg[block]['eval_spatial_size'] = [cls.SIZE, cls.SIZE]
        if 'StaticQueryTransformer' in cfg:
            # rtdetr_pytorch merges every config into one shared registry, so an option left out here would keep
            # the value of the config built before it in this process; training builds one config per process.
            for key, value in OPTION_DEFAULTS.items():
                cfg['StaticQueryTransformer'].setdefault(key, value)
        path = Path(cls.tmp.name) / f'{name}.yml'
        path.write_text(yaml.safe_dump(cfg))
        return path

    def outputs(self, model):
        with self.torch.no_grad():
            return model.eval()(self.images)

    def test_decoder_is_the_static_query_transformer_with_the_configured_mode(self):
        for exp_id, mode in MODES.items():
            with self.subTest(exp_id):
                dec = self.models[exp_id].decoder
                self.assertIsInstance(dec, self.static_query.StaticQueryTransformer)
                self.assertEqual(dec.static_query.mode, mode)
                self.assertEqual(dec.static_query.embed.weight.shape, (300, 256))
                self.assertEqual(self.outputs(self.models[exp_id])['pred_logits'].shape, (2, 300, 6))

    def test_concat_linear_starts_as_a6(self):
        got, want = self.outputs(self.models['SQ3']), self.outputs(self.a6)
        for key in ('pred_logits', 'pred_boxes'):
            self.assertTrue(self.torch.allclose(got[key], want[key], atol=1e-5), key)

    def test_other_modes_change_the_content(self):
        want = self.outputs(self.a6)['pred_logits']
        for exp_id in ('SQ1', 'SQ2', 'SQ4', 'SQ5'):
            with self.subTest(exp_id):
                self.assertFalse(self.torch.allclose(self.outputs(self.models[exp_id])['pred_logits'], want, atol=1e-4))

    def test_replace_is_the_upstream_learnt_init_query(self):
        from src.core import YAMLConfig
        cfg = native(A6_NATIVE)
        cfg['RTDETRTransformer']['learnt_init_query'] = True
        path = Path(self.tmp.name) / 'A6_learnt.yml'
        cfg['RTDETRTransformer']['eval_spatial_size'] = cfg['HybridEncoder']['eval_spatial_size'] = [self.SIZE] * 2
        path.write_text(yaml.safe_dump(cfg))
        upstream = YAMLConfig(str(path)).model
        state = dict(self.a6.state_dict())
        state['decoder.tgt_embed.weight'] = self.models['SQ1'].decoder.static_query.embed.weight.detach().clone()
        upstream.load_state_dict(state, strict=True)
        got, want = self.outputs(self.models['SQ1']), self.outputs(upstream)
        for key in ('pred_logits', 'pred_boxes'):
            self.assertTrue(self.torch.allclose(got[key], want[key], atol=1e-5), key)

    def test_training_step_reaches_the_static_queries_but_not_the_encoder_content(self):
        torch = self.torch
        for exp_id in MODES:
            with self.subTest(exp_id):
                model = copy.deepcopy(self.models[exp_id]).train()
                out = model(self.images, self.targets)
                self.assertIn('dn_meta', out)
                self.assertEqual(out['pred_logits'].shape[1], 300)
                losses = self.criterion(out, self.targets)
                loss = sum(v for k, v in losses.items() if k in self.criterion.weight_dict)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                grads = {k: p.grad for k, p in model.decoder.static_query.named_parameters()}
                self.assertTrue(any(g is not None and g.abs().sum() > 0 for g in grads.values()), exp_id)
                # Only the decoder's final outputs: the selected content stays detached, so enc_output gets nothing.
                model.zero_grad(set_to_none=True)
                out = model(self.images, self.targets)
                (out['pred_logits'].sum() + out['pred_boxes'].sum()).backward()
                self.assertIsNone(model.decoder.enc_output[0].weight.grad)

    def test_rank_paired_modes_need_one_static_entry_per_query(self):
        Fusion = self.static_query.StaticQueryFusion
        for mode in ('replace', 'add', 'concat_linear', 'concat_gate'):
            with self.subTest(mode), self.assertRaises(ValueError):
                Fusion(mode, 100, 256, 300)
        bank = Fusion('cross_attn_gate', 100, 256, 300)
        self.assertEqual(bank(self.torch.rand(2, 300, 256)).shape, (2, 300, 256))
        with self.assertRaises(ValueError):
            Fusion('mean', 300, 256, 300)
        with self.assertRaises(ValueError):
            self.static_query.StaticQueryTransformer(num_classes=6, learnt_init_query=True)

    def test_static_query_tensors_per_entry(self):
        for exp_id in ALL:
            with self.subTest(exp_id):
                keys = {k for k, _ in self.models[exp_id].decoder.static_query.named_parameters()}
                self.assertEqual(keys, STATIC_TENSORS[exp_id])

    def test_layer_scale_entries_start_as_a6(self):
        want = self.outputs(self.a6)
        for exp_id in ('SQ4Z', 'SQ5Z'):
            with self.subTest(exp_id):
                got = self.outputs(self.models[exp_id])
                for key in ('pred_logits', 'pred_boxes'):
                    self.assertTrue(self.torch.allclose(got[key], want[key], atol=1e-5), key)

    def test_global_tokens_join_every_self_attention(self):
        torch = self.torch
        GlobalLayer = self.static_query.GlobalTokenDecoderLayer
        for exp_id in ('SQ6', 'SQ7'):
            with self.subTest(exp_id):
                model = self.models[exp_id]
                self.assertTrue(all(type(layer) is GlobalLayer for layer in model.decoder.decoder.layers))
                self.assertEqual(model.decoder.static_query.tokens.shape, (16, 256))
                out = self.outputs(model)
                self.assertEqual(out['pred_logits'].shape, (2, 300, 6))  # tokens output no boxes
                self.assertFalse(torch.allclose(out['pred_logits'], self.outputs(self.a6)['pred_logits'], atol=1e-4))
                self.assertTrue(all(layer.global_kv is None for layer in model.decoder.decoder.layers))
                seen = []
                hooks = [layer.self_attn.register_forward_hook(lambda m, i, o: seen.append(i[1].shape[1]))
                         for layer in model.decoder.decoder.layers]
                try:
                    self.outputs(model)
                finally:
                    for h in hooks:
                        h.remove()
                self.assertEqual(seen, [300 + 16 + (exp_id == 'SQ7')] * 6)
        for exp_id in MODES:
            self.assertFalse(any(isinstance(layer, GlobalLayer) for layer in self.models[exp_id].decoder.decoder.layers))

    def test_global_token_training_step_with_denoising(self):
        torch = self.torch
        for exp_id in ('SQ6', 'SQ7'):
            with self.subTest(exp_id):
                model = copy.deepcopy(self.models[exp_id]).train()
                out = model(self.images, self.targets)
                self.assertIn('dn_meta', out)
                losses = self.criterion(out, self.targets)
                loss = sum(v for k, v in losses.items() if k in self.criterion.weight_dict)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                sq = model.decoder.static_query
                self.assertGreater(float(sq.tokens.grad.abs().sum()), 0)
                if exp_id == 'SQ7':
                    self.assertGreater(float(sq.image_proj.weight.grad.abs().sum()), 0)
                self.assertTrue(all(layer.global_kv is None for layer in model.decoder.decoder.layers))

    def test_copies_use_their_own_tokens(self):
        """The EMA is a deep copy: it must read its own tokens, not the training model's."""
        torch = self.torch
        model = self.models['SQ6']
        before = self.outputs(model)['pred_logits']
        ema = copy.deepcopy(model)
        with torch.no_grad():
            ema.decoder.static_query.tokens.mul_(3.0)
        self.assertFalse(torch.allclose(self.outputs(ema)['pred_logits'], before, atol=1e-4))
        self.assertTrue(torch.equal(self.outputs(model)['pred_logits'], before))

    def test_option_checks(self):
        Fusion = self.static_query.StaticQueryFusion
        with self.assertRaises(ValueError):
            Fusion('replace', 300, 256, 300, layer_scale=0.0)
        with self.assertRaises(ValueError):
            Fusion('concat_linear', 300, 256, 300, layer_scale=0.0)
        with self.assertRaises(ValueError):
            Fusion('none', 300, 256, 300, image_token=True)
        self.assertIsNone(Fusion('add', 300, 256, 300).global_tokens(self.torch.rand(2, 10, 256)))

    # ---- SQ8-SQ10, built on SQ1 ----

    def share_sq1(self, exp_id):
        """A copy of the entry's model with SQ1's static bank, so the two differ only in the entry's option."""
        model = copy.deepcopy(self.models[exp_id])
        with self.torch.no_grad():
            model.decoder.static_query.embed.weight.copy_(self.models['SQ1'].decoder.static_query.embed.weight)
        return model

    def test_content_group_is_training_only(self):
        torch = self.torch
        model = self.share_sq1('SQ8')
        self.assertEqual(set(model.state_dict()), set(self.models['SQ1'].state_dict()))
        got, want = self.outputs(model), self.outputs(self.models['SQ1'])
        for key in ('pred_logits', 'pred_boxes'):
            self.assertTrue(torch.equal(got[key], want[key]), key)

    def test_content_group_training_outputs_and_losses(self):
        torch = self.torch
        model = self.share_sq1('SQ8').train()
        sq1 = copy.deepcopy(self.models['SQ1']).train()
        torch.manual_seed(5)
        out = model(self.images, self.targets)
        torch.manual_seed(5)
        ref = sq1(self.images, self.targets)
        self.assertEqual(out['pred_logits'].shape, (2, 300, 6))
        self.assertEqual((len(ref['aux_outputs']), len(out['aux_outputs'])), (6, 12))  # 5 layers + encoder, + 6
        self.assertEqual(len(out['dn_aux_outputs']), 6)
        # The static group and the denoising queries do not see the content group: same outputs as SQ1.
        for key in ('pred_logits', 'pred_boxes'):
            self.assertTrue(torch.allclose(out[key], ref[key], atol=1e-5), key)
            for a, b in zip(out['aux_outputs'][:6], ref['aux_outputs']):
                self.assertTrue(torch.allclose(a[key], b[key], atol=1e-5), key)
            for a, b in zip(out['dn_aux_outputs'], ref['dn_aux_outputs']):
                self.assertTrue(torch.allclose(a[key], b[key], atol=1e-5), key)
        # The content group is A6's queries: with A6's weights and the same denoising noise its last layer is
        # A6's training output (A6's matching queries do not see the denoising ones either).
        a6 = copy.deepcopy(self.a6).train()
        torch.manual_seed(5)
        a6_out = a6(self.images, self.targets)
        for key in ('pred_logits', 'pred_boxes'):
            self.assertTrue(torch.allclose(out['aux_outputs'][-1][key], a6_out[key], atol=1e-5), key)
        losses = self.criterion(out, self.targets)
        names = {k for k in losses if k.startswith('loss_vfl')}
        self.assertEqual(names, {'loss_vfl', *(f'loss_vfl_aux_{i}' for i in range(12)),
                                 *(f'loss_vfl_dn_{i}' for i in range(6))})
        loss = sum(v for k, v in losses.items() if k in self.criterion.weight_dict)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(float(model.decoder.static_query.embed.weight.grad.abs().sum()), 0)

    def test_content_group_without_targets_or_denoising(self):
        torch = self.torch
        model = self.share_sq1('SQ8').train()
        empty = [{'labels': torch.zeros(0, dtype=torch.int64), 'boxes': torch.zeros(0, 4)} for _ in range(2)]
        out = model(self.images, empty)
        self.assertNotIn('dn_meta', out)
        self.assertEqual((out['pred_logits'].shape, len(out['aux_outputs'])), ((2, 300, 6), 12))
        self.assertTrue(all(torch.isfinite(v) for v in self.criterion(out, empty).values()))

    def test_content_group_gradient_reaches_the_shared_decoder(self):
        """Only the content group's losses: the decoder gets a gradient, the static bank does not."""
        model = self.share_sq1('SQ8').train()
        out = model(self.images, self.targets)
        sum(o['pred_logits'].sum() + o['pred_boxes'].sum() for o in out['aux_outputs'][6:]).backward()
        self.assertGreater(float(model.decoder.decoder.layers[0].linear1.weight.grad.abs().sum()), 0)
        grad = model.decoder.static_query.embed.weight.grad
        self.assertTrue(grad is None or float(grad.abs().sum()) == 0)

    def test_class_content_adds_the_score_weighted_class_embedding(self):
        torch = self.torch
        model, sq1 = self.share_sq1('SQ9'), self.models['SQ1']
        self.assertEqual(set(model.state_dict()), set(sq1.state_dict()))
        self.assertFalse(torch.allclose(self.outputs(model)['pred_logits'], self.outputs(sq1)['pred_logits'], atol=1e-4))
        dec = model.decoder
        with torch.no_grad():
            feats = model.encoder(model.backbone(self.images))
            memory, shapes, _ = dec._get_encoder_input(feats)
            content, d, ref, enc_boxes, enc_logits = dec._selected_content(memory, shapes)
            want = dec.static_query.embed.weight[None] + enc_logits.sigmoid() @ dec.denoising_class_embed.weight[:6]
        self.assertEqual(dec.denoising_class_embed.weight.shape, (7, 256))
        self.assertTrue(torch.allclose(content, want, atol=1e-6))
        # A zero class embedding gives SQ1 back.
        with torch.no_grad():
            dec.denoising_class_embed.weight.zero_()
        got, ref_out = self.outputs(model), self.outputs(sq1)
        self.assertTrue(torch.allclose(got['pred_logits'], ref_out['pred_logits'], atol=1e-5))

    def test_class_content_scores_are_detached(self):
        model = self.share_sq1('SQ9').train()
        out = model(self.images, self.targets)
        (out['pred_logits'].sum() + out['pred_boxes'].sum()).backward()
        self.assertIsNone(model.decoder.enc_score_head.weight.grad)
        self.assertGreater(float(model.decoder.denoising_class_embed.weight.grad[:6].abs().sum()), 0)

    def test_layer_rank_content_starts_as_sq1_and_follows_the_rank(self):
        torch = self.torch
        model, sq1 = self.share_sq1('SQ10'), self.models['SQ1']
        layers = model.decoder.decoder.layers
        Rank = self.static_query.RankContentDecoderLayer
        self.assertEqual([type(layer) is Rank for layer in layers], [False] + [True] * 5)
        self.assertEqual(model.decoder.static_query.rank_embed.shape, (5, 300, 256))
        got, want = self.outputs(model), self.outputs(sq1)
        for key in ('pred_logits', 'pred_boxes'):
            self.assertTrue(torch.equal(got[key], want[key]), key)
        self.assertTrue(all(layer.rank_inject is None for layer in layers[1:]))
        # Entry r of rank_embed[l] goes to the query with the r-th highest score under layer l's head.
        dec = model.decoder
        tgt = torch.randn(2, 4 + 300, 256)
        with torch.no_grad():
            dec.static_query.rank_embed[2] = torch.arange(300.0)[:, None].expand(300, 256)
            out = dec._add_rank_content(2, 4, tgt)
            scores = dec.dec_score_head[2](tgt[:, 4:]).max(-1).values
        self.assertTrue(torch.equal(out[:, :4], tgt[:, :4]))  # denoising queries untouched
        added = (out[:, 4:] - tgt[:, 4:])[..., 0].round().long()
        self.assertTrue(torch.equal(added.argsort(1), scores.argsort(1, descending=True)))
        self.assertFalse(torch.allclose(self.outputs(model)['pred_logits'], want['pred_logits'], atol=1e-4))

    def test_layer_rank_content_training_step(self):
        torch = self.torch
        model = self.share_sq1('SQ10').train()
        out = model(self.images, self.targets)
        self.assertIn('dn_meta', out)
        losses = self.criterion(out, self.targets)
        loss = sum(v for k, v in losses.items() if k in self.criterion.weight_dict)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        grad = model.decoder.static_query.rank_embed.grad
        self.assertTrue(all(float(grad[i].abs().sum()) > 0 for i in range(5)))
        self.assertTrue(all(layer.rank_inject is None for layer in model.decoder.decoder.layers[1:]))

    def test_sq1_based_option_checks(self):
        Transformer = self.static_query.StaticQueryTransformer
        with self.assertRaises(ValueError):
            Transformer(num_classes=6, static_fusion='none', train_content_group=True)
        with self.assertRaises(ValueError):
            Transformer(num_classes=6, static_fusion='replace', train_content_group=True, layer_rank_content=True)
        with self.assertRaises(ValueError):
            Transformer(num_classes=6, static_fusion='replace', class_content=True, num_denoising=0)

    def test_coco_loading_leaves_only_the_static_queries_fresh(self):
        torch = self.torch
        try:
            import rtdetr_lib
        except Exception as error:  # the trainer's imports are not available here
            self.skipTest(f'rtdetr_lib: {error}')
        for exp_id in ALL:
            self.assertEqual(rtdetr_lib.native_fresh_prefixes(common.experiment(exp_id)), ('decoder.static_query.',))
        self.assertEqual(rtdetr_lib.native_fresh_prefixes(common.experiment('A6')), ())
        self.assertEqual(self.static_query.FRESH_PREFIX, 'decoder.static_query.')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'coco.pth'
            torch.save({'model': self.a6.state_dict()}, path)
            for exp_id in ('SQ3', 'SQ5'):
                model = copy.deepcopy(self.models[exp_id])
                report = rtdetr_lib.load_coco_weights_from(
                    path, fresh_prefixes=rtdetr_lib.native_fresh_prefixes(common.experiment(exp_id)))('rtdetr', model)
                self.assertTrue(report['reinitialized_keys'])
                self.assertTrue(all(k.startswith('decoder.static_query.') for k in report['reinitialized_keys']))
                with self.assertRaises(AssertionError):
                    rtdetr_lib.load_coco_weights_from(path)('rtdetr', copy.deepcopy(model))

    def test_make_config_accepts_the_static_query_block(self):
        try:
            import rtdetr_lib
        except Exception as error:
            self.skipTest(f'rtdetr_lib: {error}')
        for exp_id in ALL:
            cfg = rtdetr_lib.make_config(common.experiment(exp_id), 42)
            self.assertEqual((cfg['early_stop_patience'], cfg['comparison']['experiment']), (20, exp_id))

    def test_ablation_formula_and_parameter_identity(self):
        torch = self.torch
        ref_keys = set(self.models['SQ9'].state_dict())
        for name, options in ABLATIONS.items():
            model = self.share_sq1(name)
            self.assertEqual(set(model.state_dict()), ref_keys)
            self.assertEqual(sum(p.numel() for p in model.parameters()),
                             sum(p.numel() for p in self.models['SQ9'].parameters()))
            dec = model.decoder
            with torch.no_grad():
                feats = model.encoder(model.backbone(self.images))
                memory, shapes, _ = dec._get_encoder_input(feats)
                content, _, _, _, logits = dec._selected_content(memory, shapes)
                p = logits.sigmoid()
                e = p @ dec.denoising_class_embed.weight[:6]
                prior = options['class_content_alpha'] * e
                if options['class_content_gate'] == 'max_confidence':
                    prior = prior * p.max(-1, keepdim=True).values
                static = dec.static_query.embed.weight[None].expand(2, -1, -1)
                if options['class_content_target'] == 'classification_head':
                    self.assertTrue(torch.equal(content, static))
                    self.assertTrue(torch.allclose(dec._class_prior, prior, atol=1e-6))
                else:
                    self.assertTrue(torch.allclose(content, static + prior, atol=1e-6))
                dec._class_prior = None

    def test_ablation_zero_recovers_sq1_and_default_recovers_sq9(self):
        torch = self.torch
        ref = self.outputs(self.models['SQ1'])
        for name in ABLATIONS:
            model = self.share_sq1(name)
            model.decoder.class_content_alpha = 0.0
            out = self.outputs(model)
            for key in ('pred_boxes', 'pred_logits'):
                self.assertTrue(torch.equal(out[key], ref[key]), (name, key))
        model = self.share_sq1('SQ9-A025')
        model.decoder.class_content_alpha = 1.0
        expected = self.outputs(self.share_sq1('SQ9'))
        for key, value in self.outputs(model).items():
            self.assertTrue(torch.equal(value, expected[key]), key)

    def test_class_only_isolates_raw_boxes_and_preserves_dn_and_encoder_aux(self):
        torch = self.torch
        model = self.share_sq1('SQ9-ClsOnly')
        baseline = copy.deepcopy(self.models['SQ1'])
        for training in (False, True):
            for empty in (False, True):
                model.train(training)
                baseline.train(training)
                targets = self.targets if not empty else [
                    {'labels': torch.zeros(0, dtype=torch.int64), 'boxes': torch.zeros(0, 4)} for _ in range(2)]
                torch.manual_seed(42)
                out = model(self.images, targets)
                torch.manual_seed(42)
                ref = baseline(self.images, targets)
                self.assertTrue(torch.equal(out['pred_boxes'], ref['pred_boxes']))
                self.assertFalse(torch.allclose(out['pred_logits'], ref['pred_logits']))
                if training:
                    for got, want in zip(out['aux_outputs'], ref['aux_outputs']):
                        self.assertTrue(torch.equal(got['pred_boxes'], want['pred_boxes']))
                    self.assertTrue(torch.equal(out['aux_outputs'][-1]['pred_logits'],
                                                ref['aux_outputs'][-1]['pred_logits']))
                    for got, want in zip(out.get('dn_aux_outputs', []), ref.get('dn_aux_outputs', [])):
                        for key in ('pred_boxes', 'pred_logits'):
                            self.assertTrue(torch.equal(got[key], want[key]))
                self.assertIsNone(model.decoder._class_prior)
                self.assertTrue(all(h.prior is None for h in model.decoder.dec_score_head))
        model.eval()
        model.decoder.decoder.eval_idx = 2
        baseline.eval()
        baseline.decoder.decoder.eval_idx = 2
        out, ref = self.outputs(model), self.outputs(baseline)
        self.assertTrue(torch.equal(out['pred_boxes'], ref['pred_boxes']))
        self.assertFalse(torch.allclose(out['pred_logits'], ref['pred_logits']))

    def test_ablation_gradients_and_class_only_exception_cleanup(self):
        torch = self.torch
        for name in ABLATIONS:
            model = self.share_sq1(name).train()
            out = model(self.images, self.targets)
            out['pred_logits'].sum().backward()
            dec = model.decoder
            self.assertIsNone(dec.enc_score_head.weight.grad)
            self.assertGreater(float(dec.denoising_class_embed.weight.grad[:6].abs().sum()), 0)
            self.assertGreater(float(dec.static_query.embed.weight.grad.abs().sum()), 0)
        model = self.share_sq1('SQ9-ClsOnly')
        def fail(*args):
            raise RuntimeError('injected test error')
        handle = model.decoder.dec_score_head[0].register_forward_hook(fail)
        try:
            with self.assertRaisesRegex(RuntimeError, 'injected test error'):
                model.train()(self.images, self.targets)
        finally:
            handle.remove()
        self.assertIsNone(model.decoder._class_prior)
        self.assertTrue(all(h.prior is None for h in model.decoder.dec_score_head))
        before = self.outputs(model)
        ema = copy.deepcopy(model)
        ema.load_state_dict(model.state_dict(), strict=True)
        for key, value in self.outputs(ema).items():
            self.assertTrue(torch.equal(value, before[key]))
        with torch.no_grad():
            ema.decoder.denoising_class_embed.weight[:6].mul_(2)
        changed = self.outputs(ema)
        self.assertTrue(torch.equal(changed['pred_boxes'], before['pred_boxes']))
        self.assertFalse(torch.allclose(changed['pred_logits'], before['pred_logits']))
        self.assertTrue(torch.equal(self.outputs(model)['pred_logits'], before['pred_logits']))

    def test_ablation_initialization_rng_and_validation(self):
        torch = self.torch
        Transformer = self.static_query.StaticQueryTransformer
        for options in ABLATIONS.values():
            torch.manual_seed(71)
            a = Transformer(num_classes=6, static_fusion='replace', class_content=True)
            rng = torch.get_rng_state()
            torch.manual_seed(71)
            b = Transformer(num_classes=6, static_fusion='replace', class_content=True, **options)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            for key, value in a.state_dict().items():
                self.assertTrue(torch.equal(value, b.state_dict()[key]), key)
        for options in ({'class_content_alpha': float('nan')}, {'class_content_alpha': -1},
                        {'class_content_gate': 'bad'}, {'class_content_target': 'bad'},
                        {'class_content_alpha': .5, 'class_content': False},
                        {'class_content_target': 'classification_head', 'train_content_group': True}):
            with self.assertRaises(ValueError):
                Transformer(num_classes=6, **{'static_fusion': 'replace', 'class_content': True, **options})


    # ---- SQ9-OwnE (#127) ----

    def test_own_class_embed_is_the_prior_embedding(self):
        torch = self.torch
        sq = self.static_query
        model = self.share_sq1('SQ9-OwnE')
        dec = model.decoder
        own = dec.static_query.class_embed
        self.assertEqual(tuple(own.shape), (6, 256))
        self.assertIs(dec.class_embedding(), own)
        want = torch.randn(6, 256, generator=torch.Generator().manual_seed(sq.OWN_CLASS_EMBED_SEED))
        self.assertTrue(torch.equal(own.detach(), want))
        self.assertEqual(set(model.state_dict()) - set(self.models['SQ9'].state_dict()),
                         {'decoder.static_query.class_embed'})
        with torch.no_grad():
            feats = model.encoder(model.backbone(self.images))
            memory, shapes, _ = dec._get_encoder_input(feats)
            content, _, _, _, logits = dec._selected_content(memory, shapes)
            static = dec.static_query.embed.weight[None].expand(2, -1, -1)
            self.assertTrue(torch.allclose(content, static + logits.sigmoid() @ own, atol=1e-6))
        # the denoising embedding no longer reaches the matching queries: eval outputs do not depend on it
        before = self.outputs(model)
        with torch.no_grad():
            dec.denoising_class_embed.weight.mul_(3.0)
        after = self.outputs(model)
        for key in ('pred_logits', 'pred_boxes'):
            self.assertTrue(torch.equal(before[key], after[key]), key)
        # and with SQ9's embedding copied in, SQ9-OwnE computes SQ9
        sq9 = self.share_sq1('SQ9')
        with torch.no_grad():
            own.copy_(sq9.decoder.denoising_class_embed.weight[:6])
        got, ref = self.outputs(model), self.outputs(sq9)
        for key in ('pred_logits', 'pred_boxes'):
            self.assertTrue(torch.allclose(got[key], ref[key], atol=1e-6), key)

    def test_own_class_embed_training_step(self):
        torch = self.torch
        model = self.share_sq1('SQ9-OwnE').train()
        out = model(self.images, self.targets)
        self.assertIn('dn_meta', out)
        losses = self.criterion(out, self.targets)
        # every loss, as the trainer sums them for RT-DETR (benchmarks/weld_only/train.py, training_loss), so the
        # denoising losses are in
        loss = sum(losses.values())
        self.assertTrue(any('_dn_' in k for k in losses))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        dec = model.decoder
        self.assertGreater(float(dec.static_query.class_embed.grad.abs().sum()), 0)
        self.assertGreater(float(dec.denoising_class_embed.weight.grad[:6].abs().sum()), 0)  # denoising queries
        model.zero_grad(set_to_none=True)
        out = model.eval()(self.images)
        (out['pred_logits'].sum() + out['pred_boxes'].sum()).backward()
        self.assertIsNone(dec.enc_score_head.weight.grad)  # the scores are detached
        self.assertIsNone(dec.denoising_class_embed.weight.grad)
        self.assertGreater(float(dec.static_query.class_embed.grad.abs().sum()), 0)

    def test_own_class_embed_initialisation_and_validation(self):
        torch = self.torch
        Transformer = self.static_query.StaticQueryTransformer
        torch.manual_seed(71)
        a = Transformer(num_classes=6, static_fusion='replace', class_content=True)
        rng = torch.get_rng_state()
        torch.manual_seed(71)
        b = Transformer(num_classes=6, static_fusion='replace', class_content=True, class_content_embed='own')
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        sa, sb = a.state_dict(), b.state_dict()
        self.assertEqual(set(sb) - set(sa), {'static_query.class_embed'})
        for key, value in sa.items():
            self.assertTrue(torch.equal(value, sb[key]), key)
        for options in ({'class_content_embed': 'shared'},
                        {'class_content_embed': 'own', 'class_content': False},
                        {'class_content_embed': 'own', 'train_content_group': True},
                        {'class_content_embed': 'own', 'static_fusion': 'add'}):
            with self.subTest(**options), self.assertRaises(ValueError):
                Transformer(num_classes=6, **{'static_fusion': 'replace', 'class_content': True, **options})


if __name__ == '__main__':
    unittest.main()
