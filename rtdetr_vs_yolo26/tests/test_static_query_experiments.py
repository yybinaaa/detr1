"""SQ1-SQ5 differ from A6 only in the decoder's query content (static_query.py), and stop early after 20 epochs."""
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
        for exp_id in MODES:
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

    def test_coco_loading_leaves_only_the_static_queries_fresh(self):
        torch = self.torch
        try:
            import rtdetr_lib
        except Exception as error:  # the trainer's imports are not available here
            self.skipTest(f'rtdetr_lib: {error}')
        for exp_id in MODES:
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
        for exp_id in MODES:
            cfg = rtdetr_lib.make_config(common.experiment(exp_id), 42)
            self.assertEqual((cfg['early_stop_patience'], cfg['comparison']['experiment']), (20, exp_id))


if __name__ == '__main__':
    unittest.main()
