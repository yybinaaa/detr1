"""The experiments along the V2 direction differ from their reference only where their entries say, and stop
early after 20 epochs: V3, V4, VC, VM and VH (the batch after V2), then V3G, V3A, V3D, V3K and V3W (on V3)."""
import json
import sys
import unittest
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import common  # noqa: E402

A6_NATIVE = common.REPO / 'benchmarks/weld_only/configs/rtdetr_native.yml'
CONFIGS = HERE / 'configs'
DESCRIPTIVE = {'id', 'title', 'role', 'base', 'change', 'native_config'}


def native(path):
    return yaml.safe_load(Path(path).read_text())


def pop(config, path):
    node = config
    for key in path[:-1]:
        node = node[key]
    return node.pop(path[-1])


class OnlyChange:
    def assert_only_change(self, reference, changed, path, values):
        """The two native configs are equal except for the value at path (a key list), which is values."""
        a, b = native(reference), native(changed)
        self.assertEqual((pop(a, path), pop(b, path)), values)
        self.assertEqual(a, b)


class DefinitionTests(OnlyChange, unittest.TestCase):
    def test_v3_and_v4_change_only_the_vfl_weight(self):
        weight = ['SetCriterion', 'weight_dict', 'loss_vfl']
        self.assert_only_change(A6_NATIVE, CONFIGS / 'rtdetr_native_vfl3.yml', weight, (1, 3))
        self.assert_only_change(A6_NATIVE, CONFIGS / 'rtdetr_native_vfl4.yml', weight, (1, 4))

    def test_vc_is_v2_with_a_larger_class_cost(self):
        self.assert_only_change(CONFIGS / 'rtdetr_native_vfl2.yml', CONFIGS / 'rtdetr_native_vfl2_cls4.yml',
                                ['SetCriterion', 'matcher', 'weight_dict', 'cost_class'], (2, 4))

    def test_vm_is_c1_with_mal_weight_2(self):
        self.assert_only_change(CONFIGS / 'rtdetr_native_mal.yml', CONFIGS / 'rtdetr_native_mal2.yml',
                                ['MALSetCriterion', 'weight_dict', 'loss_mal'], (1, 2))
        self.assertEqual(native(CONFIGS / 'rtdetr_native_mal2.yml')['criterion'], 'MALSetCriterion')

    def test_vh_is_h1_with_vfl_weight_2(self):
        self.assert_only_change(CONFIGS / 'rtdetr_native_1600.yml', CONFIGS / 'rtdetr_native_1600_vfl2.yml',
                                ['SetCriterion', 'weight_dict', 'loss_vfl'], (1, 2))

    def test_entries_differ_from_their_recipe_only_where_stated(self):
        for exp_id, recipe in (('V3', 'A6'), ('V4', 'A6'), ('VC', 'A6'), ('VM', 'A6'), ('VH', 'H1')):
            with self.subTest(exp_id):
                ref, e = common.experiment(recipe), common.experiment(exp_id)
                self.assertNotIn(exp_id, common.matrix()['experiments'])
                self.assertEqual(e['base'], 'A6')  # the ledger pairs every improvement with A6
                self.assertEqual({**{k: v for k, v in ref.items() if k not in DESCRIPTIVE}, 'early_stop_patience': 20},
                                 {k: v for k, v in e.items() if k not in DESCRIPTIVE})
                self.assertTrue(common.repo_path(e['native_config']).is_file())


class V3VariantTests(OnlyChange, unittest.TestCase):
    V3_NATIVE = CONFIGS / 'rtdetr_native_vfl3.yml'

    def test_native_configs_change_one_value_of_v3(self):
        criterion = ['SetCriterion']
        for name, path, values in (
                ('gamma15', criterion + ['gamma'], (2.0, 1.5)),
                ('alpha05', criterion + ['alpha'], (0.75, 0.5)),
                ('dn200', ['RTDETRTransformer', 'num_denoising'], (100, 200)),
                ('cls1', criterion + ['matcher', 'weight_dict', 'cost_class'], (2, 1))):
            with self.subTest(name):
                self.assert_only_change(self.V3_NATIVE, CONFIGS / f'rtdetr_native_vfl3_{name}.yml', path, values)

    def test_v3w_changes_only_the_weight_decay(self):
        a, b = (json.loads((CONFIGS / name).read_text()) for name in ('rtdetr_r50.json', 'rtdetr_r50_wd5e4.json'))
        self.assertEqual((a.pop('weight_decay'), b.pop('weight_decay')), (1e-4, 5e-4))
        self.assertEqual(a, b)

    def test_entries_are_v3_with_their_own_configs(self):
        v3 = common.experiment('V3')
        for exp_id, changed in (('V3G', {'native_config'}), ('V3A', {'native_config'}), ('V3D', {'native_config'}),
                                ('V3K', {'native_config'}), ('V3W', {'train_config'})):
            with self.subTest(exp_id):
                e = common.experiment(exp_id)
                self.assertNotIn(exp_id, common.matrix()['experiments'])
                self.assertEqual(e['base'], 'A6')
                keep = DESCRIPTIVE | {'train_config'}
                self.assertEqual({k: v for k, v in v3.items() if k not in keep},
                                 {k: v for k, v in e.items() if k not in keep})
                for key in ('native_config', 'train_config'):
                    self.assertEqual(e[key] != v3[key], key in changed, key)
                    self.assertTrue(common.repo_path(e[key]).is_file())



class V3KVariantTests(OnlyChange, unittest.TestCase):
    V3K_NATIVE = CONFIGS / 'rtdetr_native_vfl3_cls1.yml'

    def test_native_configs_change_one_value_of_v3k(self):
        criterion, transformer = ['SetCriterion'], ['RTDETRTransformer']
        matcher = criterion + ['matcher', 'weight_dict']
        for name, path, values in (
                ('cls05', matcher + ['cost_class'], (1, 0.5)),
                ('cls1_giou4', matcher + ['cost_giou'], (2, 4)),
                ('cls1_dn200', transformer + ['num_denoising'], (100, 200)),
                ('cls1_lgiou3', criterion + ['weight_dict', 'loss_giou'], (2, 3)),
                ('cls1_q200', transformer + ['num_queries'], (300, 200))):
            with self.subTest(name):
                self.assert_only_change(self.V3K_NATIVE, CONFIGS / f'rtdetr_native_vfl3_{name}.yml', path, values)

    def test_entries_are_v3k_with_their_own_native_config(self):
        v3k = common.experiment('V3K')
        for exp_id, name in (('KC5', 'cls05'), ('KG4', 'cls1_giou4'), ('KD2', 'cls1_dn200'),
                             ('KL3', 'cls1_lgiou3'), ('KQ2', 'cls1_q200')):
            with self.subTest(exp_id):
                e = common.experiment(exp_id)
                self.assertNotIn(exp_id, common.matrix()['experiments'])
                self.assertEqual(e['native_config'], f'rtdetr_vs_yolo26/configs/rtdetr_native_vfl3_{name}.yml')
                self.assertTrue(common.repo_path(e['native_config']).is_file())
                self.assertEqual({k: v for k, v in v3k.items() if k not in DESCRIPTIVE},
                                 {k: v for k, v in e.items() if k not in DESCRIPTIVE})


if __name__ == '__main__':
    unittest.main()
