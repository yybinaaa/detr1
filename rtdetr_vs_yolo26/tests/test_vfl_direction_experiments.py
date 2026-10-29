"""V3, V4, VC, VM and VH (the batch after V2) differ from their reference only where their entries say, and
stop early after 20 epochs."""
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


class DefinitionTests(unittest.TestCase):
    def assert_only_change(self, reference, changed, path, values):
        """The two native configs are equal except for the value at path (a key list), which is values."""
        a, b = native(reference), native(changed)
        self.assertEqual((pop(a, path), pop(b, path)), values)
        self.assertEqual(a, b)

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


if __name__ == '__main__':
    unittest.main()
