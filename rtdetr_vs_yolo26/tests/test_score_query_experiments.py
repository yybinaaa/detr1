"""V2 and Q5 differ from A6 only in the VFL weight and the query count, and stop early after 20 epochs."""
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


class DefinitionTests(unittest.TestCase):
    def test_v2_changes_only_the_vfl_weight(self):
        a6, v2 = native(A6_NATIVE), native(CONFIGS / 'rtdetr_native_vfl2.yml')
        self.assertEqual((a6['SetCriterion']['weight_dict'].pop('loss_vfl'), v2['SetCriterion']['weight_dict'].pop('loss_vfl')), (1, 2))
        self.assertEqual(a6, v2)

    def test_q5_changes_only_the_query_count(self):
        a6, q5 = native(A6_NATIVE), native(CONFIGS / 'rtdetr_native_q500.yml')
        self.assertEqual((a6['RTDETRTransformer'].pop('num_queries'), q5['RTDETRTransformer'].pop('num_queries')), (300, 500))
        self.assertEqual(q5['RTDETRPostProcessor']['num_top_queries'], 300)  # the evaluation cap
        self.assertFalse(q5['RTDETRTransformer'].get('learnt_init_query', False))  # COCO weights load unchanged
        self.assertEqual(a6, q5)

    def test_entries_differ_from_a6_only_where_stated(self):
        a6 = common.experiment('A6')
        for exp_id in ('V2', 'Q5'):
            with self.subTest(exp_id):
                e = common.experiment(exp_id)
                self.assertNotIn(exp_id, common.matrix()['experiments'])
                self.assertEqual(e['base'], 'A6')
                self.assertEqual({**{k: v for k, v in a6.items() if k not in DESCRIPTIVE}, 'early_stop_patience': 20},
                                 {k: v for k, v in e.items() if k not in DESCRIPTIVE})
                self.assertTrue(common.repo_path(e['native_config']).is_file())


if __name__ == '__main__':
    unittest.main()
