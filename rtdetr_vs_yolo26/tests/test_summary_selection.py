"""Frozen stage-2 recipes must not be reselected against single-seed alternatives."""
import contextlib
import copy
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
import summarize


def matrix_fixture():
    candidates = {'RT-DETR-R50': ['A1', 'A6'], 'RT-DETR-R18': ['A2'], 'YOLO26-n': ['A3'],
                  'YOLO26-l': ['A4', 'B1_l'], 'YOLO26-x': ['A5', 'B1_x']}
    experiments = {}
    for scale, keys in candidates.items():
        for key in keys:
            family = 'rtdetr' if scale.startswith('RT-') else 'yolo'
            experiments[key] = {'family': family, 'title': scale,
                                'epochs': 120 if family == 'rtdetr' else 200,
                                'augment': 'official' if key == 'A6' else ('light' if key.startswith('B1') else
                                                                          ('native' if family == 'rtdetr' else 'heavy')),
                                'resize': 'stretch'}
    return {'main_table': candidates, 'experiments': experiments, 'seeds': [42, 43, 44],
            'stages': {2: {'seeds': [43, 44]}}, 'output_root': 'outputs', 'controlled': []}


def row(values):
    stat = summarize.stat(list(values.values()))
    stat['seeds'] = sorted(values)
    return {'seeds': sorted(values), 'ap50_95': stat}


class SummarySelectionChecks(unittest.TestCase):
    def setUp(self):
        self.mx = matrix_fixture()
        self.frozen = {'RT-DETR-R50': 'A6', 'RT-DETR-R18': 'A2',
                       'YOLO26-l': 'A4', 'YOLO26-x': 'B1_x'}
        self.table = {key: row({42: 50.0}) for key in self.mx['experiments']}
        # A6 won seed 42, but later runs bring its mean below the single-seed A1.
        self.table['A6'] = row({42: 51.0, 43: 45.0, 44: 45.0})
        self.table['B1_x'] = row({42: 52.0})

    def test_frozen_recipe_survives_lower_multiseed_mean(self):
        self.assertEqual(summarize.choose_main(self.table, self.mx)['RT-DETR-R50']['experiment'], 'A1')
        chosen = summarize.choose_main(self.table, self.mx, self.frozen)
        self.assertEqual(chosen['RT-DETR-R50']['experiment'], 'A6')
        self.assertEqual(chosen['RT-DETR-R50']['selection_source'], 'frozen_stage2_seed42_last_EMA')

    def test_partial_seed_count_and_completion_are_explicit(self):
        self.table['A6'] = row({42: 51.0, 43: 45.0})
        pick = summarize.choose_main(self.table, self.mx, self.frozen)['RT-DETR-R50']
        self.assertEqual((pick['seeds'], pick['seed_count'], pick['expected_seeds']), ([42, 43], 2, [42, 43, 44]))
        self.assertFalse(pick['seed_complete'])

    def test_three_seed_selected_recipe_is_complete_and_n_is_reference(self):
        chosen = summarize.choose_main(self.table, self.mx, self.frozen)
        self.assertTrue(chosen['RT-DETR-R50']['seed_complete'])
        self.assertEqual(chosen['YOLO26-n']['seed_count'], 1)
        self.assertEqual(chosen['YOLO26-n']['expected_seeds'], [42])
        self.assertTrue(chosen['YOLO26-n']['seed_complete'])

    def test_missing_frozen_result_cannot_fall_back_to_rejected_recipe(self):
        del self.table['A6']
        with self.assertRaisesRegex(ValueError, 'no last-EMA result'):
            summarize.choose_main(self.table, self.mx, self.frozen)

    def test_invalid_frozen_recipe_or_reference_scale_is_rejected(self):
        for selection in ({'RT-DETR-R50': 'A5'}, {'YOLO26-n': 'A3'}):
            with self.assertRaisesRegex(ValueError, 'invalid frozen'):
                summarize.choose_main(self.table, self.mx, selection)

    def queue_file(self, root, state):
        path = root / 'reports/rtdetr_vs_yolo26/queue_status.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state))
        return path

    def state(self):
        return {'identity': {'experiments': self.mx['experiments'], 'main_table': self.mx['main_table']},
                'selected_stage2': self.frozen}

    def test_queue_selection_is_loaded_after_selection_only(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(common, 'ROOT', Path(directory)):
            self.assertEqual(summarize.frozen_stage2_selection(self.mx), {})
            self.queue_file(Path(directory), {'selected_stage2': {}})
            self.assertEqual(summarize.frozen_stage2_selection(self.mx), {})
            self.queue_file(Path(directory), self.state())
            self.assertEqual(summarize.frozen_stage2_selection(self.mx), self.frozen)

    def test_saved_selection_cannot_change_matrix_or_scope(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(common, 'ROOT', Path(directory)):
            bad = copy.deepcopy(self.state())
            bad['identity']['experiments']['A6']['epochs'] = 200
            self.queue_file(Path(directory), bad)
            with self.assertRaisesRegex(ValueError, 'different experiment matrix'):
                summarize.frozen_stage2_selection(self.mx)
            bad = self.state()
            bad['selected_stage2'] = {'RT-DETR-R50': 'A6'}
            self.queue_file(Path(directory), bad)
            with self.assertRaisesRegex(ValueError, 'exactly the four'):
                summarize.frozen_stage2_selection(self.mx)

    def test_export_uses_frozen_recipe_and_reports_partial_n(self):
        runs = {}
        values = {key: {42: .50} for key in self.mx['experiments']}
        values['A6'] = {42: .51, 43: .45}
        for key, seeds in values.items():
            for seed, ap in seeds.items():
                metrics = {name: ap for name in summarize.METRIC_KEYS}
                report = {**metrics, 'per_class': {name: {**metrics, 'val_boxes': 1} for name in common.CLASSES},
                          'worst_class': 'weld'}
                runs[(key, seed)] = {'last': report, 'best': None, 'epochs_planned': self.mx['experiments'][key]['epochs'],
                                     'convergence': {'status': 'incomplete', 'epochs': 0}}
        with tempfile.TemporaryDirectory() as directory:
            root, out = Path(directory), Path(directory) / 'summary'
            self.queue_file(root, self.state())
            with patch.object(common, 'ROOT', root), patch.object(common, 'matrix', lambda: self.mx), \
                    patch.object(summarize, 'collect', lambda mx: runs), \
                    patch.object(summarize, 'plots', lambda *args: []), \
                    patch.object(sys, 'argv', ['summarize.py', '--output', str(out)]), \
                    contextlib.redirect_stdout(io.StringIO()):
                summarize.main()
            saved = json.loads((out / 'summary.json').read_text())
            pick = saved['main_table_choice']['RT-DETR-R50']
            self.assertEqual((pick['experiment'], pick['seed_count']), ('A6', 2))
            with (out / 'main_table.csv').open(newline='', encoding='utf-8') as handle:
                r50 = next(item for item in csv.DictReader(handle) if item['model'] == 'RT-DETR-R50')
            self.assertEqual((r50['seeds'], r50['seed_count']), ('42,43', '2'))
            markdown = (out / 'summary.md').read_text(encoding='utf-8')
            self.assertIn('RT-DETR-R50 (n=2)', markdown)
            self.assertIn('不会因新增种子的均值降低而换回单种子方案', markdown)


if __name__ == '__main__':
    unittest.main()
