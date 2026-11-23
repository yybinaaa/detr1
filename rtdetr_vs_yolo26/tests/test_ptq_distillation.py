import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import ptq_distillation as contrast


class DistillationContrastTests(unittest.TestCase):
    def write_table(self, path, rows):
        with path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    def rows(self):
        items = []
        for seed in contrast.SEEDS:
            for model, fp16, int8 in [('R18A', 30, 29), ('KDG18', 36, 32)]:
                for backend, score in zip(contrast.BACKENDS, [fp16, int8]):
                    items.append({'run': f'{model}_s{seed}', 'backend': backend, 'RC': '0',
                                  'status': 'passed', 'FP32 gate': 'passed',
                                  **{k: score for k in contrast.METRICS.values()}})
        return items

    def test_paired_sign_seed_and_units(self):
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / 'table.csv'
            rows = self.rows()
            next(r for r in rows if r['run'] == 'KDG18_s43' and r['backend'] == 'TRT INT8')['overlap%'] = 35
            self.write_table(path, rows[::-1])
            m = contrast.compare(path)['metrics']
            self.assertEqual(m['ap50_95']['mean']['interaction_pp'], -3)
            self.assertEqual(m['ap50_95']['mean']['kdg18_minus_r18a_int8_pp'], 3)
            self.assertEqual(m['overlap']['by_seed']['43']['interaction_pp'], 0)
            self.assertEqual(m['overlap']['mean']['interaction_pp'], -2)

    def test_rejects_incomplete_duplicate_failed_and_nonfinite(self):
        rows = self.rows()
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / 'table.csv'
            for bad in (rows[:-1], rows + rows[:1], [{**rows[0], 'RC': '1'}, *rows[1:]],
                        [{**rows[0], 'AP50:95%': 'nan'}, *rows[1:]]):
                self.write_table(p, bad)
                with self.assertRaises(ValueError):
                    contrast.compare(p)
