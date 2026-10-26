"""The A6 improvement ledger points at archived files, its verdict rules hold, and the committed board is current."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('improvement_board', REPO / 'scripts/improvement_board.py')
board = importlib.util.module_from_spec(spec)
spec.loader.exec_module(board)
LEDGER = REPO / 'results/improvements/ledger.yaml'
RULES = {'seeds': [42], 'confirm_seeds': 3, 'confirm_k': 2, 'single_promote': 0.3, 'single_drop': 0.3}
OLD_RULES = {**RULES, 'single_promote': 0.8}


class LedgerTests(unittest.TestCase):
    def test_every_run_file_is_archived(self):
        ledger = yaml.safe_load(LEDGER.read_text())
        self.assertIn(ledger['baseline'], [e['id'] for e in ledger['entries']])
        for e in ledger['entries']:
            self.assertTrue((REPO / e['report']).is_file(), e['report'])
            for seed, run in e['runs'].items():
                for key in ('best', 'last', 'curve'):
                    if run.get(key):
                        self.assertTrue((REPO / run[key]).is_file(), f"{e['id']} seed {seed} {key}: {run[key]}")

    def test_verdict_rules(self):
        v = board.verdict
        self.assertEqual(v(0.60, 3, 0.56, RULES), '有效提升')
        self.assertEqual(v(0.50, 3, 0.56, RULES), '无提升')
        self.assertEqual(v(-0.60, 3, 0.56, RULES), '变差')
        self.assertEqual(v(0.30, 1, 0.56, RULES), '有效提升')
        self.assertEqual(v(0.29, 1, 0.56, RULES), '无提升')
        self.assertEqual(v(0.25, 2, 0.56, RULES), '无提升')
        self.assertEqual(v(-0.29, 1, 0.56, RULES), '无提升')
        self.assertEqual(v(-0.30, 1, 0.56, RULES), '变差')
        # with a gap between the two lines the band in between stays pending
        self.assertEqual(v(0.69, 1, 0.56, OLD_RULES), '待定')
        self.assertEqual(v(0.80, 1, 0.56, OLD_RULES), '有效提升')
        self.assertEqual(v(-0.50, 1, 0.56, OLD_RULES), '无提升')

    def test_differences_are_paired_by_seed(self):
        data = board.build(yaml.safe_load(LEDGER.read_text()))
        base = next(e for e in data['entries'] if e['id'] == data['baseline'])
        for e in data['entries']:
            for s, d in e['seed_diffs'].items():
                self.assertAlmostEqual(d, e['runs'][s]['best']['ap'] - base['runs'][s]['best']['ap'])

    def test_committed_board_is_current(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, files = board.generate(LEDGER, tmp)
            for name in files:
                committed = LEDGER.parent / name
                self.assertTrue(committed.is_file(), f'{name} missing: run python3 scripts/improvement_board.py')
                self.assertEqual(committed.read_text(), (Path(tmp) / name).read_text(),
                                 f'{name} is stale: run python3 scripts/improvement_board.py')


if __name__ == '__main__':
    unittest.main()
