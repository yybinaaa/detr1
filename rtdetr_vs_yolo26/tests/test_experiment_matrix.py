import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import common
import experiment_matrix as matrix


class MatrixTest(unittest.TestCase):
    def test_full_snapshot_and_order(self):
        original = (HERE / 'experiments.yaml').read_text(encoding='utf-8')
        self.assertEqual(matrix.compose(), original)
        old = yaml.safe_load(original)
        self.assertEqual(common.matrix(), old)
        self.assertEqual(list(common.entries()), [k for group in matrix.GROUPS for k in old[group]])

    def test_cache_never_shares_mutations(self):
        first = common.matrix()
        first['experiments']['A1']['epochs'] = -1
        first['seeds'].clear()
        again = common.matrix()
        self.assertGreater(again['experiments']['A1']['epochs'], 0)
        self.assertTrue(again['seeds'])

    def test_duplicates_fail_before_training(self):
        for text in ('experiments: {X: {}, X: {}}', 'experiments: {X: {a: 1, a: 2}}',
                     'experiments: {X: {}}\npublic: {X: {}}'):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, 'Duplicate'):
                matrix._parse(text)

    def test_anchors_and_stale_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parts = root / 'experiments'
            parts.mkdir()
            (parts / '02.yaml').write_text('  child: {<<: *base, seed: 2}')
            (parts / '01.yaml').write_text('experiments:\n  base: &base {seed: 1, size: 8}')
            out = root / 'experiments.yaml'
            out.write_text('experiments: {}')
            with self.assertRaisesRegex(ValueError, '--write'):
                matrix.load(root)
            with patch.object(matrix, 'HERE', root), patch.object(sys, 'argv', ['matrix', '--write']):
                # Exercise the CLI with an isolated destination.
                matrix.main()
            self.assertEqual(matrix.load(root)['experiments']['child'], {'seed': 2, 'size': 8})
            (parts / '02.yaml').write_text('  child: {<<: *base, seed: 3}')
            with self.assertRaisesRegex(ValueError, '--write'):
                matrix.load(root)


if __name__ == '__main__':
    unittest.main()
