import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_midpoint as gm

try:
    import torch
except ImportError:
    torch = None


class CrossoverTests(unittest.TestCase):
    def test_plans(self):
        self.assertEqual(set(gm.CROSSOVERS), {'p36', 'p37', 'p38'})
        self.assertEqual(len(gm.STEM_KEYS), 18)
        self.assertEqual(gm.provenance(None), {'stq_fraction': .5})
        for phase, (source, stem, rest) in gm.CROSSOVERS.items():
            self.assertEqual(gm.recipe(phase, stem), (source, stem, 'crossover', 'stem'))
            self.assertEqual(gm.recipe(phase, rest), (source, rest, 'crossover', 'rest'))
            with self.assertRaises(ValueError):
                gm.recipe(phase)
            with self.assertRaises(ValueError):
                gm.recipe(phase, gm.gs.PAIRS[source][0])
            self.assertNotIn('stq_fraction', gm.provenance('stem'))
        with self.assertRaises(ValueError):
            gm.recipe('p33', 'NEUC050-XSTEM18A')

    def test_strict_validation_on_the_correct_weight(self):
        with patch.object(gm.gs, 'ensure', side_effect=[True, True, False]) as ensure:
            self.assertIsNone(gm.gs.prepare(Path('run'), 'ft', 42, 'crossover', 'h', 'check', 180))
            first, second, third = [c.args for c in ensure.call_args_list]
            self.assertEqual(first[-3:], ('--batch-size', '1', '--strict-fp32'))
            self.assertEqual(second[-1], str(Path('run/crossover.pth')))
            self.assertEqual(third[-3:], ('--split', 'val', '--strict-fp32'))

    def test_reversed_parents_rejected_before_load(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(gm.common, 'ROOT', Path(tmp)), \
                patch.dict(sys.modules, {'torch': object()}):
            (Path(tmp) / 'crossover/unit_s42').mkdir(parents=True)
            parents = {x: {'training': {'scope': x}} for x in ['none', 'stem']}
            with self.assertRaisesRegex(ValueError, 'parent order'):
                gm.weights('unit', 42, parents, True, 'stem')

    @unittest.skipIf(torch is None, 'requires PyTorch')
    def test_swaps_are_reciprocal_and_keep_buffers(self):
        def state(v):
            return {k: torch.tensor(42 if k.endswith('.num_batches_tracked') else v)
                    for k in gm.STEM_KEYS | {'backbone.res_layers.0.weight', 'decoder.norm.running_mean'}}
        a, b = state(5.), state(1.)
        x, y = gm.combine(a, b, 'stem'), gm.combine(a, b, 'rest')
        for k in a:
            expected = (a, b) if k.startswith('backbone.conv1.') else (b, a)
            for result, source in zip((x, y), expected):
                self.assertTrue(torch.equal(result[k], source[k]))
                self.assertNotEqual(result[k].data_ptr(), source[k].data_ptr())
        with self.assertRaisesRegex(ValueError, 'Identical partition'):
            gm.combine(x, b, 'stem')
        with self.assertRaisesRegex(ValueError, 'Unexpected stem layout'):
            gm.combine(dict(a, **{'backbone.conv1.bad': torch.tensor(1.)}),
                       dict(b, **{'backbone.conv1.bad': torch.tensor(1.)}), 'rest')
        bad = state(1.)
        bad['backbone.conv1.conv1_1.norm.num_batches_tracked'].zero_()
        with self.assertRaisesRegex(ValueError, 'integer buffers'):
            gm.combine(a, bad, 'stem')


if __name__ == '__main__':
    unittest.main()
