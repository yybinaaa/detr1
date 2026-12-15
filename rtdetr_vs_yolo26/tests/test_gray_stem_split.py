import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_midpoint as gm

try:
    import torch
except ImportError:
    torch = None


class StemSplitTests(unittest.TestCase):
    def test_sources_and_provenance(self):
        self.assertEqual(set(gm.STEM_SPLITS), {'p40', 'p41', 'p42'})
        for phase, (source, conv, affine) in gm.STEM_SPLITS.items():
            self.assertEqual(source, 'p3' + phase[-1])
            for exp, part in [(conv, 'conv'), (affine, 'affine')]:
                self.assertEqual(gm.recipe(phase, exp), (source, exp, 'crossover', part))
                self.assertEqual(gm.provenance(part)['stq_partition'], part)
            with self.assertRaises(ValueError):
                gm.recipe(phase, gm.CROSSOVERS['p36'][1])
            with self.assertRaises(ValueError):
                gm.recipe(phase)
        conv = gm.provenance('conv')
        affine = gm.provenance('affine')
        self.assertEqual(len(conv['stq_keys']), 3)
        self.assertEqual(len(affine['stq_keys']), 6)
        self.assertEqual(conv['shared_stem_buffers'], affine['shared_stem_buffers'])
        self.assertEqual(len(conv['shared_stem_buffers']), 9)
        self.assertEqual(set(conv['stq_keys'] + affine['stq_keys'] + conv['shared_stem_buffers']), gm.STEM_KEYS)
        self.assertNotIn('stq_keys', gm.provenance('stem'))

    def parents(self):
        def state(value):
            result = {'encoder.weight': torch.tensor(value)}
            for name in gm.STEM_KEYS:
                if name.endswith('num_batches_tracked'):
                    result[name] = torch.tensor(10)
                elif '.running_' in name:
                    result[name] = torch.tensor(1.)
                else:
                    result[name] = torch.tensor(value)
            return result
        return state(3.), state(2.)

    @unittest.skipIf(torch is None, 'requires PyTorch')
    def test_exact_swaps_recover_xstem(self):
        stq, ft = self.parents()
        conv = gm.combine(stq, ft, 'conv')
        affine = gm.combine(stq, ft, 'affine')
        stem = gm.combine(stq, ft, 'stem')
        for name in stq:
            is_conv = name.endswith('.conv.weight')
            is_affine = name.endswith(('.norm.weight', '.norm.bias'))
            self.assertTrue(torch.equal(conv[name], (stq if is_conv else ft)[name]))
            self.assertTrue(torch.equal(affine[name], (stq if is_affine else ft)[name]))
            self.assertTrue(torch.equal(stem[name], (conv if is_conv else affine)[name]))
            for state in (conv, affine):
                self.assertNotIn(state[name].data_ptr(), (stq[name].data_ptr(), ft[name].data_ptr()))

    @unittest.skipIf(torch is None, 'requires PyTorch')
    def test_refuse_buffer_drift_and_degenerate_comparisons(self):
        for name in gm.STEM_BUFFERS:
            stq, ft = self.parents()
            stq[name].add_(1)
            for part in ('conv', 'affine'):
                with self.assertRaisesRegex(ValueError, 'Different stem buffers'):
                    gm.combine(stq, ft, part)
        for unchanged in gm.STEM_PARAMETERS.values():
            stq, ft = self.parents()
            for name in unchanged:
                stq[name] = ft[name].clone()
            for part in ('conv', 'affine'):
                with self.assertRaisesRegex(ValueError, 'Identical partition'):
                    gm.combine(stq, ft, part)


if __name__ == '__main__':
    unittest.main()
