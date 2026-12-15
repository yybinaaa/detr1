import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_midpoint as gm

try:
    import torch
except ImportError:
    torch = None


class KernelSplitTests(unittest.TestCase):
    def test_disjoint_plans_and_exact_keys(self):
        phases = [p for plans, _ in gm.PARTITION_PLANS for p in plans]
        self.assertEqual(len(phases), len(set(phases)))
        self.assertTrue(set(phases).isdisjoint(gm.PLANS))
        self.assertEqual(set(gm.KERNEL_SPLITS), {'p43', 'p44', 'p45'})
        for i in range(3):
            source, first, later = gm.KERNEL_SPLITS[f'p4{i+3}']
            self.assertEqual(source, f'p3{i}')
            for name, part, layers in [(first, 'first', (1,)), (later, 'later', (2, 3))]:
                self.assertEqual(gm.recipe(f'p4{i+3}', name), (source, name, 'crossover', part))
                meta = gm.provenance(part)
                self.assertEqual(meta['stq_keys'], [f'backbone.conv1.conv1_{j}.conv.weight' for j in layers])
                self.assertEqual(meta['shared_stem_buffers'], sorted(gm.STEM_BUFFERS))
                with self.assertRaises(ValueError):
                    gm.recipe(f'p4{i}', name)
            with self.assertRaises(ValueError):
                gm.recipe(f'p4{i+3}')
        self.assertEqual(set.union(*gm.KERNEL_PARAMETERS.values()), gm.STEM_PARAMETERS['conv'])

    def parents(self):
        def state(v):
            weights = {'decoder.bias': torch.tensor(v)}
            for k in gm.STEM_KEYS:
                if k.endswith('.num_batches_tracked'):
                    weights[k] = torch.tensor(7)
                elif '.running_' in k:
                    weights[k] = torch.tensor(1.)
                else:
                    weights[k] = torch.tensor(v)
            return weights
        return state(3.), state(1.)

    @unittest.skipIf(torch is None, 'requires PyTorch')
    def test_recombination_and_fixed_ft_background(self):
        stq, ft = self.parents()
        first = gm.combine(stq, ft, 'first')
        later = gm.combine(stq, ft, 'later')
        conv = gm.combine(stq, ft, 'conv')
        for k in ft:
            is_first = k == 'backbone.conv1.conv1_1.conv.weight'
            is_later = k in ('backbone.conv1.conv1_2.conv.weight', 'backbone.conv1.conv1_3.conv.weight')
            self.assertTrue(torch.equal(first[k], (stq if is_first else ft)[k]))
            self.assertTrue(torch.equal(later[k], (stq if is_later else ft)[k]))
            self.assertTrue(torch.equal(conv[k], (first if is_first else later)[k]))
            for model in (first, later):
                self.assertNotIn(model[k].data_ptr(), (stq[k].data_ptr(), ft[k].data_ptr()))

    @unittest.skipIf(torch is None, 'requires PyTorch')
    def test_reject_drift_and_duplicate_arms(self):
        for part in ('first', 'later'):
            for keys in gm.KERNEL_PARAMETERS.values():
                stq, ft = self.parents()
                for k in keys:
                    stq[k] = ft[k].clone()
                with self.assertRaisesRegex(ValueError, 'Identical partition'):
                    gm.combine(stq, ft, part)
            stq, ft = self.parents()
            stq['backbone.conv1.conv1_1.norm.running_var'].add_(1.)
            with self.assertRaisesRegex(ValueError, 'Different stem buffers'):
                gm.combine(stq, ft, part)
            stq, ft = self.parents()
            stq['backbone.conv1.conv1_2.conv.weight'] = torch.tensor(7)
            with self.assertRaisesRegex(ValueError, 'FP32 stem kernel'):
                gm.combine(stq, ft, part)


if __name__ == '__main__':
    unittest.main()
