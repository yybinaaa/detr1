import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_midpoint as gm

try:
    import torch
except ImportError:
    torch = None


class SpatialSplitTests(unittest.TestCase):
    def test_plans_and_provenance(self):
        self.assertEqual(set(gm.SPATIAL_SPLITS), {'p46', 'p47', 'p48'})
        for i in range(3):
            phase = f'p4{i+6}'
            source, dc, ac = gm.SPATIAL_SPLITS[phase]
            self.assertEqual(source, f'p3{i}')
            for exp, part, component in ((dc, 'dc', 'mean'), (ac, 'ac', 'zero_mean_residual')):
                self.assertEqual(gm.recipe(phase, exp), (source, exp, 'crossover', part))
                meta = gm.provenance(part)
                self.assertNotIn('stq_keys', meta)
                self.assertEqual(meta['projected_keys'], sorted(gm.STEM_PARAMETERS['conv']))
                self.assertEqual(meta['shared_stem_buffers'], sorted(gm.STEM_BUFFERS))
                self.assertEqual(meta['projection']['component'], component)
                self.assertEqual(meta['projection']['delta'], 'STQ-FT')
                with self.assertRaises(ValueError):
                    gm.recipe(f'p4{i+3}', exp)
            with self.assertRaises(ValueError):
                gm.recipe(phase)

    def parents(self):
        ft = {'decoder.bias': torch.tensor(1.)}
        stq = {'decoder.bias': torch.tensor(2.)}
        for key in gm.STEM_KEYS:
            if key in gm.STEM_PARAMETERS['conv']:
                ft[key] = torch.arange(54, dtype=torch.float32).reshape(2, 3, 3, 3) / 8
                stq[key] = ft[key] + self.mean + self.residual
            elif key in gm.STEM_BUFFERS:
                ft[key] = torch.tensor(7 if key.endswith('tracked') else 1.)
                stq[key] = ft[key].clone()
            else:
                ft[key], stq[key] = torch.tensor(1.), torch.tensor(3.)
        return stq, ft

    def setUp(self):
        if torch is not None:
            self.mean = torch.arange(-3., 3.).reshape(2, 3, 1, 1) / 4
            self.residual = torch.arange(-4., 5.).reshape(3, 3) / 16

    @unittest.skipIf(torch is None, 'requires PyTorch')
    def test_per_channel_projection_and_ft_background(self):
        stq, ft = self.parents()
        dc, ac = (gm.combine(stq, ft, part) for part in ('dc', 'ac'))
        for k in ft:
            projected = k in gm.STEM_PARAMETERS['conv']
            for model, update in ((dc, self.mean), (ac, self.residual)):
                self.assertTrue(torch.equal(model[k], ft[k] + update if projected else ft[k]))
                self.assertEqual(model[k].dtype, ft[k].dtype)
                self.assertNotIn(model[k].data_ptr(), (stq[k].data_ptr(), ft[k].data_ptr()))
            if projected:
                self.assertTrue(torch.equal(dc[k] + ac[k] - ft[k], stq[k]))

    @unittest.skipIf(torch is None, 'requires PyTorch')
    def test_project_in_double_before_rounding(self):
        stq, ft = self.parents()
        k = 'backbone.conv1.conv1_1.conv.weight'
        stq[k][0, 0, 0, 0] = 0.137
        delta = stq[k].double() - ft[k].double()
        mean = delta.sum((-2, -1), keepdim=True) / 9
        for part, update in (('dc', mean), ('ac', delta - mean)):
            actual = gm.combine(stq, ft, part)[k]
            self.assertTrue(torch.equal(actual, (ft[k].double() + update).float()))

    @unittest.skipIf(torch is None, 'requires PyTorch')
    def test_reject_invalid_or_degenerate_kernels(self):
        k = 'backbone.conv1.conv1_2.conv.weight'
        for part in ('dc', 'ac'):
            for update in (self.mean, self.residual):
                stq, ft = self.parents()
                stq[k] = ft[k] + update
                with self.assertRaisesRegex(ValueError, 'Degenerate'):
                    gm.combine(stq, ft, part)
            stq, ft = self.parents()
            stq[k], ft[k] = (v[k][:, :, :2, :] for v in (stq, ft))
            with self.assertRaisesRegex(ValueError, '3x3'):
                gm.combine(stq, ft, part)
            stq, ft = self.parents()
            stq[k] = stq[k].half()
            with self.assertRaisesRegex(ValueError, 'FP32'):
                gm.combine(stq, ft, part)
            stq, ft = self.parents()
            stq[k].fill_(float('nan'))
            with self.assertRaisesRegex(ValueError, 'non-finite'):
                gm.combine(stq, ft, part)
            stq, ft = self.parents()
            stq['backbone.conv1.conv1_1.norm.running_mean'].add_(1)
            with self.assertRaisesRegex(ValueError, 'Different stem buffers'):
                gm.combine(stq, ft, part)
            stq, ft = self.parents()
            del stq[k], ft[k]
            with self.assertRaisesRegex(ValueError, 'stem layout'):
                gm.combine(stq, ft, part)


if __name__ == '__main__':
    unittest.main()
