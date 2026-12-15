import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_midpoint as gm

try:
    import torch
except ImportError:
    torch = None


class MatchedNormTests(unittest.TestCase):
    def test_plans_and_frozen_projection(self):
        self.assertEqual(set(gm.MATCHED_SPLITS), {'p50', 'p51', 'p52'})
        for i in range(3):
            phase = f'p5{i}'
            source, dc, ac = gm.MATCHED_SPLITS[phase]
            self.assertEqual(source, f'p3{i}')
            for name, part in ((dc, 'matched_dc'), (ac, 'matched_ac')):
                self.assertEqual(gm.recipe(phase, name), (source, name, 'crossover', part))
                metadata = gm.provenance(part)
                match = metadata['projection'].pop('matching')
                self.assertEqual(match, dict(norm='L2', axes=[1, 2, 3], target='minimum',
                                             zero_norm='reject', max_abs_error=1e-6))
                original = gm.provenance(part.split('_')[1])
                self.assertNotIn('matching', original['projection'])
                self.assertEqual(metadata, dict(original, stq_partition=part))
                with self.assertRaises(ValueError):
                    gm.recipe(f'p4{i+6}', name)
            with self.assertRaises(ValueError):
                gm.recipe(phase)

    def parents(self, dc, ac):
        ft = {'decoder.bias': torch.tensor(1.)}
        stq = {'decoder.bias': torch.tensor(2.)}
        for key in gm.STEM_KEYS:
            if key in gm.STEM_PARAMETERS['conv']:
                ft[key] = torch.arange(36, dtype=torch.float32).reshape(2, 2, 3, 3) / 32
                stq[key] = ft[key] + dc + ac
            elif key in gm.STEM_BUFFERS:
                ft[key] = torch.tensor(7 if key.endswith('tracked') else 1.)
                stq[key] = ft[key].clone()
            else:
                ft[key], stq[key] = torch.tensor(1.), torch.tensor(2.)
        return stq, ft

    def setUp(self):
        if torch is not None:
            self.dc = torch.tensor([[.25, -.125], [.03125, .0625]]).view(2, 2, 1, 1).expand(2, 2, 3, 3)
            self.ac = torch.zeros_like(self.dc)
            self.ac[:, :, 0, 0] = torch.tensor([[.125, -.0625], [.25, .125]])
            self.ac[:, :, 1, 2] = -self.ac[:, :, 0, 0]

    @unittest.skipIf(torch is None, 'requires PyTorch')
    def test_filter_norm_and_direction_on_both_sides(self):
        stq, ft = self.parents(self.dc, self.ac)
        for part, source in (('matched_dc', self.dc), ('matched_ac', self.ac)):
            result = gm.combine(stq, ft, part)
            for key in ft:
                self.assertNotIn(result[key].data_ptr(), (stq[key].data_ptr(), ft[key].data_ptr()))
                if key not in gm.STEM_PARAMETERS['conv']:
                    self.assertTrue(torch.equal(result[key], ft[key]))
                    continue
                for i in (0, 1):
                    u, v = self.dc[i].double(), self.ac[i].double()
                    smaller = min(u.norm().item(), v.norm().item())
                    self.assertEqual(smaller, (v if i == 0 else u).norm().item())
                    expected = source[i].double() * (smaller / source[i].double().norm())
                    actual = result[key][i].double() - ft[key][i].double()
                    self.assertTrue(torch.allclose(actual, expected, rtol=0, atol=1e-7))
                    self.assertAlmostEqual(actual.norm().item(), smaller, places=6)

    @unittest.skipIf(torch is None, 'requires PyTorch')
    def test_reject_zero_component_and_duplicate_endpoint(self):
        for part in ('matched_dc', 'matched_ac'):
            for zero_mean in (True, False):
                dc, ac = self.dc.clone(), self.ac.clone()
                if zero_mean:
                    dc[0] = 0
                else:
                    ac[1] = 0
                with self.assertRaisesRegex(ValueError, 'Invalid component norm'):
                    gm.combine(*self.parents(dc, ac), part)
        for part, factor in (('matched_dc', 1/32), ('matched_ac', 32)):
            with self.assertRaisesRegex(ValueError, 'duplicates'):
                gm.combine(*self.parents(self.dc * factor, self.ac), part)

    @unittest.skipIf(torch is None, 'requires PyTorch')
    def test_reject_changed_buffer_and_nonfinite_input(self):
        for part in ('matched_dc', 'matched_ac'):
            stq, ft = self.parents(self.dc, self.ac)
            stq['backbone.conv1.conv1_2.norm.running_mean'].add_(1)
            with self.assertRaisesRegex(ValueError, 'Different stem buffers'):
                gm.combine(stq, ft, part)
            stq, ft = self.parents(self.dc, self.ac)
            stq['backbone.conv1.conv1_1.conv.weight'][0, 0, 0, 0] = float('inf')
            with self.assertRaisesRegex(ValueError, 'non-finite'):
                gm.combine(stq, ft, part)


if __name__ == '__main__':
    unittest.main()
