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


class MidpointTests(unittest.TestCase):
    def test_pairs_and_plan(self):
        self.assertEqual(set(gm.PLANS), {'p33', 'p34', 'p35'})
        self.assertEqual({p[0] for p in gm.PLANS.values()}, set(gm.gs.PAIRS))
        self.assertEqual(len({p[1] for p in gm.PLANS.values()}), 3)
        for src, name in gm.PLANS.values():
            stq, ft, _ = gm.gs.PAIRS[src]
            self.assertEqual(gm.gs.MODELS[stq], gm.gs.MODELS[ft])
            self.assertNotIn(name, gm.gs.MODELS)

    def test_controls_are_read_only_and_midpoint_is_separate(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(gm.common, 'ROOT', Path(tmp)), \
                patch.object(gm.gs, 'prepare', return_value=({'onnx_sha256': 'graph'}, 'gate', None)), \
                patch.object(gm.gs, 'measure', return_value={}) as measure, \
                patch.object(gm.shutil, 'disk_usage') as usage:
            usage.return_value.free = 32 * 2**30
            row = dict(seed=42, checkpoint_sha256='middle', endpoints={
                e: dict(checkpoints={'3000': e}, original_engines={}) for e in gm.gs.PAIRS['p31'][:2]})
            result = gm.evaluate('p34', row, [1], {}, 'run')
            self.assertEqual(set(result), {'NEU-STQKDG18', 'NEU-FTKDG18', 'NEU-MIDKDG18'})
            self.assertEqual([a.args[5] for a in measure.call_args_list], ['report'] * 4 + ['run'] * 2)
            self.assertEqual([a.args[3] for a in measure.call_args_list], [3000] * 4 + ['midpoint'] * 2)
            self.assertEqual([a.args[4] for a in measure.call_args_list], ['fp16', 'int8'] * 3)
            measure.reset_mock()
            gm.evaluate('p34', row, [1], {}, 'report')
            self.assertEqual([a.args[5] for a in measure.call_args_list], ['report'] * 6)

    def test_midpoint_uses_strict_full_verification(self):
        with patch.object(gm.gs, 'ensure', side_effect=[True, True, False]) as ensure, \
                patch.object(gm.gs, 'failed_gate') as failed:
            self.assertIsNone(gm.gs.prepare(Path('mid'), 'e', 42, 'midpoint', 'ck', 'check', 180))
            failed.assert_not_called()
            first, second, third = [c.args for c in ensure.call_args_list]
            self.assertEqual(first[-3:], ('--batch-size', '1', '--strict-fp32'))
            self.assertEqual(second[-1], str(Path('mid/midpoint.pth')))
            self.assertEqual(third[-3:], ('--split', 'val', '--strict-fp32'))

    @unittest.skipIf(torch is None, 'requires PyTorch')
    def test_midpoint_and_shared_buffers(self):
        a = dict(w=torch.tensor([1., 2.]), n=torch.tensor(17))
        b = dict(w=torch.tensor([2., -2.]), n=torch.tensor(17))
        c = gm.midpoint(a, b)
        self.assertTrue(torch.equal(c['w'], torch.tensor([1.5, 0.])))
        self.assertTrue(torch.equal(c['w'], gm.midpoint(b, a)['w']))
        c['n'].zero_()
        self.assertEqual(a['n'].item(), 17)
        for wrong in ({}, dict(b, w=b['w'].double()), dict(b, w=torch.ones(1)),
                      dict(b, w=torch.tensor([1., float('nan')])), dict(b, n=torch.tensor(18))):
            with self.assertRaises(ValueError):
                gm.midpoint(a, wrong)

    @unittest.skipIf(torch is None, 'requires PyTorch')
    def test_midpoint_is_recomputed_and_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(gm.common, 'ROOT', Path(tmp)):
            root = Path(tmp)
            rows = {}
            for exp, val in [('a', 1.), ('b', 3.)]:
                path = root / 'runs' / (exp + '_s42') / 'step_003000.pth'
                path.parent.mkdir(parents=True)
                torch.save(dict(experiment=exp, seed=42, epoch=1, updates=3000, ema={'w': torch.tensor(val)}), path)
                rows[exp] = dict(checkpoints={'3000': gm.common.sha256(path)})
            dest = root / 'midpoint/M_s42/midpoint.pth'
            dest.parent.mkdir(parents=True)
            h = gm.weights('M', 42, rows, True)
            self.assertEqual(gm.weights('M', 42, rows, False), h)
            saved = torch.load(dest, map_location='cpu', weights_only=True)
            self.assertEqual(saved['ema']['w'].item(), 2.)
            saved['ema']['w'] += 1
            torch.save(saved, dest)
            before = gm.common.sha256(dest)
            with self.assertRaisesRegex(ValueError, 'wrong midpoint'):
                gm.weights('M', 42, rows, True)
            self.assertEqual(gm.common.sha256(dest), before)


if __name__ == '__main__':
    unittest.main()
