"""feature_focus.py statistics on hand-made maps (no model, no data)."""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import torch
except ImportError:  # the statistics need torch; the server environment has it
    torch = None

if torch is not None:
    import feature_focus as ff

CLASSES = ['overlap', 'porosity', 'slag', 'spatter', 'undercut', 'weld']


@unittest.skipIf(torch is None, 'torch is not installed')
class MaskTests(unittest.TestCase):
    def test_cells_overlapping_a_box(self):
        boxes = torch.tensor([[0.5, 0.5, 0.1, 0.1], [0.025, 0.025, 0.01, 0.01]])  # 2 x 2 cells; one inside cell (0, 0)
        masks = ff.cell_masks(boxes, torch.tensor([1, 3]), 20, 20, len(CLASSES))
        self.assertEqual(masks.shape, (6, 20, 20))
        self.assertEqual(int(masks[1].sum()), 4)
        self.assertTrue(masks[1, 9:11, 9:11].all())
        self.assertEqual(int(masks[3].sum()), 1)
        self.assertTrue(masks[3, 0, 0])
        self.assertEqual(int(masks[[0, 2, 4, 5]].sum()), 0)

    def test_no_boxes(self):
        masks = ff.cell_masks(torch.zeros(0, 4), torch.zeros(0, dtype=torch.int64), 8, 8, len(CLASSES))
        self.assertFalse(masks.any())


@unittest.skipIf(torch is None, 'torch is not installed')
class StatTests(unittest.TestCase):
    def maps(self, h=10, w=10, c=4):
        torch.manual_seed(0)
        return torch.randn(c, h, w) * 0.1

    def test_one_outlier_cell_takes_the_attention(self):
        t = self.maps()
        t[:, 0, 3] = 50.0  # a massive activation on the top border
        boxes = torch.tensor([[0.35, 0.05, 0.1, 0.1]])  # covers cell (0, 3)
        masks = ff.cell_masks(boxes, torch.tensor([1]), 10, 10, len(CLASSES))
        st = ff.teacher_stats(t, masks)
        self.assertGreater(st['fgd_top_cell'], 0.999)
        self.assertEqual(st['top_cell'], (0, 3))
        self.assertTrue(st['top_on_border'])
        self.assertTrue(st['top_in_box'])
        self.assertGreater(st['act_max_over_median'], 100)
        self.assertGreater(st['cwd_top1pct_mass'], 0.999)  # 1% of 100 cells is the outlier cell itself
        self.assertGreater(st['cwd_class_mass'][1], 0.999)
        self.assertAlmostEqual(st['class_area'][1], 0.01)
        self.assertIsNone(st['cwd_class_mass'][0])
        self.assertIsNone(st['class_area'][0])

    def test_flat_map_spreads_evenly(self):
        t = torch.zeros(4, 10, 10)
        boxes = torch.tensor([[0.5, 0.5, 0.2, 0.2]])
        masks = ff.cell_masks(boxes, torch.tensor([2]), 10, 10, len(CLASSES))
        st = ff.teacher_stats(t, masks)
        self.assertAlmostEqual(st['fgd_top_cell'], 0.01, places=6)
        self.assertAlmostEqual(st['cwd_top1pct_mass'], 0.01, places=6)
        self.assertAlmostEqual(st['cwd_class_mass'][2] / st['class_area'][2], 1.0, places=5)

    def test_standardize_matches_pkd_norm_for_one_image(self):
        try:
            import distill
        except Exception as exc:  # distill needs the RT-DETR sources on the server
            self.skipTest(f'distill not importable: {exc}')
        f = torch.randn(1, 4, 6, 5) * 7 + 3
        torch.testing.assert_close(ff.standardize(f[0]), distill.pkd_norm(f)[0])

    def test_pair_shares(self):
        t = self.maps()
        t[:, 4, 4] = 50.0
        masks = ff.cell_masks(torch.tensor([[0.15, 0.15, 0.1, 0.1]]), torch.tensor([1]), 10, 10, len(CLASSES))
        same = ff.pair_stats(t.clone(), t, masks)
        self.assertIsNone(same['pkd'])
        self.assertIsNone(same['cwd'])
        s = t.clone()
        s[:, 4, 4] = -50.0  # the student gets only the teacher's outlier cell wrong (standardising removes its scale,
        res = ff.pair_stats(s, t, masks)  # so the sign is flipped)
        self.assertGreater(res['pkd']['outlier_share'], 0.9)
        # CWD's gradient pulls the outlier cell up as much as it pushes the cells the student spread its mass on down
        self.assertAlmostEqual(res['cwd']['outlier_share'], 0.5, places=3)
        self.assertLess(res['pkd']['class_share'][1], 0.1)
        self.assertIsNone(res['pkd']['class_share'][0])
        s2 = t.clone()
        s2[:, 1, 1] += 5.0  # an error inside the porosity box (cell (1, 1))
        res2 = ff.pair_stats(s2, t, masks)
        self.assertGreater(res2['pkd']['class_share'][1], 0.5)
        self.assertLess(res2['pkd']['outlier_share'], 0.5)


@unittest.skipIf(torch is None, 'torch is not installed')
class AggregateTests(unittest.TestCase):
    def rows(self):
        out = []
        for seed in range(3):
            torch.manual_seed(seed)
            row = {'image_id': seed, 'teacher': [], 'student': [], 'pair': []}
            for h in (16, 8, 4):
                t = torch.randn(4, h, h)
                s = t + 0.3 * torch.randn(4, h, h)
                boxes = torch.tensor([[0.3, 0.3, 0.2, 0.2], [0.7, 0.7, 0.3, 0.3]])
                masks = ff.cell_masks(boxes, torch.tensor([1, 3]), h, h, len(CLASSES))
                row['teacher'].append(ff.teacher_stats(t, masks))
                row['student'].append(ff.teacher_stats(s, masks))
                row['pair'].append(ff.pair_stats(s, t, masks))
            out.append(row)
        return out

    def test_summary_and_markdown(self):
        summary = ff.aggregate(self.rows(), CLASSES)
        self.assertEqual(list(summary), list(ff.LEVELS))
        e = summary['stride8']
        self.assertEqual(e['images'], 3)
        self.assertEqual(e['classes']['porosity']['images'], 3)
        self.assertEqual(e['classes']['overlap']['images'], 0)
        self.assertIsNone(e['classes']['overlap']['cwd_loss_enrichment'])
        for key in ('cwd_target_enrichment', 'cwd_loss_enrichment', 'pkd_loss_enrichment'):
            value = e['classes']['porosity'][key]
            self.assertTrue(value is not None and math.isfinite(value) and value > 0, key)
        self.assertTrue(0 < e['outlier_share']['pkd'] < 1)
        self.assertTrue(0 <= e['student_top_same_cell_share'] <= 1)
        result = {'student': {'run': 'X_s42', 'weights': 'best'}, 'teacher': {'teacher': 'A6', 'sha256': 'ab' * 32},
                  'images': 3, 'summary': summary}
        text = ff.markdown('X_s42', result)
        self.assertIn('stride8', text)
        self.assertIn('porosity', text)
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, 'X_s42.json').write_text(json.dumps(result))
            ff.summarize(tmp)
            readme = Path(tmp, 'README.md').read_text()
            self.assertIn('## X_s42', readme)
            self.assertIn(ff.SUMMARY_INTRO, readme)


@unittest.skipIf(torch is None, 'torch is not installed')
class MainTests(unittest.TestCase):
    """main() with stand-ins for the model build, the teacher and the data: hooks, shapes and the written files."""

    def test_writes_json_and_markdown(self):
        import common

        class Encoder(torch.nn.Module):
            def __init__(self, scale):
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 4, 1)
                self.scale = scale

            def forward(self, x):
                f = self.conv(x) * self.scale
                return [F.avg_pool2d(f, k) for k in (8, 16, 32)]

        class Model(torch.nn.Module):
            def __init__(self, scale=1.0):
                super().__init__()
                torch.manual_seed(int(scale))
                self.encoder = Encoder(scale)

            def forward(self, x):
                return {'feats': self.encoder(x)}

        import torch.nn.functional as F
        images = []
        for i in range(3):
            target = {'boxes': torch.tensor([[0.3, 0.3, 0.1, 0.1], [0.6, 0.6, 0.3, 0.2]]),
                      'labels': torch.tensor([1, 3]), 'image_id': torch.tensor(10 + i)}
            images.append((torch.rand(3, 64, 64), target))

        class Data(list):
            def __init__(self, split, size, training, normalize, *, experiment):
                assert (split, size, training, normalize) == ('val', 64, False, False)
                super().__init__(images)

        cfg = {'size': 64, 'seed': 42}
        exp = {'id': 'KDGF18'}
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp, 'KDGF18_s42')
            run.mkdir()
            torch.save({'epoch': 103, 'ema': Model().state_dict()}, run / 'best.pth')
            teacher = Model(scale=30.0)
            fake_lib = SimpleNamespace(build_from_run=lambda r: (Model(), None, None, cfg, exp), ComparisonDataset=Data)
            fake_distill = SimpleNamespace(build_teacher=lambda spec, device: (teacher, {'teacher': spec['teacher'],
                                                                                       'sha256': 'ab' * 32}))
            spec = {'distill': {'teacher': 'A6', 'teacher_native_config': 'x.yml', 'teacher_weights': 'w.pth',
                                'teacher_weights_sha256': 'ab' * 32, 'feature_weight': 0}}
            out = Path(tmp, 'focus')
            argv = ['feature_focus.py', '--run', str(run), '--output', str(out), '--device', 'cpu']
            with patch.object(sys, 'argv', argv), \
                    patch.dict(sys.modules, {'rtdetr_lib': fake_lib, 'distill': fake_distill}), \
                    patch.object(common, 'verify_split', return_value={'images/val': 'x'}), \
                    patch.object(common, 'experiment', return_value=spec), \
                    patch.object(common, 'sha256', return_value='cd' * 32):
                ff.main()
            result = json.loads((out / 'KDGF18_s42.json').read_text())
            self.assertEqual(result['images'], 3)
            self.assertEqual(result['student']['epoch'], 104)
            self.assertEqual(result['teacher']['teacher'], 'A6')
            self.assertEqual(list(result['summary']), list(ff.LEVELS))
            self.assertEqual(result['summary']['stride8']['classes']['porosity']['images'], 3)
            for level in result['summary'].values():
                for name in ('cwd', 'pkd'):
                    self.assertTrue(0 <= level['outlier_share'][name] <= 1, (name, level['outlier_share']))
            self.assertIn('## KDGF18_s42', (out / 'KDGF18_s42.md').read_text())
            with patch.object(sys, 'argv', ['feature_focus.py', '--summarize', str(out)]):
                ff.main()
            self.assertIn('KDGF18_s42', (out / 'README.md').read_text())


if __name__ == '__main__':
    unittest.main()
