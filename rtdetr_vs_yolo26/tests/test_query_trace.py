"""query_trace.py on hand-made queries (no model, no data)."""
import csv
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
except ImportError:  # the trace needs torch; the server environment has it
    torch = None

if torch is not None:
    import query_trace as qt

CLASSES = ['overlap', 'porosity', 'slag', 'spatter', 'undercut', 'weld']
SHAPES = [(4, 4), (2, 2), (1, 1)]  # 16 + 4 + 1 cells


def scene():
    """Three queries selected from cells 5 (inside the porosity box), 0 and 1 (background). Query 0 ends on the porosity
    box with a high score, query 1 travels to the spatter box and ends there with a low score, nothing ends on slag."""
    boxes = torch.tensor([[0.375, 0.375, 0.05, 0.05],   # porosity: cells 5, 16, 20
                          [0.875, 0.875, 0.1, 0.1],     # spatter: cells 15, 19, 20
                          [0.125, 0.875, 0.1, 0.1]])    # slag: cells 12, 18, 20
    labels = torch.tensor([1, 3, 2])
    enc = torch.full((21, 6), -10.0)
    enc[5, 1], enc[0, 5], enc[1, 5], enc[15, 3] = 5.0, 4.0, 3.0, 2.0
    selected = torch.topk(enc.max(-1).values, 3).indices
    init = torch.tensor([[0.375, 0.375, 0.05, 0.05], [0.125, 0.125, 0.25, 0.25], [0.375, 0.125, 0.25, 0.25]])
    final = torch.tensor([[0.375, 0.375, 0.05, 0.05], [0.875, 0.875, 0.1, 0.1], [0.5, 0.5, 0.1, 0.1]])
    logits = torch.full((3, 6), -10.0)
    logits[0, 1], logits[1, 3] = 2.0, -2.0
    return enc, selected, init, final, logits, boxes, labels


@unittest.skipIf(torch is None, 'torch is not installed')
class CellTests(unittest.TestCase):
    def test_box_cells_per_level(self):
        cells = qt.box_cells(torch.tensor([0.375, 0.375, 0.05, 0.05]), SHAPES)
        self.assertEqual([c.tolist() for c in cells], [[5], [16], [20]])
        cells = qt.box_cells(torch.tensor([0.5, 0.5, 0.5, 0.5]), SHAPES)  # edges on cell edges at stride 8
        self.assertEqual(sorted(cells[0].tolist()), [5, 6, 9, 10])
        self.assertEqual(sorted(cells[1].tolist()), [16, 17, 18, 19])
        cells = qt.box_cells(torch.tensor([0.99, 0.01, 0.0, 0.0]), SHAPES)  # a zero-size box at the corner
        self.assertEqual(cells[0].tolist(), [3])

    def test_box_cells_agree_with_feature_focus(self):
        try:
            import feature_focus
        except Exception as exc:
            self.skipTest(f'feature_focus not importable: {exc}')
        torch.manual_seed(0)
        boxes = torch.rand(20, 4) * torch.tensor([1, 1, 0.3, 0.3]) + torch.tensor([0, 0, 0.01, 0.01])
        boxes[:, :2] = boxes[:, :2].clamp(0.15, 0.85)
        for box in boxes:
            masks = feature_focus.cell_masks(box[None], torch.tensor([0]), 8, 8, 1)
            flat = sorted(qt.box_cells(box, [(8, 8)])[0].tolist())
            self.assertEqual(flat, sorted(torch.nonzero(masks[0].flatten()).flatten().tolist()))

    def test_size_bins_match_error_breakdown(self):
        self.assertEqual([qt.size_bin(v) for v in (7.9, 8, 15.9, 16, 32, 95.9, 96)],
                         ['<8', '8-16', '8-16', '16-32', '32-96', '32-96', '>=96'])

    def test_iou(self):
        boxes = torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.55, 0.5, 0.2, 0.2], [0.9, 0.9, 0.05, 0.05]])
        iou = qt.box_iou(boxes, torch.tensor([0.5, 0.5, 0.2, 0.2]))
        self.assertAlmostEqual(float(iou[0]), 1.0, places=5)
        self.assertAlmostEqual(float(iou[1]), 0.03 / 0.05, places=4)
        self.assertEqual(float(iou[2]), 0.0)


@unittest.skipIf(torch is None, 'torch is not installed')
class TraceTests(unittest.TestCase):
    def test_trace_rows_and_budget(self):
        enc, selected, init, final, logits, boxes, labels = scene()
        self.assertEqual(selected.tolist(), [5, 0, 1])
        rows, budget = qt.trace_image(enc, selected, SHAPES, init, final, logits, boxes, labels, (1280, 1280),
                                      CLASSES, image_id=7)
        por, spa, sla = rows
        self.assertEqual((por['class'], spa['class'], sla['class']), ('porosity', 'spatter', 'slag'))
        self.assertTrue(por['covered'])
        self.assertEqual((por['selected_cells'], por['covered_levels'], por['best_rank']), (1, '8', 0))
        self.assertEqual((por['outcome'], por['detector_rank'], por['detector_level']), ('hit', 0, 'stride8'))
        self.assertTrue(por['detector_cell_in_box'])
        self.assertAlmostEqual(por['detector_dist_px'], 0.0, places=4)
        self.assertAlmostEqual(por['detector_init_iou'], 1.0, places=5)
        self.assertAlmostEqual(por['size_px'], 64.0, places=3)
        self.assertEqual(por['size_bin'], '32-96')
        self.assertFalse(spa['covered'])
        self.assertEqual((spa['best_rank'], spa['best_rank_level'], spa['outcome']), (3, 'stride8', 'low'))
        self.assertEqual(spa['detector_rank'], 1)
        self.assertFalse(spa['detector_cell_in_box'])
        self.assertAlmostEqual(spa['detector_dist_px'], math.hypot(960, 960), places=2)
        self.assertAlmostEqual(spa['detector_score'], 1 / (1 + math.e ** 2), places=5)
        self.assertEqual((sla['outcome'], sla['detector_rank'], sla['covered']), ('none', None, False))
        self.assertEqual(budget['queries'], 3)
        self.assertEqual(budget['level_share'], [1.0, 0.0, 0.0])
        self.assertAlmostEqual(budget['class_share']['porosity'], 1 / 3)
        self.assertEqual(budget['class_share']['spatter'], 0.0)
        self.assertAlmostEqual(budget['background_share'], 2 / 3)
        self.assertNotIn('weld', budget['class_share'])

    def test_threshold_moves_hit_to_low(self):
        enc, selected, init, final, logits, boxes, labels = scene()
        rows, _ = qt.trace_image(enc, selected, SHAPES, init, final, logits, boxes, labels, (1280, 1280), CLASSES,
                                 threshold=0.95)
        self.assertEqual(rows[0]['outcome'], 'low')


@unittest.skipIf(torch is None, 'torch is not installed')
class SummaryTests(unittest.TestCase):
    def test_initial_box_coverage_counts_gt_once_and_excludes_final_boxes(self):
        rows = [{'class': 'slag', 'size_px': 32, 'max_init_iou': 0.50, 'best_final_iou': 1},
                {'class': 'slag', 'size_px': 40, 'max_init_iou': 0.75, 'best_final_iou': 0},
                {'class': 'weld', 'size_px': 10, 'max_init_iou': 0.49, 'best_final_iou': 1}]
        cov = qt.encoder_box_coverage(rows, CLASSES)
        self.assertEqual(cov['all_classes']['all']['hits'], {'0.5': 2, '0.75': 1})
        self.assertEqual(cov['all_classes']['small']['fraction'], {'0.5': 0.5, '0.75': 0})
        self.assertIsNone(cov['per_class']['spatter']['small']['fraction']['0.5'])

    def result(self, rows, budgets, experiment):
        return {'run': {'experiment': experiment, 'seed': 42, 'weights': 'best', 'epoch': 60}, 'images': len(budgets),
                'threshold': 0.5, 'summary': qt.aggregate(rows, budgets, CLASSES)}

    def write(self, directory, name, rows, budgets):
        Path(directory, f'{name}.json').write_text(json.dumps(self.result(rows, budgets, name.split('_')[0])))
        with open(Path(directory, f'{name}_boxes.csv'), 'w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=qt.CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    def test_aggregate_markdown_and_transitions(self):
        enc, selected, init, final, logits, boxes, labels = scene()
        rows, budget = qt.trace_image(enc, selected, SHAPES, init, final, logits, boxes, labels, (1280, 1280), CLASSES)
        summary = qt.aggregate(rows, [budget], CLASSES)
        self.assertEqual(list(summary['classes'])[:3], list(qt.FOCUS))
        p = summary['classes']['porosity']
        self.assertEqual((p['gts'], p['covered'], p['hit'], p['covered_hit']), (1, 100.0, 100.0, 100.0))
        s = summary['classes']['spatter']
        self.assertEqual((s['low'], s['uncovered_low'], s['uncovered_rank_lt600']), (100.0, 100.0, 100.0))
        self.assertEqual(s['detector_level_share']['stride8'], 100.0)
        self.assertEqual(summary['classes']['slag']['none'], 100.0)
        self.assertEqual(summary['classes']['weld'], {'gts': 0})
        text = qt.markdown('A6_s42', self.result(rows, [budget], 'A6'))
        self.assertIn('| porosity | 1 | 100.0 |', text)
        self.assertIn('| weld | 0 |', text)
        # a second run that loses the porosity box: not selected any more, and no query ends on it
        logits2 = logits.clone()
        final2 = final.clone()
        final2[0] = torch.tensor([0.6, 0.6, 0.05, 0.05])
        enc2 = enc.clone()
        enc2[5, 1] = -10.0
        selected2 = torch.topk(enc2.max(-1).values, 3).indices
        rows2, budget2 = qt.trace_image(enc2, selected2, SHAPES, init, final2, logits2, boxes, labels, (1280, 1280),
                                        CLASSES)
        self.assertEqual((rows2[0]['covered'], rows2[0]['outcome']), (False, 'none'))
        with tempfile.TemporaryDirectory() as tmp:
            self.write(tmp, 'A6_s42', rows, [budget])
            self.write(tmp, 'R18A_s42', rows2, [budget2])
            qt.summarize(tmp)
            readme = Path(tmp, 'README.md').read_text()
            self.assertIn(qt.SUMMARY_INTRO, readme)
            self.assertIn('## 与 A6_s42 逐框对比', readme)
            self.assertIn('| R18A_s42 | porosity | 1 | 1 | 0 | 0 | 0 | 1 | 0 |', readme)
            self.assertIn('## R18A_s42', readme)


@unittest.skipIf(torch is None, 'torch is not installed')
class MainTests(unittest.TestCase):
    """main() with stand-ins for the model build and the data: the hooks, the recomputed selection, the files."""

    def model(self, reverse=False):
        import torch.nn.functional as F

        class Decoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                torch.manual_seed(0)
                self.enc_score_head = torch.nn.Linear(4, 6)
                self.box_head = torch.nn.Linear(4, 4)
                self.num_queries = 5

            def _get_decoder_input(self, memory, spatial_shapes, denoising_class=None, denoising_bbox_unact=None):
                logits = self.enc_score_head(memory)
                score = -logits.max(-1).values if reverse else logits.max(-1).values
                _, topk = torch.topk(score, self.num_queries, dim=1)
                idx = topk.unsqueeze(-1)
                boxes = self.box_head(memory).sigmoid().gather(1, idx.repeat(1, 1, 4))
                return (memory.gather(1, idx.repeat(1, 1, memory.shape[-1])), None, boxes,
                        logits.gather(1, idx.repeat(1, 1, logits.shape[-1])))

            def forward(self, feats):
                memory = torch.cat([f.flatten(2).permute(0, 2, 1) for f in feats], 1)
                shapes = [list(f.shape[2:]) for f in feats]
                _, _, boxes, logits = self._get_decoder_input(memory, shapes, None, None)
                return {'pred_logits': logits, 'pred_boxes': boxes}

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 4, 1)
                self.decoder = Decoder()

            def forward(self, x):
                f = self.conv(x)
                return self.decoder([F.avg_pool2d(f, k) for k in (8, 16, 32)])

        return Model

    def run_main(self, tmp, reverse=False):
        import common
        Model = self.model(reverse)
        images = []
        for i in range(3):
            target = {'boxes': torch.tensor([[0.3, 0.3, 0.1, 0.1], [0.6, 0.6, 0.3, 0.2]]),
                      'labels': torch.tensor([1, 3]), 'image_id': torch.tensor(10 + i),
                      'orig_size': torch.tensor([480, 640])}
            images.append((torch.rand(3, 64, 64), target))

        class Data(list):
            def __init__(self, split, size, training, normalize, *, experiment):
                assert (split, size, training, normalize) == ('val', 64, False, False)
                super().__init__(images)

        run = Path(tmp, 'A6_s42')
        run.mkdir(exist_ok=True)
        torch.save({'epoch': 58, 'ema': Model().state_dict()}, run / 'best.pth')
        fake_lib = SimpleNamespace(build_from_run=lambda r: (Model(), None, None, {'size': 64, 'seed': 42},
                                                             {'id': 'A6'}), ComparisonDataset=Data)
        out = Path(tmp, 'trace')
        argv = ['query_trace.py', '--run', str(run), '--output', str(out), '--device', 'cpu']
        with patch.object(sys, 'argv', argv), patch.dict(sys.modules, {'rtdetr_lib': fake_lib}), \
                patch.object(common, 'verify_split', return_value={'images/val': 'x'}), \
                patch.object(common, 'sha256', return_value='cd' * 32):
            qt.main()
        return out

    def test_writes_json_markdown_and_boxes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = self.run_main(tmp)
            result = json.loads((out / 'A6_s42.json').read_text())
            self.assertEqual((result['images'], result['run']['epoch'], result['run']['experiment']), (3, 59, 'A6'))
            summary = result['summary']
            self.assertEqual(summary['queries'], 5)
            self.assertAlmostEqual(sum(summary['level_share'].values()), 1.0, places=5)
            self.assertEqual(summary['classes']['porosity']['gts'], 3)
            with open(out / 'A6_s42_boxes.csv', newline='') as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 6)
            self.assertEqual({r['class'] for r in rows}, {'porosity', 'spatter'})
            self.assertIn('## A6_s42', (out / 'A6_s42.md').read_text())
            with patch.object(sys, 'argv', ['query_trace.py', '--summarize', str(out)]):
                qt.main()
            self.assertIn('## A6_s42', (out / 'README.md').read_text())

    def test_refuses_a_different_selection(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(SystemExit) as caught:
            self.run_main(tmp, reverse=True)
        self.assertIn('does not match', str(caught.exception))


if __name__ == '__main__':
    unittest.main()
