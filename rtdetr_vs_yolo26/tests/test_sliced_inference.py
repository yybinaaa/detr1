"""Tile windows cover the image with the stated overlap, tile detections map back to original pixels, cut
objects at inner tile sides are dropped, and only the tile classes are merged."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import sliced  # noqa: E402


def det(image_id, cls, bbox, score):
    return {'image_id': image_id, 'category_id': cls, 'bbox': list(bbox), 'score': score}


class WindowTests(unittest.TestCase):
    def test_grid_covers_image_with_overlap(self):
        for width, height in ((4096, 3072), (5712, 4284), (4284, 5712)):
            windows = sliced.tile_windows(width, height, 2, 0.2)
            self.assertEqual(len(windows), 4)
            xs = sorted({(x0, x1) for x0, _, x1, _ in windows})
            self.assertEqual((xs[0][0], xs[-1][1]), (0, width))
            tile = xs[0][1] - xs[0][0]
            self.assertAlmostEqual((xs[0][1] - xs[1][0]) / tile, 0.2, delta=0.01)
            self.assertAlmostEqual(tile / width, 1 / 1.8, delta=0.001)
            # tiles keep the image's aspect ratio
            x0, y0, x1, y1 = windows[0]
            self.assertAlmostEqual((x1 - x0) / (y1 - y0), width / height, delta=0.01)

    def test_single_tile_and_bad_arguments(self):
        self.assertEqual(sliced.tile_windows(100, 80, 1, 0.2), [(0, 0, 100, 80)])
        self.assertEqual(len(sliced.tile_windows(100, 80, 3, 0.2)), 9)
        with self.assertRaises(ValueError):
            sliced.tile_windows(100, 80, 0, 0.2)
        with self.assertRaises(ValueError):
            sliced.tile_windows(100, 80, 2, 1.0)


class MergeTests(unittest.TestCase):
    def test_inner_side_only(self):
        window = (1000, 0, 3000, 2000)   # left and bottom sides inside a 4000 x 3000 image, top on the image side
        touches = lambda b: sliced.touches_inner_side(b, window, 4000, 3000, 4, 4)
        self.assertTrue(touches((1002, 500, 30, 30)))     # cut at the inner left side
        self.assertTrue(touches((2000, 1980, 30, 19)))    # cut at the inner bottom side
        self.assertFalse(touches((2000, 0, 30, 30)))      # on the image's top side: whole object
        self.assertFalse(touches((2000, 500, 30, 30)))

    def test_nms(self):
        boxes = [(0, 0, 10, 10), (1, 0, 10, 10), (50, 50, 10, 10)]
        self.assertEqual(sliced.nms(boxes, [0.5, 0.9, 0.3], 0.5), [1, 2])
        self.assertEqual(sliced.nms(boxes, [0.5, 0.9, 0.3], 0.95), [1, 0, 2])
        self.assertEqual(sliced.nms([], [], 0.5), [])

    def test_merge_maps_filters_and_keeps_other_classes(self):
        sizes = {7: (4000, 3000)}
        windows = {0: (7, (0, 0, 2200, 1700)), 1: (7, (1800, 0, 4000, 1700))}
        full = [det(7, 1, (100, 100, 10, 10), 0.4), det(7, 5, (0, 0, 3000, 1000), 0.95),
                det(7, 3, (500, 500, 300, 300), 0.6)]
        tiles = {0: [det(0, 1, (101, 100, 10, 10), 0.7),      # same pore as the full-image one, higher score
                     det(0, 1, (1000, 1000, 12, 12), 0.5),    # a pore only the tile finds
                     det(0, 1, (2195, 300, 5, 10), 0.8),      # cut at the inner right side
                     det(0, 3, (600, 600, 300, 300), 0.9)],   # spatter is not a tile class
                 1: [det(1, 1, (10, 50, 12, 12), 0.6)]}       # tile pixels -> x 1810 in the original
        out = sliced.merge(full, tiles, windows, sizes, [1], 0.5, 2.0, 1280)
        got = sorted((d['category_id'], tuple(d['bbox']), d['score']) for d in out)
        self.assertEqual(got, [(1, (101, 100, 10, 10), 0.7), (1, (1000, 1000, 12, 12), 0.5),
                               (1, (1810, 50, 12, 12), 0.6), (3, (500, 500, 300, 300), 0.6),
                               (5, (0, 0, 3000, 1000), 0.95)])
        self.assertTrue(all(d['image_id'] == 7 for d in out))
        self.assertEqual([d['score'] for d in out], sorted((d['score'] for d in out), reverse=True))

    def test_cap_per_image(self):
        full = [det(1, 1, (i * 20, 0, 10, 10), 0.5) for i in range(200)]
        tiles = {0: [det(0, 1, (i * 20, 100, 10, 10), 0.6) for i in range(200)]}
        out = sliced.merge(full, tiles, {0: (1, (0, 0, 5000, 5000))}, {1: (5000, 5000)}, [1], 0.5, 2.0, 1280)
        self.assertEqual(len(out), sliced.MAX_DETECTIONS)
        self.assertEqual(sum(d['score'] == 0.6 for d in out), 200)


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('torchvision'), 'needs torch')
class TileDatasetTests(unittest.TestCase):
    def test_tiles_are_cut_from_the_original(self):
        import numpy as np
        from PIL import Image
        import predict_rtdetr
        root = Path(tempfile.mkdtemp())
        pixels = np.zeros((300, 400, 3), dtype=np.uint8)
        pixels[:, 200:] = 255                                  # right half white
        Image.fromarray(pixels).save(root / 'a.png')
        base = SimpleNamespace(root=root, images=[{'id': 3, 'file_name': 'a.png', 'width': 400, 'height': 300}])
        tiles = predict_rtdetr.TileDataset(base, 64, 2, 0.2)
        self.assertEqual(len(tiles), 4)
        image, target = tiles[0]
        x0, y0, x1, y1 = tiles.items[0][1]
        self.assertEqual(tuple(image.shape), (3, 64, 64))
        self.assertEqual(target['orig_size'].tolist(), [y1 - y0, x1 - x0])
        self.assertEqual(int(target['image_id']), 0)
        self.assertLess(float(image[:, :, :8].mean()), 0.01)   # left edge of the top-left tile is black
        right = tiles[1][0]
        self.assertGreater(float(right[:, :, -8:].mean()), 0.99)

    def test_predict_writes_merged_tiles(self):
        """predict_rtdetr.main with --tiles: one fake detection at the centre of every pass, all kept."""
        import json
        from unittest.mock import patch
        import numpy as np
        import torch
        from PIL import Image
        import common
        import predict_rtdetr
        root = Path(tempfile.mkdtemp())
        images = []
        for i, (w, h) in enumerate([(400, 300), (300, 400)]):
            Image.fromarray(np.zeros((h, w, 3), dtype=np.uint8)).save(root / f'{i}.png')
            images.append({'id': 10 + i, 'file_name': f'{i}.png', 'width': w, 'height': h})

        class Full(torch.utils.data.Dataset):
            def __init__(self, *args, **kwargs):
                self.root, self.images = root, images
            def __len__(self):
                return len(images)
            def __getitem__(self, i):
                info = images[i]
                return torch.zeros(3, 64, 64), {'image_id': torch.tensor(info['id']),
                                                'orig_size': torch.tensor([info['height'], info['width']])}

        class Model(torch.nn.Module):
            def forward(self, x):
                return {'pred_boxes': torch.zeros(len(x), 1, 4)}
            def load_state_dict(self, *args, **kwargs):
                return None

        def postprocess(post, outputs, targets, size, num_classes):
            out = []
            for t in targets:
                h, w = t['orig_size'].tolist()
                out.append({'image_id': int(t['image_id']), 'category_id': 1, 'bbox': [w / 2, h / 2, 4.0, 4.0], 'score': 0.5})
            return out

        run = root / 'run'
        (run / 'eval').mkdir(parents=True)
        torch.save({'epoch': 119, 'ema': {}}, run / 'best.pth')
        exp = {'id': 'A6', 'resize': 'stretch'}
        cfg = {'epochs': 120, 'size': 64, 'seed': 42}
        fake = SimpleNamespace(build_from_run=lambda r: (Model(), {'bbox': torch.nn.Identity()}, SimpleNamespace(num_classes=6), cfg, exp),
                               ComparisonDataset=Full, postprocess_batch=postprocess,
                               weld_train=SimpleNamespace(collate=lambda b: (torch.stack([x for x, _ in b]), [t for _, t in b])))
        argv = ['predict_rtdetr.py', '--run', str(run), '--weights', 'best', '--tiles', '2', '--device', 'cpu']
        with patch.object(sys, 'argv', argv), patch.dict(sys.modules, {'rtdetr_lib': fake}), \
                patch.object(common, 'verify_split', return_value={}), \
                patch.object(common, 'split_manifest_sha256', return_value='x'):
            predict_rtdetr.main()
        out = json.loads((run / 'eval/best_tiles2_predictions.json').read_text())
        self.assertEqual(out['tiling']['tiles'], 8)
        self.assertEqual(out['tiling']['full_image_detections'], 2)
        self.assertEqual(sorted(out['ids']), [10, 11])
        for info in images:
            dets = [d for d in out['results'] if d['image_id'] == info['id']]
            self.assertEqual(len(dets), 5)   # the full-image centre plus one per tile
            centres = sorted((d['bbox'][0], d['bbox'][1]) for d in dets)
            self.assertIn((info['width'] / 2, info['height'] / 2), centres)
            for x0, y0, x1, y1 in sliced.tile_windows(info['width'], info['height'], 2, 0.2):
                self.assertIn((x0 + (x1 - x0) / 2, y0 + (y1 - y0) / 2), centres)


if __name__ == '__main__':
    unittest.main()
