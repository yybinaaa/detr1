"""Geometry, native COCO controls and analytic AP checks for final-output swaps."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from quant import ptq_output_swap as swap


def det(x, score, image=1, cid=1):
    return {'image_id': image, 'category_id': cid, 'bbox': [x, 0, 10, 10], 'score': score}


class AssociationTests(unittest.TestCase):
    def test_equal_iou_uses_coordinate_tie_break_and_one_to_one(self):
        # Both donor boxes have IoU 9/11. Smaller x wins despite its lower score.
        anchors = [det(10, .8), det(10, .7), det(60, .6)]
        donors = [det(11, .95), det(9, .2), det(80, .4)]
        self.assertEqual(swap.geometric_pairs(anchors, donors, .8), {0: 1, 1: 0})
        self.assertEqual(swap.geometric_pairs(anchors, donors, .85), {})
        self.assertEqual(swap.geometric_pairs([], donors, .8), {})

    def test_swap_preserves_unmatched_and_anchors(self):
        anchor, donor = [det(0, .8), det(60, .7)], [det(2, .5), det(90, .6)]
        pairs = swap.geometric_pairs(anchor, donor, .5)
        for arm, (score, x) in {'int8_score': (.5, 0), 'int8_box': (.8, 2), 'int8_both': (.5, 2)}.items():
            result = swap.apply_swap(anchor, donor, pairs, arm)
            self.assertEqual(result, [det(x, score), det(60, .7)])
        self.assertEqual(anchor, [det(0, .8), det(60, .7)])

    def test_mismatched_annotation_or_baseline_stops(self):
        native = {'all': {'ap50_95': .5, 'ap50': 1, 'ap75': 0},
                  '1': {'ap50_95': .5, 'ap50': 1, 'ap75': 0}}
        ref = {**native['all'], 'per_class': {'test': {**native['1'], 'category_id': 1}},
               'annotations_sha256': 'original', 'images': 20}
        with self.assertRaisesRegex(ValueError, 'annotations/images'):
            swap.check_reference(native, ref, [1], 'replacement', 20)
        with self.assertRaisesRegex(ValueError, 'baseline differs'):
            swap.check_reference(native, {**ref, 'ap75': 1}, [1], 'original', 20)


@unittest.skipUnless(importlib.util.find_spec('pycocotools'), 'needs pycocotools')
class NativeIntegrationTests(unittest.TestCase):
    def test_cli_runs_five_coco_controls_and_preserves_denominators(self):
        # INT8's true detection is outranked by an FP and has IoU 2/3 with GT.
        # Changing just score restores AP at four IoUs, changing just the box
        # restores recall at all ten. Unmatched detections are retained in all swaps.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            q = root / 'KDG18_s43' / 'quant'
            q.mkdir(parents=True)
            ann = root / 'annotations.json'
            ann.write_text(json.dumps({
                'info': {}, 'images': [{'id': i, 'width': 100, 'height': 20, 'file_name': f'{i}.png'}
                                       for i in [1, 2]],
                'categories': [{'id': 1, 'name': 'overlap'}, {'id': 2, 'name': 'slag'}],
                'annotations': [{'id': 1, 'image_id': 1, 'category_id': 1, 'iscrowd': 0,
                                 'area': 100, 'bbox': [0, 0, 10, 10]}]}), encoding='utf-8')
            ann_sha = hashlib.sha256(ann.read_bytes()).hexdigest()
            for mode, rows, ap, ap50, ap75, engine in (
                ('fp16', [det(0, .95), det(30, .1), det(50, .05, 2), det(50, .03, cid=2)], 1., 1., 1., 'a'),
                ('int8', [det(2, .2), det(30, .9), det(50, .05), det(50, .03, 2, 2)], .2, .5, 0., 'b')):
                stem = f'tensorrt_{mode}'
                (q / f'{stem}_predictions.json').write_text(json.dumps({
                    'ids': [1, 2], 'engine_sha256': engine * 64, 'backend': 'tensorrt', 'precision': mode,
                    'engine': str(q / f'{mode}.engine'), 'preprocess': 'default', 'results': rows}))
                (q / f'{mode}_build.json').write_text(json.dumps({
                    'precision': mode, 'engine_sha256': engine * 64, 'onnx_sha256': 'c' * 64}))
                (q / f'{stem}_metrics.json').write_text(json.dumps({
                    'annotations_sha256': ann_sha, 'images': 2, 'ap50_95': ap, 'ap50': ap50, 'ap75': ap75,
                    'per_class': {'overlap': {'category_id': 1, 'ap50_95': ap, 'ap50': ap50},
                                  'slag': {'category_id': 2, 'ap50_95': None, 'ap50': None}}}))
            cmd = [sys.executable, str(HERE / 'quant/ptq_output_swap.py'), '--run', str(q.parent),
                   '--annotations', str(ann), '--match-iou', '.5', '--output', str(root / 'trial')]
            output = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(output.returncode, 0, output.stderr)
            result = json.loads((root / 'trial/summary.json').read_text())
            for mode, expected in {'fp16': 1., 'int8': .2, 'int8_score': .4,
                                   'int8_box': .5, 'int8_both': 1.}.items():
                self.assertAlmostEqual(result['variants'][mode]['overall']['ap50_95'], expected)
                self.assertAlmostEqual(result['variants'][mode]['per_class']['overlap']['ap50_95'], expected)
                self.assertIsNone(result['variants'][mode]['per_class']['slag']['ap50_95'])
            self.assertEqual(result['coverage']['overall']['matched'], 2)
            self.assertEqual(result['coverage']['per_class']['overlap']['unmatched_int8'], 1)
            self.assertEqual(result['coverage']['per_class']['slag']['matched'], 0)
            self.assertAlmostEqual(result['ap50_95_contrasts_pp']['overall']['swap_interaction'], 30.)
            self.assertAlmostEqual(result['ap50_95_contrasts_pp']['overall']['fp16_minus_both'], 0.)
            with self.assertRaises(FileExistsError):
                swap.run(q.parent, ann, .5, root / 'trial')


if __name__ == '__main__':
    unittest.main()
