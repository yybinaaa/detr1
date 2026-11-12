"""AP per class x size (size_class_ap.py, #126 stage 0c). The COCO part needs pycocotools; no model or data."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import size_class_ap  # noqa: E402

HAS_COCO = importlib.util.find_spec('pycocotools') is not None


def gt_dataset():
    """Two images; a 4000x3000 one (factor 0.32 to 1280) with boxes of three sizes, a 1280x960 one."""
    images = [{'id': 1, 'width': 4000, 'height': 3000, 'file_name': 'a.jpg'},
              {'id': 2, 'width': 1280, 'height': 960, 'file_name': 'b.jpg'}]
    boxes = [(1, 1, 1, [100, 100, 20, 20]),      # porosity, native 20 px (small); 6.4 px at 1280 (<8)
             (2, 1, 1, [400, 400, 60, 60]),      # porosity, native 60 (medium); 19.2 at 1280 (16-32)
             (3, 1, 2, [1000, 1000, 400, 300]),  # slag, native ~346 (large); ~111 at 1280 (>=96)
             (4, 2, 2, [10, 10, 50, 50]),        # slag on image 2 (factor 1): 50 px both ways (medium; 32-96)
             (5, 1, 0, [200, 200, 40, 40])]      # overlap, native 40 (medium); 12.8 at 1280 (8-16)
    anns = [{'id': ann_id, 'image_id': image, 'category_id': cat, 'bbox': bbox, 'area': bbox[2] * bbox[3],
             'iscrowd': 0} for ann_id, image, cat, bbox in boxes]
    cats = [{'id': i, 'name': n} for i, n in enumerate(['overlap', 'porosity', 'slag', 'spatter', 'undercut', 'weld'])]
    return {'images': images, 'annotations': anns, 'categories': cats}


class MarkdownTests(unittest.TestCase):
    def test_tables_mark_small_cells_and_show_deltas(self):
        systems = {}
        for system, _ in size_class_ap.SYSTEMS:
            labels = [label for label, _, _ in size_class_ap.area_ranges(system)]
            cells = {'1': {label: {'ap50_95': 0.5, 'ap50': 0.8} for label in labels}}
            gt = {'1': {label: (0 if i == 0 else 3 * i) for i, label in enumerate(labels)}}
            systems[system] = {'cells': cells, 'gt': gt,
                               **({'coco_summary': {label: 0.5 for label in labels}} if system.endswith('coco') else {})}
        other = json.loads(json.dumps(systems))
        for entry in other.values():
            for cell in entry['cells']['1'].values():
                cell['ap50_95'] = 0.55
        result = {'images': 2, 'classes': {'1': 'porosity'},
                  'runs': {'SQ1': {'systems': systems}, 'SQ9': {'systems': other}}}
        text = size_class_ap.markdown(result, ['SQ1', 'SQ9'], min_gt=5)
        self.assertIn('| porosity | SQ9 |', text)
        self.assertIn('55.0 (3)* +5.0', text)
        self.assertIn('55.0 (6) +5.0', text)
        self.assertEqual(text.count('## '), 3)

    def test_ranges(self):
        self.assertEqual([r[0] for r in size_class_ap.area_ranges('native_coco')], ['small', 'medium', 'large'])
        sqrt = size_class_ap.area_ranges('r1280_sqrt')
        self.assertEqual([r[0] for r in sqrt], list(size_class_ap.SQRT_BINS))
        self.assertEqual((sqrt[0][1], sqrt[0][2], sqrt[3][1], sqrt[3][2]), (0, 64, 1024, 9216))


@unittest.skipUnless(HAS_COCO, 'needs pycocotools')
class CocoTests(unittest.TestCase):
    def test_counts_cells_and_summary_check(self):
        import contextlib
        import io
        from pycocotools.coco import COCO
        data = gt_dataset()
        with tempfile.TemporaryDirectory() as tmp:
            ann = Path(tmp) / 'gt.json'
            ann.write_text(json.dumps(data))
            with contextlib.redirect_stdout(io.StringIO()):
                gt = COCO(str(ann))
            # every GT found exactly, plus one low-scored background box on image 1
            dets = [{'image_id': a['image_id'], 'category_id': a['category_id'], 'bbox': a['bbox'], 'score': 0.9}
                    for a in data['annotations']]
            dets.append({'image_id': 1, 'category_id': 1, 'bbox': [3000, 2000, 30, 30], 'score': 0.5})
            pred = Path(tmp) / 'pred.json'
            pred.write_text(json.dumps({'ids': [1, 2], 'results': dets}))
            out = size_class_ap.analyse(pred, gt, list(range(6)), [1, 2])
        native = out['systems']['native_coco']
        self.assertEqual(native['gt']['1'], {'small': 1, 'medium': 1, 'large': 0})
        self.assertEqual(native['gt']['2'], {'small': 0, 'medium': 1, 'large': 1})
        self.assertEqual(native['gt']['0'], {'small': 0, 'medium': 1, 'large': 0})
        self.assertAlmostEqual(native['cells']['2']['large']['ap50_95'], 1.0)
        self.assertIsNone(native['cells']['1']['large']['ap50_95'])  # no GT there
        self.assertIsNone(native['cells']['3']['small']['ap50_95'])
        sqrt = out['systems']['r1280_sqrt']
        self.assertEqual(sqrt['gt']['1'], {'<8': 1, '8-16': 0, '16-32': 1, '32-96': 0, '>=96': 0})
        self.assertEqual(sqrt['gt']['2'], {'<8': 0, '8-16': 0, '16-32': 0, '32-96': 1, '>=96': 1})
        self.assertEqual(sqrt['gt']['0']['8-16'], 1)
        # analyse() raises unless the class means equal COCOeval's own summary; both COCO systems carry it
        self.assertEqual(set(out['systems']['r1280_coco']['coco_summary']), {'small', 'medium', 'large'})


if __name__ == '__main__':
    unittest.main()
