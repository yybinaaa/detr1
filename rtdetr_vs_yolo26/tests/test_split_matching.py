"""Detect true label/EXIF differences while accepting harmless numeric ordering changes."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
import freeze_split


class SplitMatchingTests(unittest.TestCase):
    def test_tiny_x_roundoff_does_not_misalign_different_y_boxes(self):
        a = [(1, .493408-.00000000000000005, .603678, .01709, .022461),
             (1, .493408, .158529, .024414, .024089)]
        b = [(1, .493408, .158529, .024414, .024089),
             (1, .493408, .603678, .01709, .022461)]
        self.assertIsNone(freeze_split.compare_labels(a, b))

    def test_duplicate_boxes_require_distinct_matches(self):
        a = [(0, .5, .5, .1, .1)] * 2
        b = [(0, .5, .5, .1, .1), (0, .7, .7, .1, .1)]
        self.assertIsNotNone(freeze_split.compare_labels(a, b))

    def test_actual_class_change_is_rejected(self):
        self.assertIsNotNone(freeze_split.compare_labels([(0, .5, .5, .1, .1)], [(1, .5, .5, .1, .1)]))

    def test_ambiguous_candidates_use_one_to_one_matching(self):
        t = freeze_split.TOLERANCE
        a = [(0, 0, .5, .1, .1), (0, t, .5, .1, .1)]
        b = [(0, .5*t, .5, .1, .1), (0, -t, .5, .1, .1)]
        self.assertIsNone(freeze_split.compare_labels(a, b))

    def test_exif_zero_is_accepted_but_real_rotation_is_rejected(self):
        for orientation, should_fail in ((0, False), (6, True)):
            with self.subTest(orientation=orientation), tempfile.TemporaryDirectory() as folder:
                data = Path(folder)
                (data/'images/train').mkdir(parents=True)
                (data/'labels/train').mkdir(parents=True)
                (data/'annotations').mkdir()
                exif = Image.Exif()
                exif[274] = orientation
                Image.new('RGB', (32, 24)).save(data/'images/train/x.jpg', exif=exif)
                (data/'labels/train/x.txt').write_text('0 0.5 0.5 0.25 0.25\n')
                record = {'categories': [{'id': 0, 'name': 'weld'}],
                          'images': [{'id': 1, 'file_name': 'x.jpg', 'width': 32, 'height': 24}],
                          'annotations': [{'id': 1, 'image_id': 1, 'category_id': 0,
                                           'bbox': [12, 9, 8, 6], 'area': 48}]}
                (data/'annotations/instances_train.json').write_text(json.dumps(record))
                with patch.object(common, 'DATA_ROOT', data):
                    result = freeze_split.inspect_split('train', {'path': str(data), 'train': 'images/train'}, True)
                self.assertEqual('exif_rotation' in result['problems'], should_fail)


if __name__ == '__main__':
    unittest.main()
