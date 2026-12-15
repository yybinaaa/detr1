from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_stem_guard as g


CACHE = ('TRT-101303-EntropyCalibration2\nimages: 3c029292\n'
         '/model/backbone/conv1/conv1_1/conv/Conv_output_0: 3c87dc1c\n'
         '/model/backbone/res_layers.0/blocks.0/conv/Conv_output_0: 3c123456\n')


class GuardTests(unittest.TestCase):
    def test_plans_and_order(self):
        self.assertEqual(g.PLANS, {'p106': ('p103', 'p53'), 'p107': ('p104', 'p54'), 'p108': ('p105', 'p55')})
        self.assertEqual(g.JOBS, ['B42', 'F42', 'B43', 'F43', 'B44', 'F44'])
        self.assertEqual(g.TAG, 'int8_fp16-stem')

    def test_keeps_input_and_residual_bytes(self):
        text, kept, dropped = g.filtered(CACHE)
        self.assertEqual((kept, dropped), (2, 1))
        self.assertEqual(text, ''.join(z for z in CACHE.splitlines(True) if 'conv1' not in z))

    def test_missing_stem_is_rejected(self):
        with self.assertRaises(ValueError):
            g.filtered(CACHE.replace('/conv1/', '/other/'))

    def test_input_must_remain(self):
        with self.assertRaises(ValueError):
            g.filtered(CACHE.replace('images:', 'wrong:'))

    def test_repeated_tensor_is_rejected(self):
        with self.assertRaises(ValueError):
            g.filtered(CACHE + 'images: 3c029292\n')

    def test_report_never_creates_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                g.prepare(root / 'new', root, root / 'cache', 'report')
            self.assertFalse((root / 'new').exists())

    def test_partial_build_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(g.shift.p1, 'invoke') as invoke:
            q = Path(tmp) / 'quant'
            q.mkdir()
            (q / (g.TAG + '.engine')).write_bytes(b'partial')
            with self.assertRaises(ValueError):
                g.build_guard(q.parent, {}, {}, q / 'int8_base.cache', {}, 'run')
            invoke.assert_not_called()

    def test_low_space_stops_new_write(self):
        with patch.object(g.shutil, 'disk_usage') as usage:
            usage.return_value.free = 16 * 2**30
            with self.assertRaises(ValueError):
                g.space()

    def test_invalid_prediction_is_rejected(self):
        bad = dict(image_id=8, category_id=1, score=.9, bbox=[0, 0, 1, 1])
        with self.assertRaises(ValueError):
            g.measure([bad], [7], [1], {}, [], [], 0)
