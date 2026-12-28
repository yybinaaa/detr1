from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_weld_contrast as c


class WeldContrastTests(unittest.TestCase):
    def test_original_rgb_mean_and_rounding(self):
        a = np.array([[[0, 2, 44], [20, 255, 83]], [[100, 200, 123], [42, 180, 200]]], dtype=np.uint8)
        im = Image.fromarray(a)
        for factor in c.gpu.LEVELS.values():
            y = c.gpu.scaled(im, factor)
            np.testing.assert_array_equal(np.asarray(y), np.rint(a*factor+(1-factor)*a.mean()))
            c.gpu.verify_pixels(im, y, factor)
            with self.assertRaises(ValueError):
                c.gpu.verify_pixels(im, im, factor)
        np.testing.assert_array_equal(np.asarray(im), a)
        with self.assertRaises(ValueError):
            c.gpu.scaled(im, .25)

    def test_exact_roundtrip_and_ties(self):
        rows = [dict(image_id=4, category_id=k, score=.9, bbox=[.3, 1., 2., 4.]) for k in [2, 1]]
        self.assertEqual(c.unpack(c.gpu.as_array(rows), [4, 8]), rows)
        self.assertEqual(c.unpack(c.gpu.as_array([]), [4]), [])
        with self.assertRaises(ValueError):
            c.unpack(c.gpu.as_array(rows*151), [4])

    def test_invalid_stream(self):
        x = np.array([[4., 0., .8, .1, 3., 2., 2.], [4., 1., .5, 5., 6., 7., 8.]])
        for j, bad in [(0, 5.), (1, -1.), (1, 1.5), (2, .99), (2, .0001), (3, np.nan), (5, -1.)]:
            y = x.copy()
            y[1, j] = bad
            with self.assertRaises(ValueError):
                c.unpack(y, [4])

    def test_paired_effect_not_absolute_improvement(self):
        baseline = [np.full((2001, 7, 3), x) for x in [51., 50., 50.1]*3]
        changed = [np.full((2001, 7, 3), x) for x in [48., 46., 47.]*3]
        a, b = c.panels(baseline), c.panels(changed)
        d = c.paired_change(a, b)
        np.testing.assert_allclose(d['mixed_int8'], .9)
        np.testing.assert_allclose(d['mixed'], -3.1)
        b['mixed_int8'] += 1.
        with self.assertRaisesRegex(ValueError, 'Interaction'):
            c.paired_change(a, b)

    def test_replay_rejects_changed_inputs(self):
        data = []
        for j in range(9):
            score = np.full((2001, 7, 3), float(j))
            data.append((dict(native=score, c075=score*.9, c050=score*.8),
                         dict(index=j, pixels=dict(c075='one', c050='two'))))
        with redirect_stdout(StringIO()):
            parent = dict(paired_ap=c.weld.summarize([row['native'] for row, _ in data]))
            ans = c.summarize(data, parent)
        np.testing.assert_allclose(ans['relative_to_native']['c050']['mixed_int8']['point'], -.2)
        with self.assertRaisesRegex(ValueError, 'Original'):
            c.summarize(data, dict(paired_ap={}))
        data[2][1]['pixels']['c050'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'pixels'):
            c.summarize(data, parent)

    def test_plan_and_nonwriting_report(self):
        out = StringIO()
        with redirect_stdout(out):
            c.process('plan', None, False)
        self.assertEqual(out.getvalue().splitlines(), [name+' weld' for name in [*c.NAMES, c.SUMMARY]])
        self.assertEqual(len(set(c.NAMES)), 9)
        with patch.dict(c.os.environ, {'CUDA_VISIBLE_DEVICES': '0'}), self.assertRaises(ValueError):
            c.process('report', None, False)

    def test_no_second_inference_when_cache_exists(self):
        with patch.object(c, 'read', return_value=dict(parent_sha256=c.PARENT_SHA, phase=c.PHASE,
                                                      jobs=[{}], images=[])), \
                patch.object(c, 'cache') as path, patch.object(c, 'load', side_effect=ValueError('corrupt')), \
                patch.object(c.gpu, 'space'), patch.object(c.subprocess, 'run') as launch:
            path.return_value.is_symlink.return_value = False
            path.return_value.parent.is_symlink.return_value = False
            path.return_value.exists.return_value = True
            with self.assertRaisesRegex(ValueError, 'corrupt'):
                c.one_engine(0)
            launch.assert_not_called()


if __name__ == '__main__':
    unittest.main()
