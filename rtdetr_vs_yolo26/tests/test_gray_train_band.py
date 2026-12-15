from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_train_band as band


class TrainBandTests(unittest.TestCase):
    def test_roles_and_domains(self):
        self.assertEqual(band.PLANS, {'p86': 'p83', 'p87': 'p84', 'p88': 'p85'})
        self.assertEqual(band.ROLES, 'FB')

    def test_boundary_pixels_pass_through(self):
        for x in ([9, 11], [8, 12], [27, 27]):
            pixels, gain = band.adjust(x, [1., 2.])
            self.assertEqual(gain, 1.)
            self.assertEqual(pixels.tolist(), x)
            self.assertEqual(pixels.dtype, np.uint8)
        with self.assertRaises(ValueError):
            band.adjust([0., 1.], [1., .5])

    def test_limits_and_saturation(self):
        self.assertEqual(band.adjust([9, 11], [7, 8])[0].tolist(), [8, 12])
        self.assertEqual(band.adjust([2, 18], [1, 2])[0].tolist(), [6, 14])
        self.assertEqual(band.adjust([0, 127, 254], [220, 230])[0].tolist(), [0, 127, 255])

    def test_drop_all_detections_on_changed_image(self):
        before = [{'image_id': 3}, {'image_id': 5}]
        self.assertEqual(band.substitute(before, [3, 5], {3: []}), [{'image_id': 5}])
        self.assertEqual(before[0], {'image_id': 3})

    def test_cache_binding(self):
        x = dict(binding='v1', ids=[1], results=[], elapsed_ms=[2.])
        self.assertEqual(band.checked_packet(x, [1], 'v1', {3}), ({1: []}, 2.))
        with self.assertRaises(ValueError):
            band.checked_packet(x, [2], 'v1', {3})
        with self.assertRaises(ValueError):
            band.checked_packet(x, [1], 'v2', {3})
        x['results'].append(dict(image_id=2, category_id=3))
        with self.assertRaises(ValueError):
            band.checked_packet(x, [1], 'v1', {3})

    def test_paired_denominators(self):
        d = np.array([[[1, -1], [0, 1]], [[-1, 0], [-2, 3]]])
        w = np.array([[1, 1], [2, 0]])
        rates = band.compare(d, w, np.array([5, 4]))
        np.testing.assert_allclose(rates, [[[0, -.5], [-40, 2]], [[50, -1], [0, 1]]])


if __name__ == '__main__':
    unittest.main()
