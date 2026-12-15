import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_band_ap as bap


class BandAPTests(unittest.TestCase):
    def test_bindings(self):
        self.assertEqual(bap.PLANS, {'p90': ('p86', 'p56'), 'p91': ('p87', 'p57'), 'p92': ('p88', 'p58')})
        self.assertEqual(bap.ap.AUDIT, (0, 999, 1999))

    def streams(self):
        x = np.linspace(-1., 1., bap.ap.DRAWS + 1)
        x[0] = 0.
        data = {}
        for role in 'FB':
            for seed in (42, 43, 44):
                for tag in ('fp16', 'int8'):
                    for view in ('native', 'shifted'):
                        baseline = 50 + x * (seed - 38)
                        delta = x + (role == 'B') * (tag == 'int8') * (view == 'shifted') * (seed - 41)
                        data[role, seed, tag, view] = baseline, baseline + delta
        return data

    def test_paired_differences_cancel_shared_variation(self):
        out = bap.summarize(self.streams())
        for role in ('B', 'B-F'):
            self.assertEqual(out[role]['gap']['shifted']['gain']['by_seed'], [1., 2., 3.])
            self.assertEqual(out[role]['gap']['interaction']['mean'], 2.)
            np.testing.assert_allclose(out[role]['gap']['interaction']['percentile_95'], [2., 2.])
        self.assertGreater(out['B']['int8']['shifted']['gain']['percentile_95'][1], 2.)
        np.testing.assert_allclose(out['F']['gap']['native']['gain']['percentile_95'], [0., 0.])

    def test_incomplete_and_invalid_streams(self):
        streams = self.streams()
        item = streams.pop(('F', 43, 'int8', 'shifted'))
        with self.assertRaises(ValueError):
            bap.summarize(streams)
        item[1][-1] = np.nan
        streams['F', 43, 'int8', 'shifted'] = item
        with self.assertRaises(ValueError):
            bap.summarize(streams)

    def test_replay_includes_last_draw_and_full_count(self):
        vals = np.full(bap.ap.DRAWS, 25.)
        with patch.object(bap.ap.stats, 'sample_ap', return_value=.25):
            bap.validate(None, [0, 1], 25., 25., vals)
            with self.assertRaises(ValueError):
                bap.validate(None, [0, 1], 26., 25., vals)
            vals[-1] = 24.
            with self.assertRaises(ValueError):
                bap.validate(None, [0, 1], 25., 25., vals)

    def test_read_only_cache_binding(self):
        with TemporaryDirectory() as temp:
            target = Path(temp) / 'draws.npz'
            with self.assertRaises(ValueError):
                bap.cached(target, 'missing', None, [7, 8], 'report')
            vals = np.arange(bap.ap.DRAWS, dtype=float) / 100.
            np.savez(target, signature='valid', scores=vals,
                     sha256=hashlib.sha256(vals.tobytes()).hexdigest())
            untouched = target.read_bytes()
            np.testing.assert_array_equal(bap.cached(target, 'valid', None, [7, 8], 'report'), vals)
            with self.assertRaises(ValueError):
                bap.cached(target, 'wrong', None, [7, 8], 'run')
            self.assertEqual(target.read_bytes(), untouched)


if __name__ == '__main__':
    unittest.main()
