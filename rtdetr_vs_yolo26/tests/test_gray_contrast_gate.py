from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_contrast_gate as gate


class GateTests(unittest.TestCase):
    def test_mapping_and_two_directions(self):
        self.assertEqual(gate.PLANS, {'p80': 'p70', 'p81': 'p71', 'p82': 'p72'})
        labels = np.arange(10) % 5
        for order in (1., -1.):
            x = np.array([[1.] * 10, [2.] * 10]) * order
            z = gate.decisions(x, labels, np.ones((3, 10), dtype=int))
            self.assertFalse(z[:, 0].any())
            self.assertTrue(z[:, 1].all())

    def test_tie_selects_native_and_other_view_does_not_set_gate(self):
        labels = np.arange(10) % 5
        x = np.array([[0.] * 10, [2.] * 10])
        x[0, 0] = 1.
        w = np.ones((1, 10), dtype=int)
        self.assertFalse(gate.decisions(x, labels, w)[0, 0, 0])
        x[1, 0] = -1000.
        x[:, 5] = -500.
        self.assertFalse(gate.decisions(x, labels, w)[0, 0, 0])
        x[0, 0] = 1.1
        self.assertTrue(gate.decisions(x, labels, w)[0, 0, 0])

    def test_image_multiplicity_matches_explicit_training_copies(self):
        rng = np.random.default_rng(811)
        labels = np.arange(25) % 5
        w = np.stack([rng.multinomial(25, [1 / 25] * 25) for _ in range(10)])
        x = rng.normal(size=(2, 25))
        chosen = gate.decisions(x, labels, w)
        for i, freq in enumerate(w):
            for j in range(25):
                copies = np.repeat(x, freq * (labels != labels[j]), axis=1)
                for v in range(2):
                    d = np.abs(copies.mean(1) - x[v, j])
                    self.assertEqual(chosen[i, v, j], d[1] < d[0])

    def test_invalid_gate_inputs(self):
        with self.assertRaisesRegex(ValueError, 'Empty'):
            gate.decisions(np.ones((2, 5)), np.arange(5), np.zeros((1, 5)))
        with self.assertRaisesRegex(ValueError, 'Invalid'):
            gate.decisions(np.full((2, 5), np.nan), np.arange(5), np.ones((1, 5)))

    def test_routed_counts_match_direct_and_limit_cases(self):
        rng = np.random.default_rng(812)
        rows = [{i: ([(float(rng.integers(0, 10)) / 10, rng.choice(['fp', 'tp']), 1)
                      for _ in range(i % 8)], {}) for i in range(25)} for _ in range(2)]
        streams = list(map(gate.cut.Ranked, rows))
        labels = np.arange(25) % 5
        w = np.stack([rng.multinomial(25, [1 / 25] * 25) for _ in range(20)])
        z = gate.decisions(rng.normal(size=(2, 25)), labels, w)
        got = gate.compute(streams, labels, w, z)
        self.assertTrue(np.array_equal(gate.replay(rows, labels, w, z), got))
        refs = gate.refit.compute(streams, labels, w)
        self.assertTrue(np.all(got >= refs[:, 1]))
        z.fill(False)
        self.assertTrue(np.array_equal(gate.compute(streams, labels, w, z), refs[:, 0]))
        z[:, 1] = True
        self.assertTrue(np.array_equal(gate.compute(streams, labels, w, z), refs[:, 2]))

    def test_paired_comparisons(self):
        block = np.zeros((2001, 4, 2, 2), dtype=np.int64)
        block[:, :, :, 0] = np.arange(2001)[:, None, None]
        block[:, 2, 1] += [4, 2]
        block[:, 3, 1] += [3, 1]
        data = {(a, s, t): block for a in gate.ap.ROLES for s in gate.ap.SEEDS for t in gate.ap.TAGS}
        cell = gate.summarize(data, np.full((2001, 2), [2., 4.]))['int8']['B']['shifted']
        self.assertEqual(cell['vs_locked']['percentile_95'], [[1.5, .25]] * 2)
        self.assertEqual(cell['vs_specific']['point'], [-.5, -.25])


if __name__ == '__main__':
    unittest.main()
