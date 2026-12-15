import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import gray_split as gray, precision_audit as audit, precision_segments as ps


class GraySplitTests(unittest.TestCase):
    def test_allocations_separate_integer_rounding_from_dc(self):
        w = np.zeros((1, 3, 3, 3), dtype=np.float32)
        w[0, 0, 0, :] = [381, 1.4, 1.4]
        expected = {'equal': [381, 0, 0], 'integer': [381, 1, 1], 'dc': [381, 2, 1]}
        for mode, codes in expected.items():
            with self.subTest(mode=mode):
                y = gray.redistribute(w, mode)
                np.testing.assert_allclose(y.sum(1), w.sum(1), atol=1e-6)
                np.testing.assert_allclose(ps.fake_quant_weight(y).sum(1)[0, 0], codes)
                if mode == 'equal':
                    np.testing.assert_array_equal(y[:, 0], y[:, 2])
        np.testing.assert_array_equal(gray.redistribute(w), gray.redistribute(w, 'dc'))

    def test_distinct_tags_for_matched_corrections(self):
        self.assertEqual(gray.variant_tag('dc', 'backbone'), 'gray-split-backbone')
        self.assertEqual(gray.variant_tag('dc', 'stem'), 'gray-split-bc')
        self.assertEqual(len(set(gray.TAGS)), 13)
        for mode in ['equal', 'integer']:
            self.assertIn(gray.variant_tag(mode), gray.TAGS)
            self.assertEqual(gray.variant_tag(mode, 'backbone'), f'gray-{mode}-backbone')
            self.assertEqual(gray.variant_tag(mode, 'stem'), f'gray-{mode}-bc')
        with self.assertRaises(ValueError):
            gray.redistribute(np.zeros((1, 3, 3, 3), np.float32), 'bad')

    def test_gray_equivalence_and_dc_grid(self):
        w = np.random.default_rng(21).normal(size=(64, 3, 3, 3)).astype(np.float32)
        w[0] = 0
        w[1, 1], w[1, 2] = -w[1, 0], 0
        saved = w.copy()
        y = gray.redistribute(w)
        np.testing.assert_array_equal(w, saved)
        np.testing.assert_allclose(y.astype(float).sum(1), w.astype(float).sum(1), rtol=2e-6, atol=1e-7)
        np.testing.assert_array_equal(y[:2], 0)
        k = w.astype(float).sum(1)
        step = abs(k).max((1, 2)) / 381.
        q = ps.fake_quant_weight(y)
        dc = (q.astype(float).sum(1) - k).sum((1, 2))
        self.assertTrue((abs(dc) <= step * .5 + 3e-6).all())

    def test_reject_invalid_weights(self):
        for w in [np.zeros((3, 1, 3, 3), np.float32), np.full((1, 3, 3, 3), np.nan, np.float32)]:
            with self.assertRaises(ValueError):
                gray.redistribute(w)

    def test_color_input(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / 'im.png'
            Image.new('RGB', (2, 2), (7, 7, 7)).save(p)
            self.assertEqual(gray.require_grayscale([p]), 1)
            Image.new('RGB', (2, 2), (7, 7, 8)).save(p)
            with self.assertRaises(ValueError):
                gray.require_grayscale([p])
            with self.assertRaises(ValueError):
                gray.require_grayscale([])

    def test_onnx_preserves_topology_and_bias(self):
        try:
            import onnx
        except ImportError:
            self.skipTest('ONNX unavailable')
        h, arr = onnx.helper, onnx.numpy_helper
        x = h.make_tensor_value_info('images', onnx.TensorProto.FLOAT, [1, 3, 8, 8])
        y = h.make_tensor_value_info('v3', onnx.TensorProto.FLOAT, [1, 3, 2, 2])
        nodes, initializers = [], []
        rng = np.random.default_rng(42)
        for i in (1, 2, 3):
            w = rng.normal(size=(3, 3, 3, 3)).astype(np.float32)
            initializers.extend([arr.from_array(w, f'w{i}'), arr.from_array(np.ones(3, np.float32), f'b{i}')])
            nodes.append(h.make_node('Conv', ['images' if i == 1 else f'v{i-1}', f'w{i}', f'b{i}'],
                                     [f'v{i}'], name=f'/model/backbone/conv1/conv1_{i}/conv/Conv'))
        m = h.make_model(h.make_graph(nodes, 'stem', [x], [y], initializers))
        before = [t.SerializeToString() for t in m.graph.initializer]
        stats = gray.rewrite(m)
        onnx.checker.check_model(m)
        self.assertLess(stats['max_abs_kernel_delta'], 1e-6)
        self.assertEqual(before[1:], [t.SerializeToString() for t in m.graph.initializer][1:])
        self.assertEqual(len(m.graph.node), 3)


class InspectorTests(unittest.TestCase):
    @staticmethod
    def row(i, weight):
        return {'Name': f'/model/backbone/conv1/conv1_{i}/conv/Conv', 'LayerType': 'CaskConvolution',
                'Weights': {'Type': weight}, 'Inputs': [{'Format/Datatype': 'Int8'}],
                'Outputs': [{'Format/Datatype': 'Float'}]}

    def test_fail_closed(self):
        rows = [self.row(i, 'Int8') for i in (1, 2, 3)]
        audit.require_stem_weights(audit.inspect_convolutions({'Layers': rows}), 'Int8')
        for items in [rows[:2], rows + rows[:1], ['names only'], [self.row(1, 'Half')] + rows[1:]]:
            with self.assertRaises(ValueError):
                audit.require_stem_weights(audit.inspect_convolutions({'Layers': items}), 'Int8')
        self.assertEqual(audit.inspect_convolutions({'Layers': rows})['weight_counts'], {'Int8': 3})
