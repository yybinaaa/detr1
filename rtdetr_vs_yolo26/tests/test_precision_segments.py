"""quant/precision_segments.py: which RT-DETR part a TensorRT layer belongs to (#180; CPU only)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import precision_segments as ps  # noqa: E402


class SegmentTests(unittest.TestCase):
    def test_network_layer_names(self):
        cases = {
            '/model/backbone/res_layers.0/blocks.0/branch2a/conv/Conv': 'backbone',
            '/model/backbone/conv1/conv1_1/conv/Conv': 'backbone',
            '/model/encoder/input_proj.0/input_proj.0.0/Conv': 'encoder',
            '/model/encoder/encoder.0/layers.0/self_attn/MatMul': 'encoder',
            '/model/decoder/input_proj.1/input_proj.1.0/Conv': 'decoder',
            '/model/decoder/enc_output/enc_output.0/MatMul': 'decoder',
            '/model/decoder/decoder/layers.2/cross_attn/sampling_offsets/MatMul': 'decoder',
            '/model/decoder/enc_score_head/MatMul': 'heads',
            '/model/decoder/dec_bbox_head.2/layers.0/MatMul': 'heads',
            '/model/decoder/decoder/dec_score_head.1/MatMul': 'heads',
            '/model/decoder/decoder/query_pos_head/layers.1/MatMul': 'heads',
            '/postprocessor/TopK': None,
            'Constant_123': None,
            '': None,
            'Reformatting CopyNode for Input Tensor 0 to /model/backbone/conv1/conv1_1/conv/Conv': 'backbone',
        }
        for name, segment in cases.items():
            with self.subTest(name=name):
                self.assertEqual(ps.segment_of(name), segment)

    def test_engine_layer_names(self):
        self.assertEqual(ps.engine_layer_segment('/model/backbone/a/conv/Conv + /model/backbone/a/act/Relu'), 'backbone')
        self.assertEqual(ps.engine_layer_segment('/model/encoder/x/Add + /model/decoder/input_proj.0/input_proj.0.0/Conv'),
                         'mixed')
        self.assertEqual(ps.engine_layer_segment(
            '{ForeignNode[/model/decoder/decoder/layers.0/Add.../model/decoder/dec_bbox_head.0/layers.2/MatMul]}'), 'mixed')
        self.assertEqual(ps.engine_layer_segment(
            '{ForeignNode[/model/encoder/encoder.0/layers.0/self_attn/MatMul.../model/encoder/encoder.0/Add_2]}'),
            'encoder')
        self.assertEqual(ps.engine_layer_segment('/postprocessor/TopK + Constant_1'), None)

    def test_backbone_stages(self):
        cases = {
            '/model/backbone/conv1/conv1_1/conv/Conv': 'stem',
            '/model/backbone/MaxPool': 'stem',
            'Reformatting CopyNode for Input Tensor 0 to /model/backbone/conv1/conv1_1/conv/Conv': 'stem',
            '/model/backbone/res_layers.0/blocks.0/branch2a/conv/Conv': 'res2',
            '/model/backbone/res_layers.1/blocks.0/short/pool/AveragePool': 'res3',
            '/model/backbone/res_layers.2/blocks.1/Add': 'res4',
            '/model/backbone/res_layers.3/blocks.0/short/conv/conv/Conv': 'res5',
            '/model/encoder/input_proj.0/input_proj.0.0/Conv': None,
            '/postprocessor/TopK': None,
        }
        for name, stage in cases.items():
            with self.subTest(name=name):
                self.assertEqual(ps.stage_of(name), stage)
        self.assertEqual(ps.engine_layer_stage(
            '/model/backbone/res_layers.1/blocks.1/branch2b/conv/Conv + /model/backbone/res_layers.1/blocks.1/Add'), 'res3')
        self.assertEqual(ps.engine_layer_stage(
            '/model/backbone/res_layers.3/blocks.1/Add + /model/encoder/input_proj.2/input_proj.2.0/Conv'), 'res5')
        self.assertEqual(ps.engine_layer_stage(
            '/model/backbone/res_layers.0/blocks.1/Add + /model/backbone/res_layers.1/blocks.0/branch2a/conv/Conv'), 'mixed')
        self.assertEqual(ps.engine_layer_stage('/model/encoder/x/Add'), None)
        self.assertEqual(ps.check(['res3', 'stem', 'heads']), ['heads', 'stem', 'res3'])
        self.assertEqual(ps.artifact_tag('int8', ['res2', 'stem']), 'int8_fp16-stem-res2')
        with self.assertRaises(ValueError):
            ps.check(['backbone', 'res2'])

    def test_activation_fake_quant_rewires_every_consumer(self):
        try:
            import onnx
            from onnx import TensorProto, helper
        except ImportError:
            self.skipTest('onnx not installed')
        from quant import onnx_fakequant
        x = helper.make_tensor_value_info('images', TensorProto.FLOAT, [1, 1, 4, 4])
        y1 = helper.make_tensor_value_info('y1', TensorProto.FLOAT, [1, 1, 3, 3])
        y2 = helper.make_tensor_value_info('y2', TensorProto.FLOAT, [1, 1, 3, 3])
        nodes = [helper.make_node('Relu', ['images'], ['a'], name='/model/backbone/conv1/conv1_1/act/Relu'),
                 helper.make_node('Relu', ['a'], ['b'], name='/model/backbone/conv1/conv1_2/act/Relu'),
                 helper.make_node('MaxPool', ['b'], ['p'], name='/model/backbone/MaxPool', kernel_shape=[2, 2]),
                 helper.make_node('Relu', ['p'], ['y1'], name='/model/backbone/res_layers.0/x'),
                 helper.make_node('Neg', ['p'], ['y2'], name='/model/backbone/res_layers.0/short')]
        model = helper.make_model(helper.make_graph(nodes, 'g', [x], [y1, y2]),
                                  opset_imports=[helper.make_opsetid('', 13)])
        renamed = onnx_fakequant.insert_activation_fake_quant(model, {'images': 0.01, 'a': 0.02, 'b': 0.03, 'p': 0.04})
        onnx.checker.check_model(model)
        readers = {}
        for node in model.graph.node:
            for name in node.input:
                readers.setdefault(name, []).append(node.name)
        for name in ('images', 'a', 'b', 'p'):
            self.assertEqual(readers[name], [f'{name}__fq_Q'])
        self.assertEqual(sorted(readers[renamed['p']]), ['/model/backbone/res_layers.0/short', '/model/backbone/res_layers.0/x'])
        self.assertEqual(readers[renamed['a']], ['/model/backbone/conv1/conv1_2/act/Relu'])
        order = [n.name for n in model.graph.node]
        self.assertLess(order.index('images__fq_DQ'), order.index('/model/backbone/conv1/conv1_1/act/Relu'))
        self.assertLess(order.index('p__fq_DQ'), order.index('/model/backbone/res_layers.0/x'))

    def test_fake_quant_weight(self):
        import numpy as np
        w = np.array([[[[1.0, -0.5]]], [[[0.01, 0.0]]], [[[0.0, 0.0]]]], dtype=np.float32)
        q = ps.fake_quant_weight(w)
        self.assertEqual(q.shape, w.shape)
        self.assertAlmostEqual(float(q[0, 0, 0, 0]), 1.0, places=6)
        self.assertAlmostEqual(float(q[0, 0, 0, 1]), -64 / 127, places=6)
        self.assertAlmostEqual(float(q[1, 0, 0, 0]), 0.01, places=6)
        self.assertTrue(np.all(q[2] == 0))

    def test_stem_weight_stats(self):
        import numpy as np
        from quant import stem_weight_stats as sws
        exact = np.array([[[[1.0, -1.0]]], [[[0.5, 0.5]]]])
        stats = sws.weight_stats(exact)
        self.assertEqual(stats['sqnr_db'], float('inf'))
        self.assertAlmostEqual(stats['crest_mean'], 1.0)
        self.assertAlmostEqual(stats['absmax_ratio'], 1.0 / 0.75)
        rng = np.random.default_rng(0)
        w = rng.standard_normal((8, 3, 3, 3))
        w[0, 0, 0, 0] = 40.0  # one outlier: channel 0 rounds coarsely
        base, scaled = sws.weight_stats(w), sws.weight_stats(w * np.arange(1, 9).reshape(-1, 1, 1, 1))
        self.assertGreater(base['crest_max'], 5.0)
        self.assertLess(sws.weight_stats(w)['sqnr_db'], sws.weight_stats(w[1:])['sqnr_db'])
        self.assertAlmostEqual(base['crest_mean'], scaled['crest_mean'], places=9)  # per-channel scale invariant

    def test_stem_noise_has_the_requested_relative_size_per_channel(self):
        import numpy as np
        from quant import stem_noise
        rng = np.random.default_rng(1)
        w = rng.standard_normal((4, 32, 3, 3)) * np.array([1.0, 10.0, 0.1, 3.0]).reshape(-1, 1, 1, 1)
        noise = stem_noise.channel_noise(w, 30.0, np.random.default_rng(2))
        for c in range(4):
            snr = 10 * np.log10(np.sum(w[c] ** 2) / np.sum(noise[c] ** 2))
            self.assertAlmostEqual(snr, 30.0, delta=1.0)
        same = stem_noise.channel_noise(w, 30.0, np.random.default_rng(2))
        self.assertTrue(np.array_equal(noise, same))
        self.assertEqual(stem_noise.snr_tag(30.0), '30')
        self.assertEqual(stem_noise.snr_tag(27.5), '27p5')

    def test_input_segment(self):
        self.assertEqual(ps.check(['stem', 'input']), ['input', 'stem'])
        self.assertEqual(ps.artifact_tag('int8', ['input']), 'int8_fp16-input')
        self.assertIsNone(ps.segment_of('images'))

    def test_scale_round_trip_and_override(self):
        scale = 0.0123
        self.assertAlmostEqual(ps.decode_scale(ps.encode_scale(scale)), scale, places=7)
        self.assertAlmostEqual(ps.decode_scale('3f800000'), 1.0)
        text = 'TRT-100300-EntropyCalibration2\nimages: 3c010204\n/model/backbone/conv1/conv1_1/act/Relu_output_0: ' \
               '3d000000\n/model/encoder/x: 3e000000\n'
        scales = ps.read_calibration_scales(text)
        self.assertAlmostEqual(scales['/model/backbone/conv1/conv1_1/act/Relu_output_0'], 0.03125)
        name = '/model/backbone/conv1/conv1_1/act/Relu_output_0'
        out, replaced = ps.override_calibration_cache(text, {name: 12.7})
        self.assertAlmostEqual(ps.read_calibration_scales(out)[name], 0.1, places=6)
        self.assertEqual(ps.read_calibration_scales(out)['/model/encoder/x'], scales['/model/encoder/x'])
        self.assertIn('/model/encoder/x: 3e000000', out)
        self.assertAlmostEqual(replaced[name][0], 0.03125)
        with self.assertRaises(ValueError):
            ps.override_calibration_cache(text, {'/model/backbone/missing': 1.0})
        with self.assertRaises(ValueError):
            ps.override_calibration_cache(text, {name: 0.0})

    def test_filter_calibration_cache(self):
        text = 'TRT-100300-EntropyCalibration2\nimages: 3c010a14\n/model/backbone/a/Conv_output_0: 3d8f0000\n' \
               '(Unnamed Layer* 12) [ElementWise]_output: 3e000000\n\n'
        out, kept, dropped = ps.filter_calibration_cache(text, {'/model/backbone/a/Conv_output_0', 'absent'})
        self.assertEqual(out, 'TRT-100300-EntropyCalibration2\nimages: 3c010a14\n'
                              '(Unnamed Layer* 12) [ElementWise]_output: 3e000000\n')
        self.assertEqual((kept, dropped), (['images', '(Unnamed Layer* 12) [ElementWise]_output'],
                                           ['/model/backbone/a/Conv_output_0']))
        with self.assertRaises(ValueError):
            ps.filter_calibration_cache('images: 3c010a14\n', set())

    def test_tags(self):
        self.assertEqual(ps.artifact_tag('int8', []), 'int8')
        self.assertEqual(ps.artifact_tag('fp16', None), 'fp16')
        self.assertEqual(ps.artifact_tag('int8', ['heads', 'backbone']), 'int8_fp16-backbone-heads')
        self.assertEqual(ps.check(['decoder', 'encoder']), ['encoder', 'decoder'])
        with self.assertRaises(ValueError):
            ps.artifact_tag('fp16', ['backbone'])
        with self.assertRaises(ValueError):
            ps.check(['neck'])
        with self.assertRaises(ValueError):
            ps.check(['heads', 'heads'])


if __name__ == '__main__':
    unittest.main()
