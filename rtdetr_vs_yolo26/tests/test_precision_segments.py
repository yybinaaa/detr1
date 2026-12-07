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

    def test_bias_correction(self):
        # #193: delta = eps E[x]; on a constant image every output position of the rounded convolution is off by
        # exactly delta (no padding), and apply_deltas moves the bias (or the BN beta) by -delta.
        import numpy as np
        try:
            import onnx
            from onnx import TensorProto, helper, numpy_helper
        except ImportError:
            self.skipTest('onnx not installed')
        from quant import bias_correction as bc
        rng = np.random.default_rng(0)
        w = rng.standard_normal((4, 3, 3, 3))
        k = np.array([1.0, 2.0, 0.5, 3.0])
        eps = bc.weight_error(w, k)
        folded = w * k.reshape(-1, 1, 1, 1)
        self.assertTrue(np.allclose(eps, ps.fake_quant_weight(folded) - folded))
        mu = np.array([0.4, 0.4, 0.4])  # grey image
        delta = bc.output_shift(eps, mu)
        self.assertTrue(np.allclose(delta, (eps * mu.reshape(1, 3, 1, 1)).sum(axis=(1, 2, 3))))
        with self.assertRaises(ValueError):
            bc.output_shift(eps, np.ones(2))
        conv = helper.make_node('Conv', ['/model/backbone/conv1/conv1_1/conv/Conv_input', 'W', 'B'], ['y'],
                                name='/model/backbone/conv1/conv1_1/conv/Conv', kernel_shape=[3, 3])
        bn = helper.make_node('BatchNormalization', ['y', 'g', 'beta', 'm', 'v'], ['z'], name='bn', epsilon=1e-5)
        inits = [numpy_helper.from_array(w.astype(np.float32), 'W'), numpy_helper.from_array(np.zeros(4, np.float32), 'B'),
                 numpy_helper.from_array((k * np.sqrt(1 + 1e-5)).astype(np.float32), 'g'),
                 numpy_helper.from_array(np.full(4, 0.1, np.float32), 'beta'),
                 numpy_helper.from_array(np.zeros(4, np.float32), 'm'), numpy_helper.from_array(np.ones(4, np.float32), 'v')]
        graph = helper.make_graph([conv, bn], 'g', [helper.make_tensor_value_info(conv.input[0], TensorProto.FLOAT, [1, 3, 8, 8])],
                                  [helper.make_tensor_value_info('z', TensorProto.FLOAT, [1, 4, 6, 6])], inits)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
        found, scale = bc.fold_scale(model, conv)
        self.assertEqual(found.name, 'bn')
        self.assertTrue(np.allclose(scale, k, rtol=1e-6))
        bc.apply_deltas(model, {conv.name: delta})
        beta = numpy_helper.to_array(next(t for t in model.graph.initializer if t.name == 'beta'))
        self.assertTrue(np.allclose(beta, 0.1 - delta, atol=1e-6))
        self.assertTrue(np.allclose(numpy_helper.to_array(next(t for t in model.graph.initializer if t.name == 'B')), 0))
        means_model, names = bc.with_input_means(model, [conv])
        onnx.checker.check_model(means_model)
        self.assertEqual(list(names), [conv.input[0]])

    def test_stem_normalize_is_exact_in_fp32(self):
        # #194: every mean/scale mode rewrites a toy stem (conv-BN-ReLU, conv-ReLU, conv-ReLU, max pool) into a graph
        # with the same output, on a dark low-contrast image and a bright one; padding included.
        import numpy as np
        try:
            import onnx
            import onnxruntime as ort
            from onnx import TensorProto, helper, numpy_helper
        except ImportError:
            self.skipTest('onnx / onnxruntime not installed')
        from quant import stem_normalize as sn
        rng = np.random.default_rng(3)
        p = '/model/backbone/conv1/'
        inits, nodes = [], []

        def add(name, value):
            inits.append(numpy_helper.from_array(np.asarray(value, np.float32), name))
            return name

        nodes.append(helper.make_node('Conv', ['images', add('w1', rng.standard_normal((4, 3, 3, 3))), add('b1', rng.standard_normal(4))],
                                      ['y1'], name=p + 'conv1_1/conv/Conv', strides=[2, 2], pads=[1, 1, 1, 1]))
        nodes.append(helper.make_node('BatchNormalization', ['y1', add('g', rng.uniform(0.5, 2, 4)), add('be', rng.standard_normal(4)),
                                      add('mn', rng.standard_normal(4)), add('vr', rng.uniform(0.5, 2, 4))], ['z1'], name=p + 'conv1_1/norm/BN'))
        nodes.append(helper.make_node('Relu', ['z1'], ['a1'], name=p + 'conv1_1/act/Relu'))
        nodes.append(helper.make_node('Conv', ['a1', add('w2', rng.standard_normal((4, 4, 3, 3))), add('b2', rng.standard_normal(4))],
                                      ['y2'], name=p + 'conv1_2/conv/Conv', pads=[1, 1, 1, 1]))
        nodes.append(helper.make_node('Relu', ['y2'], ['a2'], name=p + 'conv1_2/act/Relu'))
        nodes.append(helper.make_node('Conv', ['a2', add('w3', rng.standard_normal((6, 4, 3, 3)))],
                                      ['y3'], name=p + 'conv1_3/conv/Conv', pads=[1, 1, 1, 1]))
        nodes.append(helper.make_node('Relu', ['y3'], ['a3'], name=p + 'conv1_3/act/Relu'))
        nodes.append(helper.make_node('MaxPool', ['a3'], ['out'], name='/model/backbone/MaxPool', kernel_shape=[3, 3],
                                      strides=[2, 2], pads=[1, 1, 1, 1]))
        nodes.append(helper.make_node('Identity', ['out'], ['model_output']))
        graph = helper.make_graph(nodes, 'stem', [helper.make_tensor_value_info('images', TensorProto.FLOAT, [1, 3, 16, 16])],
                                  [helper.make_tensor_value_info('model_output', TensorProto.FLOAT, [1, 6, 4, 4])], inits)
        base = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
        run = lambda m, x: ort.InferenceSession(m.SerializeToString(), providers=['CPUExecutionProvider']).run(None, {'images': x})[0]
        dark = (0.30 + 0.02 * rng.standard_normal((1, 3, 16, 16))).astype(np.float32)
        bright = rng.uniform(0, 1, (1, 3, 16, 16)).astype(np.float32)
        consts = {'mu': 0.4, 'sigma': 0.1}
        for mean in sn.MODES:
            for scale in sn.MODES:
                with self.subTest(mean=mean, scale=scale):
                    model, placeholders = sn.rewrite(base, mean, scale, consts)
                    onnx.checker.check_model(model)
                    self.assertEqual(len(placeholders), 3)
                    self.assertFalse([n for n in model.graph.node if n.op_type == 'BatchNormalization'])
                    for x in (dark, bright):
                        ref = run(base, x)
                        self.assertTrue(np.allclose(run(model, x), ref, rtol=1e-4, atol=1e-4 * np.abs(ref).max()))

        # #196: exercise multiple images in the same ORT session. A new session per image hides
        # the incorrect activations that can appear when ORT reuses a memory pattern.
        from unittest.mock import patch
        providers = ['CPUExecutionProvider']
        images = (dark, bright, bright, dark)
        with patch.dict(sn.pipeline.PREPROCESS, {'rtdetr': lambda image: (image, None, None)}):
            for mean, scale in (('image', 'none'), ('none', 'image')):
                with self.subTest(reused_session=(mean, scale)):
                    variant, _ = sn.rewrite(base, mean, scale, consts)
                    self.assertLessEqual(sn.equivalence(base, variant, images, providers)['max_rel'], 1e-4)
                    errors = sn.stage_errors(base, variant, images, providers)['stages']
                    for stage, error in errors.items():
                        self.assertLessEqual(error['max_rel'], 1e-4, stage)

        self.assertEqual(sn.tag_of('image', 'image', True), 'stemnorm-iib')
        self.assertEqual(sn.tag_of('none', 'static', False), 'stemnorm-ns')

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
