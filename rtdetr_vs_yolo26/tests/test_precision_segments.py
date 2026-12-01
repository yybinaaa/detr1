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
