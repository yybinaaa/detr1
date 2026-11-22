"""Deployment probes without retraining: RT-DETR preprocessing variants (quant/pipeline.py, numpy/PIL/OpenCV,
no model or data) and training-free decoder truncation (predict_rtdetr.truncate, needs torch)."""
import importlib.util
import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from quant import pipeline  # noqa: E402

HAS_CV2 = importlib.util.find_spec('cv2') is not None
HAS_TORCH = importlib.util.find_spec('torch') is not None
CV2_VARIANTS = ('cv2_area', 'cv2_reduced2')


def smooth_image(w, h):
    """A smooth RGB test picture (gradients and low-frequency waves), so resampling filters agree closely."""
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    r = x * np.ones_like(y)
    g = y * np.ones_like(x)
    b = 0.5 + 0.4 * np.sin(6 * x) * np.cos(4 * y)
    return Image.fromarray((np.stack([r, g, b], -1) * 255).round().astype(np.uint8), 'RGB')


def encode(im, fmt, **kwargs):
    buf = io.BytesIO()
    im.save(buf, fmt, **kwargs)
    return buf.getvalue()


class VariantRegistryTests(unittest.TestCase):
    def test_default_is_the_training_transform(self):
        for family in ('rtdetr', 'yolo'):
            decode, transform, preprocess = pipeline.steps(family)
            self.assertIs(decode, pipeline.DECODE[family])
            self.assertIs(transform, pipeline.TRANSFORM[family])
            self.assertIs(preprocess, pipeline.PREPROCESS[family])
        self.assertEqual(pipeline.variant_tag('default'), '')
        self.assertEqual(pipeline.variant_tag('cv2_area'), '_pre-cv2_area')
        self.assertEqual(pipeline.VARIANTS, ('default', 'pil_draft', 'cv2_area', 'cv2_reduced2'))

    def test_variants_are_rtdetr_only(self):
        with self.assertRaises(ValueError):
            pipeline.steps('yolo', 'pil_draft')
        with self.assertRaises(ValueError):
            pipeline.steps('rtdetr', 'nearest')


class VariantOutputTests(unittest.TestCase):
    """Every variant gives the 1x3x1280x1280 [0, 1] RGB canvas, maps boxes back to the original size and stays
    close to the training transform on a smooth picture."""

    @classmethod
    def setUpClass(cls):
        cls.size = (4096, 3072)  # the most common validation size; draft decoding halves it
        cls.jpeg = encode(smooth_image(*cls.size), 'JPEG', quality=95)
        cls.reference = pipeline.TRANSFORM['rtdetr'](pipeline.DECODE['rtdetr'](cls.jpeg))

    def variants(self):
        return [v for v in pipeline.RTDETR_VARIANTS if HAS_CV2 or v not in CV2_VARIANTS]

    def test_canvas_meta_and_closeness(self):
        ref_x, ref_meta, ref_size = self.reference
        w, h = self.size
        self.assertEqual(ref_size, self.size)
        for variant in self.variants():
            with self.subTest(variant):
                decode, transform, _ = pipeline.steps('rtdetr', variant)
                x, meta, size = transform(decode(self.jpeg))
                self.assertEqual(x.shape, (1, 3, 1280, 1280))
                self.assertEqual(x.dtype, np.float32)
                self.assertTrue(x.flags['C_CONTIGUOUS'])
                self.assertGreaterEqual(float(x.min()), 0.0)
                self.assertLessEqual(float(x.max()), 1.0)
                self.assertEqual(size, (w, h))
                self.assertEqual(meta, ref_meta)
                self.assertLess(float(np.abs(x - ref_x).mean()), 0.02)
                corner = pipeline.canvas_to_original([[0, 0, 1280, 1280]], meta, w, h)
                self.assertTrue(np.allclose(corner, [[0, 0, w, h]]))

    def test_draft_decodes_at_half_resolution(self):
        im, original = pipeline.decode_rtdetr_draft(self.jpeg)
        self.assertEqual(original, self.size)
        self.assertEqual(im.size, (2048, 1536))  # never below the 1280 canvas
        portrait = encode(smooth_image(3024, 4032), 'JPEG', quality=90)
        im, original = pipeline.decode_rtdetr_draft(portrait)
        self.assertEqual((original, im.size), ((3024, 4032), (1512, 2016)))

    @unittest.skipUnless(HAS_CV2, 'needs OpenCV')
    def test_reduced_decode_is_half_size(self):
        img, original = pipeline.decode_rtdetr_cv2(self.jpeg, reduced=True)
        self.assertEqual(original, self.size)
        self.assertEqual(img.shape[:2], (1536, 2048))

    def test_png_draft_is_the_training_transform(self):
        png = encode(smooth_image(1600, 1200), 'PNG')
        ref_x, ref_meta, _ = pipeline.TRANSFORM['rtdetr'](pipeline.DECODE['rtdetr'](png))
        x, meta, size = pipeline.transform_rtdetr_decoded(pipeline.decode_rtdetr_draft(png))
        self.assertEqual((meta, size), (ref_meta, (1600, 1200)))
        self.assertTrue(np.array_equal(x, ref_x))

    @unittest.skipUnless(HAS_CV2, 'needs OpenCV')
    def test_exif_orientation_is_ignored_like_pil(self):
        exif = Image.Exif()
        exif[0x0112] = 6  # "rotate 90 CW" tag: PIL keeps the stored pixel layout, so must OpenCV
        data = encode(smooth_image(1600, 1200), 'JPEG', quality=90, exif=exif.tobytes())
        self.assertEqual(Image.open(io.BytesIO(data)).size, (1600, 1200))
        for variant in CV2_VARIANTS:
            with self.subTest(variant):
                decode, transform, _ = pipeline.steps('rtdetr', variant)
                _, meta, size = transform(decode(data))
                self.assertEqual(size, (1600, 1200))
                self.assertEqual(meta, [1280 / 1600, 1280 / 1200, 0.0, 0.0])

    def test_preprocess_reads_the_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'a.jpg'
            path.write_bytes(self.jpeg)
            for variant in self.variants():
                with self.subTest(variant):
                    decode, transform, preprocess = pipeline.steps('rtdetr', variant)
                    x, meta, size = preprocess(path)
                    y, meta2, size2 = transform(decode(self.jpeg))
                    self.assertTrue(np.array_equal(x, y))
                    self.assertEqual((meta, size), (meta2, size2))


class RunScriptTests(unittest.TestCase):
    def test_evaluate_names_truncated_outputs_like_predict(self):
        """run.sh evaluate builds the metrics name the same way predict_rtdetr.py names the predictions."""
        src = (HERE / 'run.sh').read_text()
        esf = src.index('tag="${tag}_esf${esf}"')
        layers = src.index('tag="${tag}_L${layers}"')
        queries = src.index('tag="${tag}_Q${queries}"')
        self.assertLess(esf, layers)
        self.assertLess(layers, queries)
        predict = (HERE / 'predict_rtdetr.py').read_text()
        self.assertLess(predict.index("tag += f'_esf{a.enc_score_fusion}'"),
                        predict.index('tag += truncation_tag(a.decoder_layers, a.num_queries)'))


class Post:
    def __init__(self, num_classes=6, num_top_queries=120):
        self.num_classes, self.num_top_queries = num_classes, num_top_queries


@unittest.skipUnless(HAS_TORCH, 'needs torch')
class TruncationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        sys.path.insert(0, str(HERE.parent / 'rtdetr_pytorch'))
        try:
            from src.zoo.rtdetr.rtdetr_decoder import RTDETRTransformer
        except Exception as error:  # the native model source is not importable here
            raise unittest.SkipTest(f'RT-DETR source: {error}')
        import predict_rtdetr
        cls.torch, cls.predict = torch, predict_rtdetr
        torch.manual_seed(0)
        cls.make = staticmethod(lambda: RTDETRTransformer(num_classes=6, hidden_dim=32, num_queries=60,
                                             feat_channels=[32, 32, 32], feat_strides=[8, 16, 32], num_levels=3,
                                             nhead=4, num_decoder_layers=3, dim_feedforward=64,
                                             num_denoising=0, eval_spatial_size=None))
        cls.feats = [torch.randn(2, 32, s, s) for s in (16, 8, 4)]

    def model(self):
        self.torch.manual_seed(1)

        class Detector(self.torch.nn.Module):
            def __init__(inner):
                super().__init__()
                inner.decoder = self.make()

            def forward(inner, feats):
                return inner.decoder(feats)
        return Detector().eval()

    def test_names(self):
        self.assertEqual(self.predict.truncation_tag(), '')
        self.assertEqual(self.predict.truncation_tag(2, 150), '_L2_Q150')
        self.assertEqual(self.predict.truncation_tag(None, 100), '_Q100')

    def test_full_settings_change_nothing(self):
        torch = self.torch
        model = self.model()
        with torch.no_grad():
            ref = model(self.feats)
            got = self.predict.truncate(model, Post(), decoder_layers=3, num_queries=60)
            out = model(self.feats)
        self.assertEqual(got, {'decoder_layers': 3, 'decoder_layers_trained': 3,
                               'num_queries': 60, 'num_queries_trained': 60})
        for key in ('pred_logits', 'pred_boxes'):
            self.assertTrue(torch.equal(ref[key], out[key]))

    def test_fewer_layers_return_that_layers_prediction(self):
        """L1 is the first decoder layer's head output: the same as layer 0 of a training-mode pass (aux)."""
        torch = self.torch
        model = self.model()
        with torch.no_grad():
            full = model(self.feats)
            self.predict.truncate(model, Post(), decoder_layers=1)
            first = model(self.feats)
            model.train()
            for m in model.modules():  # the input projections' batch norm must keep its running statistics
                if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                    m.eval()
            train = model(self.feats)
        self.assertEqual(model.decoder.decoder.eval_idx, 0)
        self.assertEqual(first['pred_logits'].shape, (2, 60, 6))
        self.assertFalse(torch.allclose(first['pred_logits'], full['pred_logits']))
        self.assertTrue(torch.allclose(first['pred_logits'], train['aux_outputs'][0]['pred_logits'], atol=1e-5))
        self.assertTrue(torch.allclose(first['pred_boxes'], train['aux_outputs'][0]['pred_boxes'], atol=1e-5))

    def test_fewer_queries(self):
        torch = self.torch
        model = self.model()
        with torch.no_grad():
            self.predict.truncate(model, Post(), num_queries=30)
            out = model(self.feats)
        self.assertEqual(out['pred_logits'].shape, (2, 30, 6))
        self.assertEqual(out['pred_boxes'].shape, (2, 30, 4))

    def test_bounds(self):
        model = self.model()
        for kwargs in ({'decoder_layers': 0}, {'decoder_layers': 4}, {'num_queries': 61},
                       {'num_queries': 19}):  # 19 x 6 classes < the 120 the post-processor keeps
            with self.subTest(**kwargs), self.assertRaises(SystemExit):
                self.predict.truncate(model, Post(), **kwargs)
        model.decoder.learnt_init_query = True
        with self.assertRaises(SystemExit):
            self.predict.truncate(model, Post(), num_queries=30)


if __name__ == '__main__':
    unittest.main()
