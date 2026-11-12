"""Encoder-score fusion at inference (score_fusion.py, #126 stage 0b). Needs torch; no model or data."""
import importlib.util
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

HAS_TORCH = importlib.util.find_spec('torch') is not None


class WeightTests(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH, 'needs torch')
    def test_parse_weight(self):
        import score_fusion
        self.assertEqual(score_fusion.parse_weight('0.2'), 0.2)
        self.assertEqual(score_fusion.parse_weight('0'), 0.0)
        for bad in ('-0.1', '1.5', 'x', 'nan'):
            with self.subTest(bad), self.assertRaises(SystemExit):
                score_fusion.parse_weight(bad)


@unittest.skipUnless(HAS_TORCH, 'needs torch')
class FusionTests(unittest.TestCase):
    def setUp(self):
        import torch
        import score_fusion
        self.torch, self.sf = torch, score_fusion
        g = torch.Generator().manual_seed(0)
        self.dec = torch.randn(2, 300, 6, generator=g) * 3
        self.enc = torch.randn(2, 300, 6, generator=g) * 3

    def test_weight_zero_is_the_decoder_score_and_one_the_encoder_score(self):
        torch, sf = self.torch, self.sf
        self.assertTrue(torch.allclose(sf.fuse_logits(self.dec, self.enc, 0.0).sigmoid(), self.dec.sigmoid(),
                                       atol=1e-6))
        self.assertTrue(torch.allclose(sf.fuse_logits(self.dec, self.enc, 1.0).sigmoid(), self.enc.sigmoid(),
                                       atol=1e-6))

    def test_weighted_geometric_mean(self):
        torch, sf = self.torch, self.sf
        p, q = self.dec.sigmoid(), self.enc.sigmoid()
        for w in (0.1, 0.2, 0.3, 0.5):
            with self.subTest(w):
                got = sf.fuse_logits(self.dec, self.enc, w).sigmoid()
                self.assertTrue(torch.allclose(got, p ** (1 - w) * q ** w, atol=1e-6))

    def test_extreme_logits_stay_finite_and_shapes_must_match(self):
        torch, sf = self.torch, self.sf
        big = torch.tensor([[[60.0, -60.0, 0.0]]])
        out = sf.fuse_logits(big, big, 0.3)
        self.assertTrue(torch.isfinite(out).all())
        self.assertGreater(float(out[0, 0, 0]), 10)
        with self.assertRaises(ValueError):
            sf.fuse_logits(self.dec, self.enc[:, :10], 0.2)

    def test_capture_takes_the_selected_encoder_logits(self):
        torch, sf = self.torch, self.sf
        enc = self.enc

        class Decoder:
            def _get_decoder_input(self, memory, shapes, *rest):
                return 'target', 'ref', 'boxes', enc

        decoder = Decoder()
        capture = sf.EncoderLogits(decoder)
        with self.assertRaises(RuntimeError):
            capture.fuse({'pred_logits': self.dec}, 0.2)
        self.assertEqual(decoder._get_decoder_input(None, None)[0], 'target')
        boxes = torch.rand(2, 300, 4)
        out = capture.fuse({'pred_logits': self.dec, 'pred_boxes': boxes}, 0.2)
        self.assertIs(out['pred_boxes'], boxes)
        self.assertTrue(torch.equal(out['pred_logits'], sf.fuse_logits(self.dec, enc, 0.2)))
        self.assertIsNone(capture.logits)  # one forward pass, one fusion


if __name__ == '__main__':
    unittest.main()
