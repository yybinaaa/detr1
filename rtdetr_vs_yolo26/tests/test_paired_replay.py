import tempfile
import unittest
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import paired_replay as replay


class PairedReplayTests(unittest.TestCase):
    def test_rejects_prediction_file_changed_since_probe_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            qdir = run / "quant"
            qdir.mkdir()
            (qdir / "fp16.engine").write_bytes(b"engine")
            (qdir / "tensorrt_fp16_predictions.json").write_bytes(b"changed")
            probe = {"engine_sha256": {"fp16": replay.common.sha256(qdir / "fp16.engine")},
                     "predictions_sha256": {"fp16": "original"}}
            with patch.object(replay, "require_verified_engine"):
                with self.assertRaisesRegex(ValueError, "predictions changed"):
                    replay.bind_backends(run, probe, {}, False, [1], "cuda:0")

    def test_probe_refuses_missing_image_duplicate_or_wrong_name(self):
        val = {"images": [{"id": 1, "file_name": "first.png"}]}
        probe = {"annotations_sha256": "gt", "preprocess": "default", "image_ids": [1],
                 "images": [{"image_id": 1, "file_name": "first.png"}]}
        self.assertEqual(replay.select_images(probe, val, "gt"), val["images"])
        for ids, names in [([], []), ([2], ["2.png"]), ([1], ["wrong.png"]), ([1, 1], ["first.png"]*2)]:
            with self.assertRaises(ValueError):
                replay.select_images({**probe, "image_ids": ids,
                                      "images": [{"image_id": i, "file_name": n} for i, n in zip(ids, names)]}, val, "gt")
        with self.assertRaises(ValueError):
            replay.select_images(probe, val, "changed GT")

    def test_historical_check_counts_labels_order_and_absolute_tolerance(self):
        a = {"image_id": 12, "category_id": 2, "bbox": [10000., 10., 34., 56.], "score": .42}
        b = {**a, "category_id": 3}
        self.assertTrue(replay.compare([a], [{**a, "score": .420001}])["passed"])
        for new in [[], [b], [{**a, "score": .421}], [{**a, "bbox": [10000.01, 10., 34., 56.]}]]:
            self.assertFalse(replay.compare(new, [a])["passed"])
        self.assertFalse(replay.compare([a, b], [b, a])["passed"])
        with self.assertRaises(ValueError):
            replay.compare([a], [{**a, "score": float("nan")}])

    def test_same_input_and_exported_tensor_artifacts(self):
        image = {"id": 12, "file_name": "12.png", "width": 4, "height": 3}
        labels = np.zeros((1, 300), dtype=np.int32)
        boxes = np.zeros((1, 300, 4), dtype="float32")
        scores = np.zeros((1, 300), dtype="float32")
        labels[0, 0], boxes[0, 0], scores[0, 0] = 2, [0, 0, 1280, 1280], .25
        inputs = []

        def backend(x):
            inputs.append(x)
            return {"scores": scores, "labels": labels, "boxes": boxes}

        stored = {12: [{"image_id": 12, "category_id": 2, "bbox": [0., 0., 4., 3.], "score": .25}]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "images/val").mkdir(parents=True)
            Image.new("RGB", (4, 3), (255, 0, 33)).save(root / "images/val/12.png")
            with patch.object(replay.common, "DATA_ROOT", root):
                row = replay.replay_image(image, {"fp16": backend, "int8": backend},
                                          {"fp16": stored, "int8": stored}, root)
            self.assertIs(inputs[0], inputs[1])
            self.assertEqual(row["input_shape"], [1, 3, 1280, 1280])
            self.assertTrue(all(x["passed"] for x in row["checks"].values()))
            with np.load(root / row["raw_outputs"]) as raw:
                self.assertEqual(set(raw.files), {f"{mode}_{out}" for mode in ("fp16", "int8")
                                                  for out in ("scores", "labels", "boxes")})
                np.testing.assert_array_equal(raw["int8_scores"], scores)


if __name__ == "__main__":
    unittest.main()
