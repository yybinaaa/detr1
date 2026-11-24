"""Round trips the actual-ORT-input evidence format without an engine or GPU."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import pa18_replay, pipeline


class Backend:
    def __init__(self, path, device):
        self.ort = SimpleNamespace(__version__="test")
        self.device = device
        self.session = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"],
                                       get_provider_options=lambda: {"CPUExecutionProvider": {}})

    def __call__(self, x):
        labels = np.zeros((1, 300), dtype=np.int64)
        scores = np.zeros((1, 300), dtype=np.float32)
        boxes = np.zeros((1, 300, 4), dtype=np.float32)
        scores[0, 0] = 0.87
        boxes[0, 0] = [0., 0., x.flat[0], 1.]
        return {"labels": labels, "boxes": boxes, "scores": scores}


class PAReplayTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        onnx = self.root / "fixture.onnx"
        onnx.write_bytes(b"test")
        self.export = {"experiment": "PA18-B0", "seed": 42, "onnx": str(onnx),
                       "onnx_sha256": common.sha256(onnx), "checkpoint_sha256": "fixture"}
        self.ids = pa18_replay.PROBE_IDS
        self.images = [{"id": n} for n in sorted(self.ids)]
        self.backend = Backend(onnx, "cpu")
        self.capture = pa18_replay.ProbeCapture(self.root, self.export, self.backend, self.images)
        for iid in sorted(self.ids):
            x = np.full((1, 3, 4, 4), iid/255., dtype=np.float32)
            outputs = self.backend(x)
            meta = [1., 1., 0., 0.]
            dets = pipeline.postprocess("rtdetr", outputs, meta, 4, 4, iid)
            self.capture.save(iid, x, meta, (4, 4), outputs, dets)
        self.capture.finish()
        self.receipt = self.capture.path / "replay.json"

    def test_exact_replay_covers_all_ids_and_leaves_first_attempt(self):
        out = pa18_replay.replay(self.capture.path, self.receipt, Backend)
        self.assertEqual(out["status"], "passed")
        self.assertEqual(list(out["comparisons"]), [str(n) for n in self.ids])
        self.assertTrue(all(all(row["raw_equal"].values()) for row in out["comparisons"].values()))
        with self.assertRaises(FileExistsError):
            pa18_replay.replay(self.capture.path, self.receipt, Backend)
        second = pa18_replay.ProbeCapture(self.root, self.export, self.backend, self.images)
        self.assertNotEqual(second.path, self.capture.path)
        self.assertTrue(self.receipt.is_file())

    def test_ordered_comparison_retains_first_failure(self):
        class Changed(Backend):
            def __call__(self, x):
                outputs = super().__call__(x)
                outputs["scores"][0, 0] += 0.01
                return outputs
        out = pa18_replay.replay(self.capture.path, self.receipt, Changed)
        self.assertEqual(out["status"], "failed")
        for result in out["comparisons"].values():
            self.assertEqual(result["first_mismatch_index"], 0)
            self.assertFalse(result["raw_equal"]["scores"])

    def test_changed_input_artifact_fails_before_execution_and_writes_receipt(self):
        (self.capture.path / f"{self.ids[0]}_input_outputs.npz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            pa18_replay.replay(self.capture.path, self.receipt, Backend)
        self.assertEqual(json.loads(self.receipt.read_text())["status"], "failed")


if __name__ == "__main__":
    unittest.main()
