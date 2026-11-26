"""Issue 158 replay: historical integrity, exact ordered gate, optimal pairing and session lifecycle."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import kdg158_replay as replay
from quant import kdg158_ort_worker as ort_worker, pa18_replay


def det(i, x, score, cid=0):
    return {"image_id": i, "category_id": cid, "bbox": [x, 0, 10, 10], "score": score}


def dump(path, obj):
    replay.common.save_json(path, obj)
    return {"path": str(path), "sha256": replay.common.sha256(path)}


def raw_probe():
    scores = np.zeros((1, 300), dtype=np.float32)
    scores[0, :2] = (0.8, 0.7)
    boxes = np.zeros((1, 300, 4), dtype=np.float32)
    boxes[0, :2] = [[10, 0, 20, 10], [40, 0, 50, 10]]
    return {"labels": np.zeros((1, 300), dtype=np.int64), "boxes": boxes, "scores": scores}


class FakeORT:
    def __init__(self, path, device):
        self.device = device
        self.ort = SimpleNamespace(__version__="test")
        self.session = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"], get_provider_options=lambda: {})
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        out = raw_probe()
        out["scores"][0, 0] = 0.69
        return out


class MatchingTests(unittest.TestCase):
    def test_not_greedy_overlaps_ties_and_disjoint(self):
        a = [det(1, 2, 0.8), det(1, 0, 0.7)]
        b = [det(1, 1, 0.8), det(1, 4, 0.7)]
        self.assertEqual([(i, j) for i, j, _ in replay.same_class_pairs(a, b)], [(0, 1), (1, 0)])
        tied = [det(1, 0, 1)] * 3
        self.assertEqual(replay.same_class_pairs(tied, tied), [(i, i, 1.) for i in range(3)])
        self.assertEqual(replay.same_class_pairs(a, [det(1, 100, 0.8)]), [])
        self.assertEqual(replay.same_class_pairs(a, []), [])

    def test_raw_reordering_keeps_strict_failure_but_preserves_gt(self):
        a = [det(7, 10, 0.8), det(7, 25, 0.7)]
        gt = defaultdict(list, {(0, 7): [{"id": 21, "category_id": 0, "bbox": [10, 0, 10, 10]}]})
        finding = replay.diagnose(7, a, list(reversed(a)), gt, {0: 0.75, 1: None})
        self.assertFalse(finding["ordered"]["passed"])
        self.assertTrue(finding["equivalent_after_matching_at_original_tolerances"])
        cell = finding["classes"][0]
        self.assertEqual((cell["moved_ranks"], cell["lost_gt_ids"], cell["crossed_down"]), (2, [], 0))
        self.assertEqual(cell["observed"], {"tp": 1, "fp": 0, "fn": 0, "ignored": 0})

    def test_threshold_crossing_class_change_crowd_and_specific_gt(self):
        gt = defaultdict(list, {(0, 2): [{"id": 81, "category_id": 0, "bbox": [10, 0, 10, 10]},
                                        {"id": 82, "category_id": 0, "bbox": [100, 0, 20, 20], "iscrowd": 1}]})
        a = [det(2, 10, 0.75), det(2, 100, 0.9), det(2, 170, 0.7, 1)]
        b = [det(2, 10, 0.74), det(2, 100, 0.9), det(2, 170, 0.7, 0)]
        cells = replay.diagnose(2, a, b, gt, {0: 0.75, 1: 0.7})["classes"]
        self.assertEqual((cells[0]["lost_gt_ids"], cells[0]["crossed_down"], cells[0]["observed"]["ignored"]),
                         ([81], 1, 1))
        self.assertEqual(cells[1]["unmatched_reference_active"], 1)
        self.assertEqual(cells[0]["unmatched_observed_active"], 0)


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.run = self.root / "model_run"
        self.quant = self.run / "quant"
        self.quant.mkdir(parents=True)
        self.ann = self.root / "data" / "val.json"
        self.ann_binding = dump(self.ann, {
            "images": [{"id": i, "file_name": f"{i}.jpg", "width": 100, "height": 100} for i in range(349)],
            "categories": [{"id": i, "name": v} for i, v in enumerate(replay.common.CLASSES)],
            "annotations": [{"image_id": i, "category_id": 0, "bbox": [10, 0, 10, 10], "id": i} for i in range(349)]})
        self.ref, self.meta, self.preds = raw_probe(), {"transform": [1, 1, 0, 0], "original_wh": [100, 100]}, []
        for iid in range(349):
            self.preds.extend(replay.post(self.ref, self.meta, iid))
        self.ck = dump(self.run / "best.pth", "synthetic checkpoint identity")
        self.onnx = dump(self.quant / "model.onnx", "synthetic ONNX identity")
        self.pred = dump(self.quant / "onnxruntime_fp32_predictions.json", {
            "ids": list(range(349)), "results": self.preds, "backend": "onnxruntime", "precision": "fp32",
            "preprocess": "default", "engine_sha256": self.onnx["sha256"]})

    def prepare156(self):
        capture = self.quant / "pa18_ort_probes"
        capture.mkdir()
        archive = self.root / "archived156"
        small = archive / "native/deployment_B0"
        manifest = {"experiment": "PA18-B0", "seed": 42, "state": "captured", "preprocess": "default",
                    "probe_ids": list(replay.PROBE_IDS), "validation_ids": list(range(349)),
                    "checkpoint_sha256": self.ck["sha256"], "onnx": self.onnx["path"], "onnx_sha256": self.onnx["sha256"],
                    "runtime": pa18_replay.runtime(FakeORT(None, "cpu")), "images": {}}
        for iid in replay.PROBE_IDS:
            ordered = dump(capture / f"{iid}_predictions.json", self.preds[2*iid:2*iid+2])
            x = np.array([iid], dtype=np.float32)
            p = capture / f"{iid}_input_outputs.npz"
            np.savez(p, input=x, **self.ref)
            manifest["images"][str(iid)] = {**self.meta, "dtype": "float32", "shape": [1],
                                            "input_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
                                            "ordered_predictions_sha256": ordered["sha256"],
                                            "arrays_sha256": replay.common.sha256(p)}
        mb = dump(capture / "manifest.json", manifest)
        old = {"manifest_sha256": mb["sha256"], "comparisons": {}, "bbox_atol_original_px": 0.001,
               "score_atol": 1e-5, "status": "failed"}
        rb = dump(capture / "replay.json", old)
        dump(small / "ort_probe_replay.json", old)
        dump(small / "ort_probe_manifest.json", manifest)
        dump(archive / "checks/execution.json", {"sources": {"native/deployment_B0/ort_probe_replay.json": rb,
                                                             "native/deployment_B0/ort_probe_manifest.json": mb}})
        dump(archive / "checks/commands.json", {"commands": [{"argv": ["pa18-ort-replay", "--capture", str(capture)],
                                                              "returncode": 1}]})
        dump(small / "fp32_verification.json", {"experiment": "PA18-B0", "seed": 42, "status": "passed",
                                                "full_validation": True, "weights_selection": "best", "bindings": {
                                                    "onnx": self.onnx, "checkpoint": self.ck, "annotations": self.ann_binding,
                                                    "candidate_predictions": self.pred}})
        return capture, archive

    def test_capture_checks_sessions_counts_rc_and_immutable_inputs(self):
        capture, archive = self.prepare156()
        output = self.root / "new"
        runtimes = []
        def factory(path, device):
            obj = FakeORT(path, device)
            runtimes.append(obj)
            return obj
        def invoke(args, check, env):
            cap = Path(args[args.index("--capture") + 1])
            dest = Path(args[args.index("--output") + 1])
            if args[2] == "pa18-ort-replay":
                report = pa18_replay.replay(cap, dest, factory, raw_output=Path(args[args.index("--raw-output") + 1]))
                return SimpleNamespace(returncode=int(report["status"] == "failed"))
            dest.mkdir()
            rc = ort_worker.write_rounds(cap, args[args.index("--manifest-sha") + 1], dest,
                                     int(args[args.index("--repeats")+1]), factory)
            return SimpleNamespace(returncode=rc)
        with patch.object(replay, "ARCHIVE156", archive), patch.object(replay.subprocess, "run", side_effect=invoke):
            with self.assertRaisesRegex(ValueError, "historical"):
                replay.archive156(capture / "new")
            self.assertEqual(replay.archive156(output), 1)
            with self.assertRaises(FileExistsError):
                replay.archive156(output)
            self.assertEqual([r.calls for r in runtimes], [9, 3, 3, 3])
            summary = replay.read(output / "summary.json")
            self.assertTrue(summary["complete"])
            self.assertEqual((summary["original_strict_rc"], summary["strict_rc"], len(summary["rounds"])), (1, 1, 6))
            for i in range(1, 4):
                native = replay.read(output / f"fresh_{i}/native_replay.json")
                self.assertEqual(native["status"], "failed")
                self.assertEqual(native["comparisons"]["255"]["raw_sha256"],
                                 replay.common.sha256(output / f"fresh_{i}/round_1/255.npz"))
            for r in summary["rounds"]:
                self.assertEqual(r["earliest_observed_difference"]["255"], "graph_outputs")
            (capture / "255_input_outputs.npz").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                replay.archive156(self.root / "retry")

    def test_archive155_uses_only_existing_raw_outputs_and_reproduces_original_rc(self):
        archive, raw_dir = self.root / "archive155", self.root / "historical" / "replay_s43"
        raw_dir.mkdir(parents=True)
        new = raw_probe()
        new["scores"][0, 0] = 0.69
        probe = dump(raw_dir.parent / "probe.json", {"image_ids": list(range(60))})
        rows = []
        for iid in range(60):
            saved = raw_dir / f"image_{iid}.npz"
            np.savez(saved, **{"fp32_" + k: v for k, v in new.items()})
            check = replay.compare(replay.post(new, self.meta, iid), self.preds[iid*2:iid*2 + 2])
            rows.append({**self.meta, "image_id": iid, "file_name": f"{iid}.jpg", "input_sha256": "e"*64,
                         "checks": {"fp32": check, "fp16": {"passed": True}, "int8": {"passed": True}},
                         "raw_outputs": saved.name, "raw_outputs_sha256": replay.common.sha256(saved)})
        receipt = {"passed": False, "experiment": "KDG18", "seed": 43, "archive_reference": {}, "preprocess": "default",
                   "backends": {"fp32": {"engine_path": self.onnx["path"], "predictions_sha256": self.pred["sha256"]}},
                   "annotations_sha256": self.ann_binding["sha256"], "checkpoint_sha256": self.ck["sha256"],
                   "onnx_sha256": self.onnx["sha256"], "score_atol": 1e-5, "bbox_atol_original_px": .001,
                   "probe_sha256": probe["sha256"], "images": rows}
        original = dump(raw_dir / "replay.json", receipt)
        dump(archive / "native/replay_s43/replay.json", receipt)
        raw_size = Path(original["path"]).stat().st_size
        argv = ["bash", "run.sh", "ptq-replay", "--output", str(raw_dir), "--run", str(self.run),
                "--probe", probe["path"], "--include-ort"]
        command = {"name": "replay", "argv": argv, "returncode": 1, "log_sha256": "2" * 64}
        wrapper = dump(self.root / "control/replay_receipt.json",
                       {**command, "command": ["taskset", "-c", "0", *argv], "owned_group_empty": True})
        followup = self.root / "archive158"
        dump(archive / "native_commands.json", [command])
        dump(archive / "selected_native_files.json", [{"path": replay.RAW155_ARCHIVED, "sha256": original["sha256"],
                                                       "bytes": raw_size}])
        dump(archive / "checks/replay_identity_scope.json", {"replay_receipt_sha256": wrapper["sha256"]})
        dump(followup / "input_manifest.json", {"files": {
            b["path"]: {"sha256": b["sha256"], "stat": {"size": Path(b["path"]).stat().st_size}}
            for b in (wrapper, original)}})
        dump(followup / "checks/c155_scope_contract.json", {"scope_binds_execution_receipt_not_raw_replay": True,
             "raw_and_committed_archive_identical": True, "native_execution_returncode": 1,
             "native_execution_receipt_sha256": wrapper["sha256"], "observed_raw_replay_sha256": original["sha256"]})
        with patch.object(replay, "ARCHIVE155", archive), patch.object(replay, "ARCHIVE158", followup), \
                patch.object(replay.common, "annotation_path", return_value=self.ann):
            out = self.root / "result"
            self.assertEqual(replay.archive155(out), 1)
            summary = replay.read(out / "summary.json")
            self.assertFalse(summary["raw_reference_available"])
            self.assertEqual(summary["historical_trt_passed"], {"fp16": 60, "int8": 60})
            self.assertEqual((summary["strict_passed"], summary["images"], summary["strict_rc"]), (0, 60, 1))
            self.assertTrue(summary["complete"])
            self.assertEqual(summary["native_execution_receipt"]["sha256"], wrapper["sha256"])
            self.assertEqual(summary["raw_replay_receipt"]["sha256"], original["sha256"])
            self.assertEqual(summary["per_class"]["overlap"]["reference"]["tp"], 60)
            self.assertEqual(summary["per_class"]["overlap"]["observed"]["tp"], 0)

            for b in (original, wrapper):
                with self.subTest(tampered=b["path"]):
                    path = Path(b["path"])
                    data = path.read_bytes()
                    path.write_bytes(data + b" ")
                    with self.assertRaisesRegex(ValueError, "SHA256"):
                        replay.archive155(self.root / "invalid")
                    self.assertFalse((self.root / "invalid").exists())
                    path.write_bytes(data)
            dump(archive / "native_commands.json", [{**command, "returncode": 0}])
            with self.assertRaisesRegex(ValueError, "return code"):
                replay.archive155(self.root / "invalid")


if __name__ == "__main__":
    unittest.main()
