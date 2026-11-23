import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import ptq_trial as trial


class TrialTests(unittest.TestCase):
    def test_archive_reference_rejects_replaced_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            qdir = Path(tmp)
            name = "tensorrt_int8_metrics.json"
            index = {"source_commit": "rev", "source_root": "results", "git_blob_ids": {
                "KDG18_s43": {name: "ce013625030ba8dba906f756967f9e9ca394464a"}}}
            # Known Git blob ID for the six bytes "hello\n".
            (qdir / name).write_bytes(b"hello\n")
            with patch.object(trial, "read_json", return_value=index):
                self.assertEqual(trial.verify_archived_receipts(qdir, "KDG18", 43)["commit"], "rev")
                (qdir / name).write_bytes(b"other\n")
                with self.assertRaisesRegex(ValueError, name):
                    trial.verify_archived_receipts(qdir, "KDG18", 43)
                with self.assertRaisesRegex(ValueError, "no pinned"):
                    trial.verify_archived_receipts(qdir, "KDG18", 89)

    def test_new_directories_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            old = root / "historic"
            common.save_json(old / "quant/export.json", {})
            for run, target in [(old, old / "new"), (root / "other-run", old / "new")]:
                with self.assertRaises(ValueError):
                    trial.reserve_output(run, target)
            trial.reserve_output(old, root / "trial")
            with self.assertRaises(FileExistsError):
                trial.reserve_output(old, root / "trial")

    def test_cohort_checks_names_not_comment_or_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, other = Path(tmp) / "base", Path(tmp) / "other"
            base.write_text("a\nb\n")
            for invalid in ("# new name\nb\na\n", "c\nc\n", "a\nval\n", "c\n"):
                other.write_text(invalid)
                with self.assertRaises(ValueError):
                    trial.validate_lists(base, other, {"a", "b", "c"}, 2)
            other.write_text("a\nc\n")
            trial.validate_lists(base, other, {"a", "b", "c"}, 2)

    def test_arms_isolate_native_paths_and_change_one_factor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run, out = root / "original", root / "new"
            for filename in ("export.json", "fp32_verification.json"):
                common.save_json(run / "quant" / filename, {"model": "original"})
            base, other = root / "a.txt", root / "b.txt"
            base.write_text("a\nb\n")
            other.write_text("a\nc\n")
            with patch.object(trial.subprocess, "run") as native:
                for name in ("baseline", "minmax", "cohort"):
                    source = other if name == "cohort" else base
                    qdir = trial.run_arm(name, run, out, source, "evaluator", "cuda:0")
                    build, evaluate = [c.args[0] for c in native.call_args_list[-2:]]
                    self.assertEqual(Path(build[build.index("--run")+1]), qdir.parent)
                    self.assertEqual(Path(evaluate[evaluate.index("--run")+1]), qdir.parent)
                    self.assertEqual(build[build.index("--calibrator")+1], "minmax" if name == "minmax" else "entropy2")
                    used_list = Path(build[build.index("--calib-list")+1])
                    self.assertEqual(used_list.read_bytes(), source.read_bytes())
                    self.assertTrue(qdir.parent in used_list.parents)
                    self.assertNotIn("--int8-only", build)
                    self.assertNotIn("--limit", evaluate)
                self.assertEqual(native.call_count, 6)
            self.assertEqual(sorted(p.name for p in (run / "quant").iterdir()), ["export.json", "fp32_verification.json"])

    def test_result_rejects_stale_engine_and_incomplete_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            qdir = Path(tmp)
            annotation = qdir / "val.json"
            common.save_json(annotation, {"images": [{"id": 4}, {"id": 2}]})
            gate = {"split_fingerprint": {"val": "images"},
                    "bindings": {"annotations": {"sha256": common.sha256(annotation)}}}
            engine = qdir / "int8.engine"
            engine.write_bytes(b"engine")
            digest = common.sha256(engine)
            export = {"onnx_sha256": "modelhash", "experiment": "KDG18"}
            common.save_json(qdir / "int8_build.json", {**export, "precision": "int8",
                             "engine_sha256": digest, "tensorrt": "10.13.3.9"})
            backend = {"engine_sha256": digest, "backend": "tensorrt", "precision": "int8", "preprocess": "default"}
            pred = qdir / "tensorrt_int8_predictions.json"
            predictions = {**backend, "ids": [2, 4], "results": []}
            common.save_json(pred, predictions)
            metric = {"ap50_95": .499, "ap50": .711, "ap75": .490, "ar100": .639, "images": 2,
                      "detections_in_file": 0,
                      "per_class": {c: {"ap50_95": .461, "ap50": .67, "ar100": .62, "ar50_100": .63}
                                    for c in common.CLASSES},
                      "predictions": str(pred), "annotations_sha256": common.sha256(annotation),
                      "split_fingerprint": gate["split_fingerprint"]}
            metrics_path, latency_path = (qdir / f"tensorrt_int8_{s}.json" for s in ("metrics", "latency"))
            common.save_json(metrics_path, metric)
            latency = {**backend, "execute_only_ms": {"mean": 1.4, "p95": 1.6, "runs": 300, "warmup": 50, "batch": 1},
                       "end_to_end_ms": {"mean": 99., "p95": 131., "runs": 2, "warmup": 50, "images": 2, "batch": 1}}
            common.save_json(latency_path, latency)
            with patch.object(common, "annotation_path", return_value=annotation):
                result = trial.collect_result(qdir, "int8", export, gate)
                self.assertEqual((result["ap50_95"], result["execute_mean_ms"], result["end_to_end_mean_ms"]),
                                 (.499, 1.4, 99.))
                for field, value in [("ap50", float("nan")), ("ap75", 2), ("ar100", -.01)]:
                    common.save_json(metrics_path, {**metric, field: value})
                    with self.assertRaisesRegex(ValueError, "invalid accuracy metric"):
                        trial.collect_result(qdir, "int8", export, gate)
                common.save_json(metrics_path, {**metric, "detections_in_file": 1})
                with self.assertRaisesRegex(ValueError, "full validation"):
                    trial.collect_result(qdir, "int8", export, gate)
                common.save_json(metrics_path, metric)
                for scope, field, value in [("execute_only_ms", "mean", float("nan")), ("execute_only_ms", "p95", 0),
                                            ("end_to_end_ms", "p95", -5), ("end_to_end_ms", "images", 1),
                                            ("execute_only_ms", "runs", 200), ("end_to_end_ms", "warmup", 1)]:
                    common.save_json(latency_path, {**latency, scope: {**latency[scope], field: value}})
                    with self.assertRaisesRegex(ValueError, "latency"):
                        trial.collect_result(qdir, "int8", export, gate)
                common.save_json(latency_path, latency)
                common.save_json(pred, {**predictions, "ids": [2]})
                with self.assertRaisesRegex(ValueError, "full validation"):
                    trial.collect_result(qdir, "int8", export, gate)
                common.save_json(pred, {**predictions, "engine_sha256": "different engine"})
                with self.assertRaisesRegex(ValueError, "engine"):
                    trial.collect_result(qdir, "int8", export, gate)

    def test_baseline_drift_blocks_candidate_and_completion_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run, output = root / "run", root / "output"
            qdir = run / "quant"
            baseline = root / "calib.txt"
            baseline.write_text("\n".join(str(i) for i in range(500)) + "\n")
            digest = common.sha256(baseline)
            export = {"family": "rtdetr", "weights_selection": "best", "experiment": "KDG18",
                      "seed": 43, "onnx": "model", "onnx_sha256": "onnx", "checkpoint_sha256": "ckpt"}
            common.save_json(qdir / "export.json", export)
            gate = {"experiment": "KDG18", "seed": 43, "bindings": {
                "export": {"sha256": common.sha256(qdir / "export.json")}, "annotations": {"sha256": "val"}}}
            common.save_json(qdir / "fp32_verification.json", gate)
            recipe = {"calibrator": "IInt8EntropyCalibrator2", "builder_flags": ["FP16", "INT8"],
                      "tf32": True, "profiling_verbosity": "detailed", "calibration_list": str(baseline),
                      "calibration_list_sha256": digest, "calibration_images": 500, "tensorrt": "archive"}
            common.save_json(qdir / "int8_build.json", recipe)
            train = root / "train.json"
            common.save_json(train, {"images": [{"file_name": str(i)} for i in range(500)]})
            with (patch.object(trial, "require_verified_fp32", return_value=gate),
                  patch.object(trial, "verify_archived_receipts", return_value={"commit": "archive"}),
                  patch.object(trial, "BASELINE_LIST_SHA", digest),
                  patch.dict(sys.modules, {"tensorrt": type("TRT", (), {"__version__": "archive"})}),
                  patch.object(common, "annotation_path", return_value=train),
                  patch.object(trial, "collect_result", side_effect=[{"ap50_95": x} for x in (.50,.49,.495)]),
                  patch.object(trial, "run_arm", return_value=qdir) as run_arm):
                with self.assertRaisesRegex(ValueError, "Baseline drift"):
                    trial.execute(run, output, ["minmax"], None, None, sys.executable)
            self.assertEqual(run_arm.call_count, 1)
            self.assertEqual(trial.read_json(output / "status.json")["state"], "failed")
            self.assertFalse((output / "summary.json").exists())
            self.assertAlmostEqual(trial.read_json(output / "baseline_check.json")["delta_pp"], .5)


if __name__ == "__main__":
    unittest.main()
