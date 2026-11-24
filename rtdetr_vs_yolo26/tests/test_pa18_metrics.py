import json
import sys
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pa18_metrics as metrics


class MetricsTests(unittest.TestCase):
    def test_ties_empty_images_and_locked_cutoff_transfer(self):
        gt = defaultdict(list, {(1, 10): [{"id": 1, "category_id": 1, "bbox": [0, 0, 5, 5]}]})
        tp = {"category_id": 1, "bbox": [0, 0, 5, 5], "score": .8}
        fp = {**tp, "bbox": [10, 10, 5, 5]}
        # Three tied FP on an empty image exceed the two-image budget.
        pred = defaultdict(list, {(1, 10): [tp], (1, 11): [{**fp, "score": .6}] * 3})
        baseline = metrics.operating_point(1, [[10], [11]], gt, pred, baseline=True)
        self.assertEqual(baseline["primary"]["cutoff"], .8)
        self.assertEqual(baseline["primary"]["images"], 2)
        self.assertEqual(baseline["primary"]["recall"], 1)
        self.assertEqual(baseline["b0_cutoffs"], [None, .8])
        # Cross-fold B0 cutoffs are held constant even where the candidate exceeds budget.
        pred[1, 11] = [{**fp, "score": .9}] * 3
        other = metrics.operating_point(1, [[10], [11]], gt, pred, baseline["b0_cutoffs"])
        self.assertEqual(other["held_out_pooled"]["recall"], 0)
        self.assertEqual(other["held_out_pooled"]["fp_per_image"], 1.5)
        self.assertEqual(other["held_out_pooled"]["over_budget_fp_per_image"], .5)

    def test_duplicate_boxes_exclude_crowd_and_low_score(self):
        gt = [{"id": 1, "category_id": 0, "bbox": [0, 0, 10, 10]}]
        prediction = {"category_id": 0, "bbox": [0, 0, 10, 10], "score": .9}
        dets = [prediction, prediction, {**prediction, "score": .49}]
        self.assertEqual(metrics.duplicate_count(gt, dets), 1)
        self.assertEqual(metrics.duplicate_count(gt + [{**gt[0], "id": 2, "iscrowd": 1}], dets), 0)

    def test_selection_requires_complete_matrix_and_uses_tie_breaks(self):
        def row(ap, rec, gpu):
            return {"status": "complete", "metrics": {"ap50_95": ap}, "gpu_hours": gpu,
                    "classes": {name: {"primary": {"recall": rec}} for name in metrics.CRITICAL}}
        rows = {name: row(.5, .75, 2) for name in metrics.IDS}
        for name in ("PA18-M1", "PA18-M2", "PA18-M3"):
            rows[name] = row(.51, .75, 3)
        rows["PA18-M2"]["gpu_hours"] = 1
        rows["PA18-G2"] = row(.59, .73, 1)  # fails critical recall
        rows["PA18-C3"] = row(.503, .74, 1)  # exactly both gate boundaries
        report = metrics.compare(rows, "best")
        self.assertEqual(report["winners"], {"MS-DETR": "PA18-M2", "Group DETR": None,
                                              "H-DETR": None, "Co-DETR": "PA18-C3"})
        del rows["PA18-H1"]
        self.assertEqual(metrics.compare(rows, "best")["status"], "awaiting_complete_matrix")

    def test_best_and_step_load_from_normal_eval_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "PA18-B0_s42"
            folder = run / "eval"
            folder.mkdir(parents=True)
            for stage, ck, stem, metric in [
                ("best", "best.pth", "best", "best_metrics.json"),
                ("step6000", "step_006000.pth", "step006000", "step006000_predictions_metrics.json"),
            ]:
                (run / ck).write_bytes(ck.encode())
                report = {"status": "success", "training_completed": True, "pa18_total_elapsed_seconds": 3600,
                          "pa18_step": {"filename": ck, "optimizer_updates": 6000, "elapsed_seconds_to_step": 540,
                                        "sha256": metrics.common.sha256(run / ck)}}
                (run / "run_report.json").write_text(json.dumps(report))
                path = folder / (stem + "_predictions.json")
                data = {"ids": [2], "results": [], "seed": 42, "experiment": metrics.B0,
                        "checkpoint_sha256": metrics.common.sha256(run / ck), "split_fingerprint": {}}
                path.write_text(json.dumps(data))
                summary = {"images": 1, "annotations_sha256": "ann", "predictions": str(path), "split_fingerprint": {},
                           "ap50_95": .51, "ap50": .7, "ap75": .55, "size_ap_1280": {}, "per_class": {}}
                (folder / metric).write_text(json.dumps(summary))
                with patch.object(metrics.common, "run_dir", return_value=run):
                    _, result = metrics.load_arm(metrics.B0, stage, {2: {}}, {}, "ann", {})
                    self.assertEqual(result["gpu_hours"], 1)
                    if stage == "step6000":
                        self.assertEqual(result["step_gpu_hours"], .15)
                    data["ids"] = [2, 2]
                    path.write_text(json.dumps(data))
                    with self.assertRaisesRegex(ValueError, "exactly once"):
                        metrics.load_arm(metrics.B0, stage, {2: {}}, {}, "ann", {})

    def test_early_stop_before_step_is_not_an_artifact_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "run_report.json").write_text(json.dumps(
                {"status": "success", "training_completed": True, "early_stopped": True, "optimizer_updates": 5900}))
            with patch.object(metrics.common, "run_dir", return_value=run):
                _, row = metrics.load_arm(metrics.B0, "step6000", {}, {}, "", {})
                self.assertEqual(row["status"], "not_reached")


if __name__ == "__main__":
    unittest.main()
