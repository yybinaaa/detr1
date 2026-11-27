"""Check #161 resampling against a real duplicated COCO dataset and test conditional D decisions."""
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import kdg161_adapt as adapt
from quant import kdg161_stats as stats


class BootstrapTests(unittest.TestCase):
    def test_repeated_draws_match_explicit_coco_copy_with_score_ties(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ann = {"info": {}, "categories": [{"id": 0, "name": "overlap"}], "images": [],
                   "annotations": []}
            for iid in [1, 2, 3]:
                ann["images"].append({"id": iid, "width": 60, "height": 60})
            for iid in (1, 2):
                ann["annotations"].append({"id": iid, "image_id": iid, "category_id": 0,
                                           "bbox": [3, 4, 12, 12], "area": 144, "iscrowd": 0})
            dets = [{"image_id": i, "category_id": 0, "bbox": box, "score": .9}
                    for i, box in [(1, [3, 4, 12, 12]), (2, [11, 12, 5, 5]), (3, [3, 4, 12, 12])]]
            def evaluate(dataset, predictions):
                a, p = root / "annotations.json", root / "predictions.json"
                a.write_text(json.dumps(dataset))
                ids = [i["id"] for i in dataset["images"]]
                p.write_text(json.dumps({"ids": ids, "results": predictions}))
                return stats.coco_cells(a, p, ids)
            cells, ap = evaluate(ann, dets)
            self.assertAlmostEqual(stats.sample_ap(cells, [1, 2, 3]), ap, places=12)
            draw = [3, 1, 3, 2, 1]
            repeated = {**copy.deepcopy(ann), "images": [], "annotations": []}
            boxes = []
            for unique, iid in enumerate(draw, 1):
                repeated["images"].append({**ann["images"][iid - 1], "id": unique})
                repeated["annotations"].extend({**a, "id": unique, "image_id": unique}
                                                for a in ann["annotations"] if a["image_id"] == iid)
                boxes.extend({**d, "image_id": unique} for d in dets if d["image_id"] == iid)
            _, reference = evaluate(repeated, boxes)
            self.assertAlmostEqual(stats.sample_ap(cells, draw), reference, places=12)
            self.assertTrue(np.isnan(stats.sample_ap(cells, [3, 3])))
            self.assertEqual(stats.interval(np.array([np.nan, .3, .3]))["valid"], 2)

    def test_group_registration_and_drawn_units(self):
        rows = [{"id": n, "file_name": str(n), "sha256": str(n // 2)} for n in range(4)]
        self.assertEqual(stats.groups_for(rows), [[0, 1], [2, 3]])
        self.assertEqual(stats.groups_for(rows, {str(n): "piece" for n in range(4)}), [[0, 1, 2, 3]])
        self.assertEqual(stats.groups_for(rows, {str(n): str(n) for n in range(4)}), [[0, 1], [2, 3]])
        with self.assertRaises(ValueError):
            stats.groups_for(rows, {"0": "piece"})


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.classes = {c: {"pooled": {"tp": tp, "evaluable_gt": den, "images": 349, "fp": 345,
                                      "recall": tp / den, "fp_per_image": 345 / 349}}
                        for c, (tp, den) in adapt.points.ANCHOR.items()}

    def test_only_a_completed_unselected_matrix_can_start_d(self):
        stream = {"ap50_95": .50, "policies": {"A0": {"classes": self.classes}}}
        offline = {"complete": True, "engine_sha256": adapt.old.ENGINE_SHA,
                   "streams": {"default": stream, "pil_draft": stream}}
        on = {"complete": True, "winner": None}
        self.assertTrue(adapt.decide(offline, on, -21)["eligible"])
        self.assertFalse(adapt.decide(offline, {**on, "winner": {"stream": "B1"}}, -21)["eligible"])
        self.assertFalse(adapt.decide(offline, on, -19)["eligible"])
        with self.assertRaises(ValueError):
            adapt.decide(offline, {**on, "complete": False}, -21)

    def test_fixed_endpoint_candidate_requires_default_view_and_fast_quality(self):
        results = {v: {m: {"ap50_95": .52 if m in adapt.MODELS[2:] else .50,
                            "classes": copy.deepcopy(self.classes)} for m in adapt.MODELS} for v in adapt.VIEWS}
        decisions, winner = adapt.screen_rows(results)
        self.assertEqual(winner, "KDG161-J25")
        self.assertTrue(decisions["KDG161-J50"]["passed"])
        results["default"][winner]["ap50_95"] = .49
        self.assertEqual(adapt.screen_rows(results)[1], "KDG161-J50")
        results["pil_draft"]["KDG161-J50"]["classes"]["spatter"]["pooled"]["fp"] = 350
        self.assertIsNone(adapt.screen_rows(results)[1])



class RetryGuardTests(unittest.TestCase):
    """b-retry re-runs B in the sealed report root only when the code differs by the B fix alone."""

    SCRIPT = Path(__file__).resolve().parents[1] / "kdg161_workflow.sh"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.code = base / "repo/rtdetr_vs_yolo26"
        (self.code / "quant").mkdir(parents=True)
        shutil.copy(self.SCRIPT, self.code / "kdg161_workflow.sh")
        for name in ("quant/kdg158_deploy.py", "quant/other.py"):
            (self.code / name).write_text("v1\n")
        self.git("init", "-q")
        self.git("-c", "user.name=t", "-c", "user.email=t@t", "add", "-A")
        self.git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "sealed")
        self.report = base / "report"
        self.report.mkdir()
        (self.report / "implementation.sha").write_text(self.git("rev-parse", "HEAD") + "\n")
        self.env = {**os.environ, "DETR_ROOT": str(base), "DETR_PYTHON": sys.executable}

    def tearDown(self):
        self.tmp.cleanup()

    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.code.parent), *args], check=True, capture_output=True,
                              text=True).stdout.strip()

    def change(self, name):
        (self.code / name).write_text("v2\n")
        self.git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", f"change {name}")

    def retry(self, *args):
        return subprocess.run(["bash", str(self.code / "kdg161_workflow.sh"), "b-retry", *args],
                              capture_output=True, text=True, env=self.env)

    def test_refuses_code_changes_beyond_the_fix(self):
        self.change("quant/other.py")
        result = self.retry(str(self.report), "r2")
        self.assertEqual(result.returncode, 2)
        self.assertIn("rtdetr_vs_yolo26/quant/other.py", result.stderr)
        self.assertFalse((self.report / "retry-r2.json").exists())

    def test_fix_passes_the_guard_and_completed_stages_are_required(self):
        self.change("quant/kdg158_deploy.py")
        result = self.retry(str(self.report), "r2")
        self.assertEqual(result.returncode, 2)
        self.assertIn("Missing", result.stderr)
        for name in ("A/summary.json", "C/summary.json", "preregistration.json"):
            (self.report / name).parent.mkdir(exist_ok=True)
            (self.report / name).write_text("{}")
        (self.report / "B-r2").mkdir()
        result = self.retry(str(self.report), "r2")
        self.assertEqual(result.returncode, 2)
        self.assertIn("choose another NAME", result.stderr)
        self.assertFalse((self.report / "retry-r2.json").exists())

    def test_usage(self):
        self.assertEqual(self.retry(str(self.report)).returncode, 2)
        self.assertEqual(self.retry(str(self.report), "bad/name").returncode, 2)


if __name__ == "__main__":
    unittest.main()
