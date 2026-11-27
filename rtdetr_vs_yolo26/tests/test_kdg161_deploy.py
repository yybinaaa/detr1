"""Scientific gates and real JPEG routing at the #161 A/B entry points."""
from collections import defaultdict
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import kdg161_deploy as deploy
from quant import kdg161_deploy_timing as timing
from quant import kdg161_points as points
from quant import kdg161_stats as stats
from quant.ptq_trial import read_json


def fixture():
    images = {i: {"id": i, "width": 8, "height": 6, "file_name": f"{i}.jpg"} for i in (5, 7, 9, 11)}
    cats = {0: {"name": "spatter", "id": 0}}
    gt = defaultdict(list)
    records = []
    for iid in images:
        g = {"image_id": iid, "category_id": 0, "bbox": [0, 0, 2, 2], "id": 100+iid}
        gt[0, iid].append(g)
        records.append({**g, "score": .95})
        records.append({**g, "bbox": [3, 3, 1, 1], "score": .70 if iid < 9 else .85})
    return images, cats, gt, {"ids": list(images), "results": records}


class OperatingTest(unittest.TestCase):
    def test_published_source_files_and_anchors_match_the_real_158_artifacts(self):
        archive = deploy.ARCHIVE
        manifest = read_json(archive / "native/B/input_manifest.json")
        files = read_json(archive / "checks/server_output_manifest.json")["files"]
        locked = manifest["datasets"]["validation"]
        self.assertEqual(manifest["engine"]["sha256"], deploy.old.ENGINE_SHA)
        self.assertEqual(set(locked["evaluable_gt"]), set(deploy.common.CLASSES))
        self.assertEqual([len(fold) for fold in manifest["fold_ids"]], [175, 174])
        self.assertEqual([sum(min(r["width"], r["height"]) >= n for r in locked["images"])
                          for n in timing.ROUTES.values()], [129, 286])
        default_hashes = []
        for partner in deploy.old.CANDIDATES:
            root = archive / "native/B/validation" / partner
            row = read_json(root / "comparison.json")
            for arm in ("default", partner):
                fn = f"B/validation/{partner}/{arm}_predictions.json"
                binding = files[fn]
                self.assertEqual(binding["path"], "/home/seu/Desktop/detr/reports/kdg158-86ia5x13/" + fn)
                self.assertEqual(binding["stat"]["size"], binding["bytes"])
                self.assertEqual(len(binding["sha256"]), 64)
                ap = read_json(root / f"{arm}_metrics.json")
                self.assertEqual((ap["images"], ap["metrics"][0]), (349, row["ap50_95"][arm]))
                if arm == "default":
                    default_hashes.append(binding["sha256"])
            for name, (tp, den) in points.ANCHOR.items():
                orig = row["classes"][name]["pooled"]["default"]
                self.assertEqual((orig["tp"], orig["evaluable_gt"]), (tp, den))
            classes = {name: {"pooled": val["pooled"][partner]} for name, val in row["classes"].items()}
            decision = points.quality(row["ap50_95"][partner], row["ap50_95"]["default"],
                                      classes, points.ANCHOR)
            self.assertEqual(decision["critical"]["spatter"]["recall_delta_pp"],
                             row["decision"]["critical_classes"]["spatter"]["recall_delta_pp"])
        self.assertEqual(default_hashes, ["e657329104131002f7a60a77b7af66837200c7e58d66ffeec752d1e4754aa82d"]*2)

    def test_bootstrap_count_consumer_matches_fold_operating_points(self):
        images, cats, gt, pred = fixture()
        folds = [[5, 7], [9, 11]]
        e = points.events_for_stream(images, cats, gt, pred)
        cuts = {p: points.fit_cuts(e, folds, b)[0] for p, b in points.BUDGETS.items()}
        matrices = stats.count_matrix(images, cats, gt, pred, cuts, folds)
        for policy, held in cuts.items():
            ref = points.evaluate_points(e, images, folds, held)[0]["spatter"]["pooled"]
            self.assertEqual(list(matrices[f"{policy}/spatter"].sum(axis=0)), [ref["tp"], ref["evaluable_gt"]])

    def test_fit_only_other_fold_and_include_whole_score_ties(self):
        imgs, cats, gt, preds = fixture()
        events = points.events_for_stream(imgs, cats, gt, preds)
        ids = [[5, 7], [9, 11]]
        at_one, full = points.fit_cuts(events, ids, 1)
        self.assertEqual(at_one["spatter"], [.85, .7])
        self.assertEqual(full["spatter"], .7)
        margin, _ = points.fit_cuts(events, ids, .9)
        self.assertEqual(margin["spatter"], [.95, .95])
        stats, identities = points.evaluate_points(events, imgs, ids, margin)
        self.assertEqual(stats["spatter"]["pooled"]["tp"], 4)
        self.assertEqual(stats["spatter"]["pooled"]["fp"], 0)
        self.assertEqual(identities["spatter"][5]["hit_gt_ids"], [105])
        self.assertEqual(identities["spatter"][5]["excluded_fp_ranks"], [1])
        with self.assertRaises(ValueError):
            points.fit_cuts(events, [[5, 7], [9]], 1)

    def test_frozen_recall_anchors_and_absolute_fp_budget(self):
        def gate(name, tp, fp):
            classes = {k: {"pooled": {"tp": ref, "evaluable_gt": n, "images": 349,
                                     "fp": 349, "fp_per_image": 1.}} for k, (ref, n) in points.ANCHOR.items()}
            classes[name]["pooled"].update(tp=tp, fp=fp, fp_per_image=fp/349)
            return points.quality(.503, .506, classes, points.ANCHOR)
        for k, minimum in zip(points.CRITICAL, (107, 533, 320, 79)):
            self.assertTrue(gate(k, minimum, 349)["passed"])
            self.assertFalse(gate(k, minimum-1, 349)["passed"])
            self.assertFalse(gate(k, minimum, 350)["passed"])

    def test_grouped_workpieces_and_duplicate_bytes_never_split(self):
        rows = [{"id": i, "file_name": str(i), "sha256": h} for i, h in enumerate("abbcde")]
        mapping = dict(zip(map(str, range(6)), ["work1", "work1", "work2", "work3", "work4", "work5"]))
        folds = deploy.grouped_folds(rows, mapping)
        self.assertTrue(any({0, 1, 2}.issubset(f) for f in folds))
        self.assertEqual(sorted(folds[0] + folds[1]), list(range(6)))
        with self.assertRaises(ValueError):
            deploy.grouped_folds(rows, {"0": "work1"})

    def test_winner_uses_policy_then_spatter_before_p95(self):
        def candidate(stream, policy, recall, latency):
            return {"stream": stream, "passed": True, "policy": policy, "p95_ms": latency,
                    "quality": {"critical": {c: {"recall_delta_pp": recall} for c in points.CRITICAL}}}
        runs = {"B2": candidate("B2", "A1", 3, 5), "B1": candidate("B1", "A2", 0, 22),
                "pil_draft": candidate("pil_draft", "A2", 1, 28)}
        self.assertEqual(deploy.select_winner(runs)["stream"], "pil_draft")
        self.assertIsNone(deploy.select_winner({}))


class OnlineResumeTest(unittest.TestCase):
    """Issue #161 B: the manifest root is a JSON string and no stream passed A (zero-candidate branch)."""

    def test_zero_candidate_online_rechecks_string_root_and_writes_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images_dir = root / "images"
            images_dir.mkdir()
            rows, images = [], {}
            for iid in (3, 4):
                Image.new("RGB", (8, 6)).save(images_dir / f"{iid}.jpg")
                images[iid] = {"id": iid, "width": 8, "height": 6, "file_name": f"{iid}.jpg"}
            ann = root / "ann.json"
            deploy.common.save_json(ann, {"images": list(images.values()), "annotations": [], "categories": []})
            locked = deploy.old.lock_images(images_dir, images)
            self.assertIsInstance(locked["root"], str)
            locked["annotations_sha256"] = deploy.common.sha256(ann)
            inputs = {"datasets": {"validation": locked}, "engine": {"engine": "unused"}, "fold_ids": [[3], [4]]}
            offline = root / "A"
            offline.mkdir()
            deploy.common.save_json(offline / "input_manifest.json", inputs)
            for name in ("stats_inputs.json", "routing.json"):
                deploy.common.save_json(offline / name, {"name": name})
            not_passed = {"policies": {p: {"quality": {"passed": False}} for p in points.POLICIES}}
            deploy.common.save_json(offline / "summary.json", {
                "complete": True, "engine_sha256": deploy.old.ENGINE_SHA,
                "stats_inputs_sha256": deploy.common.sha256(offline / "stats_inputs.json"),
                "routing_sha256": deploy.common.sha256(offline / "routing.json"),
                "input_manifest_sha256": deploy.common.sha256(offline / "input_manifest.json"),
                "streams": {name: not_passed for name in timing.STREAMS}})
            archive = root / "archive"
            deploy.common.save_json(archive / "checks/server_output_manifest.json", {"root": str(root / "server")})
            args = SimpleNamespace(offline=offline, output=root / "B-r2", run=root / "run", field_images=None,
                                   field_coco=None, device="cpu", eval_python=sys.executable, workpieces=None)
            data = (images, {}, {}, ann)
            with patch.object(deploy, "ARCHIVE", archive), \
                    patch.object(deploy, "validate_inputs", return_value=(read_json(offline / "input_manifest.json"), data)):
                report = deploy.online(args)
            self.assertIsNone(report["winner"])
            self.assertEqual({r["status"] for r in report["runs"].values()}, {"not_eligible_offline"})
            self.assertEqual(read_json(root / "B-r2/summary.json")["independent_acceptance"], "not_eligible")


class TimingTest(unittest.TestCase):
    def test_online_field_pass_uses_locked_full_cutoffs_and_native_unfiltered_coco_ap(self):
        cats = {i: {"id": i, "name": n} for i, n in enumerate(deploy.common.CLASSES)}
        row = {"id": 2, "width": 32, "height": 16, "file_name": "test.jpg"}
        raw = {"scores": np.array([[.90]*6]), "labels": np.array([list(cats)]),
               "boxes": np.array([[[0., 0., 640., 640.]]*6])}
        annotation = [{"id": i+10, "image_id": 2, "category_id": i, "bbox": [0, 0, 16, 8],
                       "area": 128, "iscrowd": 0} for i in cats]
        cuts = {n: .50 for n in deploy.common.CLASSES}
        candidate = {"policies": {"A0": {"full": cuts}, "A2": {"full": cuts}}}
        base = {"streams": {n: candidate for n in ("default", "pil_draft")}}
        with tempfile.TemporaryDirectory() as tmp, patch.object(deploy.old, "gpu_settings", return_value="mock"):
            root = Path(tmp)
            path = root / "ann.json"
            Image.new("RGB", (32, 16)).save(root / "test.jpg")
            deploy.common.save_json(path, {"info": {}, "categories": list(cats.values()), "images": [row],
                                           "annotations": annotation})
            images, cats, gt, _ = deploy.old.paired.read_gt(path)
            result = deploy.evaluate_pair(SimpleNamespace(eval_python=sys.executable), (images, cats, gt, path),
                                          {"root": str(root), "images": [row]}, root / "out",
                                          "pil_draft", "A2", base, lambda _:raw, [[2]], False)
            self.assertTrue(result["quality"]["passed"])
            self.assertEqual(result["classes"]["pil_draft"]["spatter"]["pooled"]["tp"], 1)
            self.assertEqual(result["original_default_classes"]["spatter"]["pooled"]["fp"], 0)
            self.assertAlmostEqual(result["ap50_95"]["pil_draft"], 1)
            self.assertEqual(result["same_run_ap_delta_pp"], 0)

    def test_composition_and_live_header_use_identical_boundary_and_preserve_raw_order(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(timing.ROUTES, {"B1": 8, "B2": 6}):
            root = Path(tmp)
            imgs, _, _, preds = fixture()
            sizes = [(8, 5), (8, 6), (8, 8), (8, 8)]
            formats = ["JPEG", "JPEG", "JPEG", "PNG"]
            for im, size, fmt in zip(imgs.values(), sizes, formats):
                Image.new("RGB", size).save(root / im["file_name"], format=fmt)
                im["width"], im["height"] = size
            def stream(scale):
                return {"data": {"ids": preds["ids"], "results": [
                    {**r, "score": r["score"]*scale} for r in preds["results"]]}}
            inputs = {"default": stream(1), "pil_draft": stream(.9)}
            routes = deploy.offline_routes(imgs.values(), root, inputs, root / "out")
            self.assertEqual(list(routes["B1"].values()), ["default", "default", "pil_draft", "default"])
            self.assertEqual(list(routes["B2"].values()), ["default", "pil_draft", "pil_draft", "default"])
            for iid, row in imgs.items():
                data = (root / row["file_name"]).read_bytes()
                selected, transform, decoded = timing.prepare(data, row, "B2")
                self.assertEqual(selected, routes["B2"][iid])
                self.assertEqual(transform(decoded)[2], (row["width"], row["height"]))
            b = inputs["B2"]["data"]
            self.assertEqual([r["score"] for r in b["results"] if r["image_id"] == 9], [.95*.9, .85*.9])

    def test_timed_rounds_apply_cutoff_and_keep_unfiltered_predictions_for_ap(self):
        class Backend:
            def __init__(self):
                self.calls = 0
            def __call__(self, x):
                self.calls += 1
                return {"scores": np.array([[.9, .4]]), "labels": np.array([[0, 0]]),
                        "boxes": np.array([[[0, 0, 120, 120], [100, 100, 200, 200]]])}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = {"file_name": "a.jpg", "width": 32, "height": 16, "id": 2}
            Image.new("RGB", (32, 16)).save(root / "a.jpg")
            backends = {arm: Backend() for arm in ("default", "B1")}
            cuts = {arm: {2: {0: v}} for arm, v in (("default", .5), ("B1", None))}
            rounds, preds, routes = timing.measure_pair(backends, root, [row], "B1", cuts)
            self.assertEqual([r["order"] for r in rounds], [["default", "B1"], ["B1", "default"]]*2)
            for arm in backends:
                self.assertEqual(backends[arm].calls, 55)
                self.assertEqual(len(preds[arm]["results"]), 2)
                for r in rounds:
                    self.assertEqual(r["samples"][arm][0]["active_rows"], int(arm=="default"))
            self.assertEqual(routes["B1"][2], "default")
            self.assertIsNone(deploy.exact_rows(preds["default"], preds["B1"]))
            preds["B1"]["results"][0]["score"] = 0.
            self.assertEqual(deploy.exact_rows(preds["default"], preds["B1"])["image_id"], 2)


if __name__ == "__main__":
    unittest.main()
