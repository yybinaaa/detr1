import copy
import json
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import kdg158_deploy as deploy


def fixtures():
    images = {i: {"id": i, "file_name": f"{i}.jpg", "width": 32, "height": 16} for i in (1, 2)}
    cats = {i: {"name": name, "id": i} for i, name in enumerate(deploy.CRITICAL)}
    gt = defaultdict(list)
    pred = {"ids": [1, 2], "results": []}
    for iid in images:
        for cid in cats:
            g = {"image_id": iid, "category_id": cid, "id": 10 * iid + cid, "bbox": [0, 0, 10, 10]}
            gt[cid, iid].append(g)
            pred["results"].append({**g, "score": .9})
            pred["results"].append({**g, "bbox": [20, 0, 2, 2], "score": .3 if iid == 1 else .6})
    return images, cats, gt, pred


class Deploy158Test(unittest.TestCase):
    def test_formal_preflight_binds_engine_calibration_and_actual_validation_images(self):
        images = {i: {"id": i, "file_name": f"{i}.jpg", "width": 10, "height": 10,
                      "sha256": f"{i:064x}"} for i in range(349)}
        cats = {i: {"id": i, "name": n} for i, n in enumerate(deploy.common.CLASSES)}
        ann_sha = "f" * 64
        val = {"images": list(images.values()), "annotation_sha256": ann_sha}
        split = {"splits": {"val": val}, "problem_counts": {}, "fingerprint": {"instances_val.json": ann_sha}}
        engine = {"experiment": "KDG18", "seed": 42, "sha256": deploy.ENGINE_SHA}
        build = {"tensorrt": "10.13.3.9", "calibrator": "IInt8EntropyCalibrator2", "calibration_images": 500,
                 "calibration_list": "calib", "calibration_list_sha256": deploy.BASELINE_LIST_SHA}
        args = SimpleNamespace(run=Path("historical"), field_coco=None)
        with ExitStack() as st:
            st.enter_context(patch.object(deploy.paired, "read_gt", return_value=(images, cats, defaultdict(list), ann_sha)))
            st.enter_context(patch.object(deploy.paired, "load", return_value=(split, "split-sha")))
            image_lock = st.enter_context(patch.object(deploy, "lock_images",
                                                      side_effect=lambda root, ims: {"images": list(ims.values())}))
            receipt = st.enter_context(patch.object(deploy, "verify_archived_receipts", return_value={"commit": "151"}))
            st.enter_context(patch.object(deploy, "measured_engine", return_value=engine))
            st.enter_context(patch.object(deploy, "read_json", return_value=build))
            st.enter_context(patch.object(deploy.common, "sha256", return_value=deploy.BASELINE_LIST_SHA))
            inputs, _ = deploy.prepare_inputs(args)
            self.assertEqual(sum(map(len, inputs["fold_ids"])), 349)
            receipt.assert_called_once_with(args.run / "quant", "KDG18", 42)
            engine["sha256"] = "different"
            with self.assertRaisesRegex(ValueError, "original #151"):
                deploy.prepare_inputs(args)
            engine["sha256"] = deploy.ENGINE_SHA
            build["calibrator"] = "IInt8MinMaxCalibrator"
            with self.assertRaisesRegex(ValueError, "calibration recipe"):
                deploy.prepare_inputs(args)
            image_lock.side_effect = lambda root, ims: {"images": [{**images[0], "sha256": "changed"}]}
            with self.assertRaisesRegex(ValueError, "image bytes differ"):
                deploy.prepare_inputs(args)

    def test_measured_rounds_discard_warmup_capture_all_ids_and_pool_totals(self):
        images = list(fixtures()[0].values())
        calls = []
        def fake_pass(backend, family, images, arm, image_root, detections=None):
            calls.append((arm, detections is not None))
            if detections is not None:
                detections.append({"image_id": 1})
            # deliberately different totals and stage distributions
            return {**{k: [1., 3.] for k in deploy.STAGES}, "total": [len(calls), 120. if arm == "default" else 70.]}

        backend = Mock()
        with patch.object(deploy.pipeline, "steps", return_value=(None, None, lambda p: ("tensor", None, None))), \
             patch.object(deploy, "timed_pass", side_effect=fake_pass):
            rounds, pred = deploy.measure_pair(backend, Path("."), images, "cv2_reduced2", True)
        self.assertEqual(backend.call_count, 100)
        self.assertEqual([b for _, b in calls], [True, True] + [False] * 8)
        ab = ["default", "cv2_reduced2"]
        self.assertEqual([r["order"] for r in rounds], [ab, ab[::-1], ab, ab[::-1]])
        self.assertEqual(pred["default"]["ids"], [1, 2])
        result = deploy.timing_summary(rounds, ab)
        self.assertEqual(result["pooled"]["arms_ms"]["default"]["total"], {"n": 8, "p50": 65., "p95": 120.})
        self.assertEqual(result["rounds"][0]["arms_ms"]["default"]["read"]["n"], 2)
        self.assertAlmostEqual(result["pooled"]["change_percent"]["total"]["p95"], 100 * (70/120 - 1))

    def test_real_timed_pass_uses_requested_image_root_and_detector(self):
        info = {"id": 19, "file_name": "odd.jpg", "width": 31, "height": 17}
        outputs = {"labels": np.array([[0]]), "scores": np.array([[.8]]),
                   "boxes": np.array([[[0., 0., 1280., 1280.]]])}
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            Image.new("RGB", (31, 17), (50, 60, 70)).save(root / "odd.jpg")
            dets = []
            timing = deploy.timed_pass(lambda x: outputs, "rtdetr", [info], "pil_draft",
                                       image_root=root, detections=dets)
        self.assertEqual(dets[0]["image_id"], 19)
        self.assertTrue(np.allclose(dets[0]["bbox"], [0, 0, 31, 17]))
        self.assertAlmostEqual(timing["total"][0], sum(timing[k][0] for k in deploy.STAGES))

    def test_folds_are_fit_on_default_only_and_independent_cutoffs_never_refit(self):
        images, cats, gt, reference = fixtures()
        variant = copy.deepcopy(reference)
        for d in variant["results"]:
            if d["bbox"][0] == 0:
                d["score"] = .45
        preds = {"default": reference, "pil_draft": variant}
        scores, cut = deploy.frozen_metrics(images, cats, gt, preds, [[1], [2]])
        row = scores["porosity"]
        self.assertEqual([f["cutoff"] for f in row["held"]], [.6, .3])
        self.assertEqual(row["pooled"]["pil_draft"]["tp"], 1)
        self.assertEqual(row["pooled"]["default"]["tp"], 2)
        self.assertEqual(cut["porosity"], {"full": .3, "held": [.6, .3]})
        scores, _ = deploy.frozen_metrics(images, cats, gt, preds, [[1, 2]],
                                          {k: {**v, "full": .8} for k, v in cut.items()})
        self.assertEqual(scores["porosity"]["pooled"]["pil_draft"]["tp"], 0)
        self.assertEqual(scores["porosity"]["held"][0]["cutoff"], .8)

    def test_gates_check_budget_denominators_and_exact_boundaries(self):
        c = "cv2_reduced2"
        rate = {"tp": 50, "evaluable_gt": 100, "fp_per_image": .8}
        classes = {name: {"pooled": {"default": rate.copy(), c: {**rate, "tp": 49}}} for name in deploy.CRITICAL}
        ap = {"default": .50, c: .497}
        latency = {"change_percent": {"total": {"p95": -20.}}}
        self.assertTrue(deploy.verdict(c, ap, classes, latency)["passed"])
        classes["slag"]["pooled"][c]["fp_per_image"] = 1.01
        self.assertFalse(deploy.verdict(c, ap, classes, latency)["passed"])
        classes["slag"]["pooled"][c].update(fp_per_image=.8, evaluable_gt=0, tp=0)
        decision = deploy.verdict(c, ap, classes, latency)
        self.assertIsNone(decision["critical_classes"]["slag"]["recall_delta_pp"])
        self.assertFalse(decision["passed"])

    def test_official_coco_metrics_use_every_image_and_the_dedicated_evaluator(self):
        images, cats, gt, pred = fixtures()
        annotations = [dict(g, area=100, iscrowd=0) for rows in gt.values() for g in rows]
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            annotation = root / "annotations.json"
            predictions = root / "default_predictions.json"
            deploy.common.save_json(annotation, {"info": {}, "images": list(images.values()),
                                    "categories": list(cats.values()), "annotations": annotations})
            deploy.common.save_json(predictions, pred)
            self.assertAlmostEqual(deploy.official_ap(sys.executable, annotation, predictions, 2), 1.)
            self.assertTrue((root / "default_metrics.json").is_file())

    def test_independent_manifest_covers_all_filenames_and_is_disjoint_by_workpiece_and_bytes(self):
        split = {"splits": {k: {"images": [{"file_name": k, "sha256": k}]} for k in ("train", "val")}}
        field = [{"file_name": "x", "sha256": "x"}]
        maps = {"train": {"train": "T"}, "val": {"val": "V"}, "field": {"x": "I"}}
        self.assertEqual(deploy.independent_workpieces(maps, split, field)["field"], ["I"])
        with self.assertRaisesRegex(ValueError, "workpieces overlap"):
            deploy.independent_workpieces({**maps, "field": {"x": "V"}}, split, field)
        with self.assertRaisesRegex(ValueError, "bytes overlap"):
            deploy.independent_workpieces(maps, split, [{"file_name": "x", "sha256": "train"}])
        with self.assertRaisesRegex(ValueError, "every image"):
            deploy.independent_workpieces({**maps, "train": {}}, split, field)

    def test_execution_writes_new_per_pair_artifacts_and_unlabelled_field_only_times(self):
        images, cats, gt, ref = fixtures()
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            run = root / "historical"
            run.mkdir()
            sentinel = run / "original"
            sentinel.write_bytes(b"historical")
            for row in images.values():
                (root / row["file_name"]).write_bytes(str(row["id"]).encode())
            locked = deploy.lock_images(root, images)
            (root / "val.json").write_bytes(b"fixture")
            locked["annotations_sha256"] = deploy.common.sha256(root / "val.json")
            inputs = {"fold_ids": [[1], [2]], "engine": {"engine": "orig", "ap50_95": .49}, "tensorrt_build": "mock",
                      "datasets": {"validation": locked}}
            data = {"validation": (images, cats, gt, root / "val.json"), "field": (images, None, None, None)}
            args = SimpleNamespace(run=run, output=root/"new", device="cuda:0", field_coco=root/"field.json",
                                   field_images=root/"images", workpieces=None, eval_python=sys.executable)
            def pair(_, root, images, candidate, labelled):
                rows = [{"image_id": r["id"], **dict.fromkeys([*deploy.STAGES, "total"], 1.)} for r in images]
                samples = {"default": rows, candidate: rows}
                order = ["default", candidate]
                rounds = [{"round": n+1, "order": order[::1 if n%2 == 0 else -1], "samples": samples} for n in range(4)]
                default = copy.deepcopy(ref)
                if candidate == "pil_draft":
                    for det in default["results"]:
                        det["score"] = .15
                return rounds, {"default": default, candidate: ref} if labelled else {}
            with ExitStack() as patches:
                patches.enter_context(patch.object(deploy, "prepare_inputs", return_value=(inputs, data["validation"])))
                field = patches.enter_context(patch.object(deploy, "prepare_field", return_value=(locked, data["field"])))
                patches.enter_context(patch.dict(sys.modules, tensorrt=SimpleNamespace(__version__="mock")))
                patches.enter_context(patch.object(deploy, "gpu_settings", return_value="settings"))
                patches.enter_context(patch.object(deploy.common, "environment_record", return_value={}))
                patches.enter_context(patch.object(deploy, "TensorRTBackend"))
                patches.enter_context(patch.object(deploy, "measure_pair", side_effect=pair))
                official = patches.enter_context(patch.object(deploy, "official_ap", side_effect=[.50,.50,.499,.50] * 2))
                report = deploy.run(args)
                with self.assertRaisesRegex(ValueError, "outside source"):
                    deploy.run(args)
                rejected_dir = root / "rejected-field"
                field.side_effect = ValueError("Field workpieces overlap training or validation")
                rejected = deploy.run(SimpleNamespace(**{**vars(args), "output": rejected_dir}))
            self.assertEqual(official.call_count, 8)
            self.assertEqual(rejected["independent_acceptance"], "unverified_field_evidence")
            self.assertIn("overlap", rejected["field_error"]["reason"])
            self.assertIn("validation", json.loads((rejected_dir / "summary.json").read_text())["datasets"])
            primary, backup = (report["datasets"]["validation"][c] for c in deploy.CANDIDATES)
            self.assertEqual(primary["frozen_default_cutoffs"], backup["frozen_default_cutoffs"])
            self.assertEqual(backup["classes"]["porosity"]["pooled"]["default"]["tp"], 0)
            self.assertAlmostEqual(primary["default_ap_delta_vs_151_pp"], 1.)
            self.assertAlmostEqual(backup["default_ap_drift_vs_primary_pair_pp"], -.1)
            self.assertEqual(sentinel.read_bytes(), b"historical")
            self.assertEqual(list(run.iterdir()), [sentinel])
            self.assertEqual(report["independent_acceptance"], "pending_no_labelled_independent_workpieces")
            for c in deploy.CANDIDATES:
                self.assertEqual(report["datasets"]["field"][c]["status"], "timing_only")
                self.assertNotIn("decision", report["datasets"]["field"][c])
                val = args.output / "validation" / c
                self.assertEqual(len(json.loads((val / "latency_samples.json").read_text())), 4)
                self.assertTrue((val / "comparison.json").is_file())


if __name__ == "__main__":
    unittest.main()
