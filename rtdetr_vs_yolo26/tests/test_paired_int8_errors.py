"""CPU integration checks for the two #151 operating points and their evidence."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import paired_int8_errors as paired


def gt(i, image=1, x=0, **extra):
    return {"id": i, "image_id": image, "category_id": 1, "bbox": [x, 0, 10, 10], **extra}


def det(score, image=1, x=0, w=10):
    return {"image_id": image, "category_id": 1, "bbox": [x, 0, w, w], "score": score}


class PairedInt8Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        self.annotations = self.d / "annotations.json"
        self.annotations.write_text(json.dumps({
            "images": [{"id": i, "file_name": f"image_{i}.png"} for i in (1, 2, 3)],
            "categories": [{"id": 1, "name": "spatter"}, {"id": 2, "name": "slag"}],
            "annotations": [gt(101), gt(102, 2)],
        }))
        # Third image is negative. One FP in three images is feasible at a budget of 0.34.
        self.write_pred("fp16", [det(.9), det(.35, 2), det(.6, 3)])
        self.write_pred("int8", [det(.4), det(.9, 2), det(.7, 3)])

    def write_pred(self, backend_precision, rows, **extra):
        meta = {"backend": "tensorrt", "precision": backend_precision, "preprocess": "default",
                "engine": f"/outputs/KDG18_s43/quant/{backend_precision}.engine",
                "engine_sha256": ("a" if backend_precision == "fp16" else "b") * 64,
                "ids": [1, 2, 3], "results": rows}
        meta.update(extra)
        (self.d / f"{backend_precision}.json").write_text(json.dumps(meta))

    def execute(self, folder="out", extra=()):
        args = paired.parse_args(["--annotations", str(self.annotations), "--fp16", str(self.d / "fp16.json"),
                                  "--int8", str(self.d / "int8.json"), "--output", str(self.d / folder),
                                  "--class-name", "spatter", *extra])
        return paired.run(args)

    def test_reciprocal_gt_transitions_and_empty_images_in_fppi(self):
        report = self.execute(extra=["--fp-per-image", ".34"])
        fixed = report["classes"]["spatter"]["fixed"]
        self.assertEqual(fixed["paired"], {"retained": 0, "lost": 1, "gained": 1, "missed_both": 0})
        self.assertEqual(fixed["int8"]["fp_per_image"], 1 / 3)
        budget = report["classes"]["spatter"]["budget"]
        self.assertEqual(budget["paired"]["retained"], 2)
        self.assertEqual(budget["int8"]["cutoff"], .4)
        self.assertIsNone(budget["recall_delta_ci"])
        self.assertEqual(fixed["recall_delta_pp"], 0)
        self.assertEqual(fixed["recall_delta_ci"]["percentiles_2_5_and_97_5_pp"], [-100., 100.])
        cases = [json.loads(s) for s in (self.d / "out/cases.jsonl").read_text().splitlines()]
        row = next(row for row in cases if row["state"] == "lost" and row["point"] == "fixed")
        self.assertEqual(row["gt_id"], 101)
        self.assertEqual(row["best_overlap_on_missed_side"]["score"], .4)
        self.assertEqual(row["best_overlap_on_missed_side"]["iou"], 1.)
        probes = json.loads((self.d / "out/probe_images.json").read_text())
        self.assertEqual(probes["image_ids"], [1, 2])
        self.assertEqual(probes["predictions_sha256"], {
            p: report["predictions"][p]["file_sha256"] for p in paired.ENGINES})

    def test_locked_thresholds_applied_without_refitting(self):
        self.execute(extra=["--fp-per-image", ".34", "--class-score", "spatter=.36"])
        locked = self.d / "out/thresholds.json"
        self.write_pred("int8", [det(.99), det(.55, 3), det(.5, 3, 100)])
        second = self.execute("second", ["--locked-thresholds", str(locked)])
        point = second["classes"]["spatter"]["budget"]["int8"]
        self.assertEqual(point["cutoff"], .4)
        self.assertEqual(point["fp_per_image"], 2 / 3)
        self.assertEqual(second["classes"]["spatter"]["fixed"]["fp16"]["cutoff"], .36)
        self.assertIsNone(second["classes"]["spatter"]["budget"]["recall_delta_ci"])
        self.assertTrue(second["same_annotations_as_threshold_fit"])
        # This split has new images. COCO IDs are local to each annotation file.
        new_split = json.loads(self.annotations.read_text())
        for image in new_split["images"]:
            image["file_name"] = "held_" + image["file_name"]
        self.annotations.write_text(json.dumps(new_split))
        held = self.execute("held", ["--locked-thresholds", str(locked)])
        self.assertFalse(held["same_annotations_as_threshold_fit"])
        self.assertIsNotNone(held["classes"]["spatter"]["budget"]["recall_delta_ci"])
        self.write_pred("int8", [], engine_sha256="e" * 64)
        with self.assertRaisesRegex(ValueError, "Locked policy"):
            self.execute("wrong-engine", ["--locked-thresholds", str(locked)])
        self.assertFalse((self.d / "wrong-engine").exists())

    def test_budget_never_splits_score_ties_and_can_disable_all(self):
        self.assertIsNone(paired.budget_threshold([(.9, "tp"), (.9, "fp")], 0))
        self.assertEqual(paired.budget_threshold([(.9, "tp"), (.7, "fp"), (.7, "fp")], 1), .9)
        self.assertIsNone(paired.budget_threshold([], 1))

    def test_score_order_greedy_one_to_one_and_ignored_crowds(self):
        annotations = [gt(10), gt(11, x=30, ignore=1),
                       {**gt(12, x=60, iscrowd=1), "bbox": [60, 0, 80, 80]}]
        dets = [det(.8), det(.9), det(.7, x=30), det(.6, x=30),
                det(.55, x=60, w=2), det(.51, x=65, w=3)]
        events, hits = paired.classify(annotations, dets, .5)
        self.assertEqual(set(hits), {10})
        self.assertEqual(hits[10]["score"], .9)
        self.assertEqual(dict(events), {.9: "tp", .8: "fp", .7: "ignored", .6: "fp",
                                       .55: "ignored", .51: "ignored"})

    def test_full_coverage_engine_and_preprocess_gates(self):
        bad = [({"ids": [1, 2]}, "every GT image"), ({"ids": [1, 1, 3]}, "every GT image"),
               ({"preprocess": "cv2_reduced2"}, "identical preprocessing"),
               ({"engine_sha256": "oops"}, "engine_sha256"), ({"precision": "fp16"}, "int8 predictions"),
               ({"engine": "/outputs/KDG18_s44/quant/int8.engine"}, "different runs")]
        for extra, error in bad:
            with self.subTest(extra=extra):
                self.write_pred("int8", [], **extra)
                with self.assertRaisesRegex(ValueError, error):
                    self.execute()
                self.assertFalse((self.d / "out").exists())

    def test_bootstrap_resamples_images_together_and_handles_absent_class(self):
        # The two GT on each image cancel; an object-wise bootstrap would give a nonzero width.
        rows = [{"image_id": image, "state": s} for image in (1, 2) for s in ("lost", "gained")]
        interval = paired.recall_delta_interval(rows, {1, 2, 3}, 100, 2)
        self.assertEqual(interval["percentiles_2_5_and_97_5_pp"], [0., 0.])
        self.assertLess(interval["nonempty_draws"], 100)
        self.assertIsNone(paired.recall_delta_interval([], {1, 2}, 10, 2))

    def test_existing_output_not_overwritten(self):
        self.execute()
        path = self.d / "out/summary.json"
        previous = path.read_bytes()
        with self.assertRaises(FileExistsError):
            self.execute()
        self.assertEqual(previous, path.read_bytes())


if __name__ == "__main__":
    unittest.main()
