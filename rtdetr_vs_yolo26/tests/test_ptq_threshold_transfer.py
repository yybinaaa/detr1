"""CPU tests for threshold fitting on byte-disjoint validation folds."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import ptq_threshold_transfer as transfer


def manifest_for(images, sha):
    return {"fingerprint": {"instances_val.json": sha}, "problem_counts": {}, "splits": {"val": {
        "annotation_sha256": sha,
        "images": [dict(row, sha256=hashlib.sha256(str(min(i, 3)).encode()).hexdigest())
                   for i, row in images.items()]}}}


class ThresholdTransferTests(unittest.TestCase):
    def test_hash_groups_stay_together_and_ignore_input_order(self):
        images = {i: {"id": i, "file_name": f"{i}.png"} for i in range(5)}
        m = manifest_for(images, "annotations")
        folds, n = transfer.make_folds(m, images, "annotations", 151)
        self.assertEqual(n, 4)
        self.assertEqual(sorted(map(len, folds)), [2, 3])
        self.assertEqual(set(folds[0]) & set(folds[1]), set())
        self.assertEqual(set(folds[0] + folds[1]), set(images))
        self.assertTrue(any({3, 4}.issubset(f) for f in folds))
        m["splits"]["val"]["images"].reverse()
        self.assertEqual(folds, transfer.make_folds(m, images, "annotations", 151)[0])

    def test_fold_guards_include_annotation_hash_per_image_hash_and_identity(self):
        images = {i: {"id": i, "file_name": f"{i}.png"} for i in range(3)}
        for change in ("annotations", "fingerprint", "no_sha", "wrong_file", "duplicate_id", "one_group"):
            with self.subTest(change=change):
                m = manifest_for(images, "good")
                val = m["splits"]["val"]
                if change == "annotations":
                    val["annotation_sha256"] = "other"
                elif change == "fingerprint":
                    m["fingerprint"]["instances_val.json"] = "other"
                elif change == "no_sha":
                    val["images"][0].pop("sha256")
                elif change == "wrong_file":
                    val["images"][0]["file_name"] = "other"
                elif change == "duplicate_id":
                    val["images"][0]["id"] = 1
                else:
                    for row in val["images"]:
                        row["sha256"] = "a" * 64
                with self.assertRaises(ValueError):
                    transfer.make_folds(m, images, "good", 151)

    def test_out_of_fold_cutoffs_ties_overruns_and_pooled_denominators(self):
        events = [{"fp16": [(.9, "tp"), (.8, "fp"), (.8, "fp"), (.5, "tp")],
                   "int8": [(.7, "tp"), (.6, "fp"), (.6, "fp"), (.4, "tp")]},
                  {"fp16": [(.93, "tp"), (.85, "fp"), (.3, "ignored")],
                   "int8": [(.72, "tp"), (.71, "fp"), (.65, "ignored")]}]
        result = transfer.evaluate_budget(events, [3, 2], [2, 1], .5)
        f0, f1 = result["fold_results"]
        self.assertEqual(f0["fit_cutoffs"], {"fp16": .3, "int8": .65})
        self.assertEqual(f1["fit_cutoffs"], {"fp16": .9, "int8": .7})
        self.assertEqual(f0["fit_operating_points"]["int8"]["ignored_detections"], 1)
        self.assertGreater(f0["held_out"]["int8_shared"]["fp_per_image"], .5)
        self.assertEqual(f1["held_out"]["int8_refit"]["fp"], 1)
        pooled = result["pooled"]
        self.assertEqual(pooled["fp16_reference"]["recall"], 1)
        self.assertEqual(pooled["int8_shared"]["recall"], 2 / 3)
        self.assertEqual(pooled["int8_refit"]["fp_per_image"], 1 / 5)
        self.assertEqual(pooled["int8_shared"]["fp_per_image"], 2 / 5)
        self.assertAlmostEqual(pooled["int8_refit"]["recall_delta_vs_fp16_pp"], -100 / 3)
        # Changing the assessed fold cannot alter its own thresholds.
        events[0]["int8"].append((.99, "fp"))
        rerun = transfer.evaluate_budget(events, [3, 2], [2, 1], .5)
        self.assertEqual(rerun["fold_results"][0]["fit_cutoffs"], f0["fit_cutoffs"])

    def test_empty_class_and_no_admissible_threshold(self):
        events = [{"fp16": [], "int8": [(.9, "fp")]}, {"fp16": [(.6, "fp")], "int8": []}]
        out = transfer.evaluate_budget(events, [1, 3], [0, 0], 0)
        for res in out["fold_results"]:
            self.assertEqual(res["fit_cutoffs"], dict(fp16=None, int8=None))
        for p in out["pooled"].values():
            self.assertIsNone(p["recall"])
            self.assertEqual(p["fp_per_image"], 0)

    def test_saved_report_end_to_end_with_verified_fixture_receipts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / "KDG18_s43"
            qdir = run / "quant"
            qdir.mkdir(parents=True)
            imgs = {i: {"id": i, "file_name": f"{i}.png"} for i in range(1, 6)}
            def write(path, obj):
                path.write_text(json.dumps(obj), encoding="utf-8")
            ann = root / "annotations.json"
            gts = [{"id": i, "image_id": i, "category_id": 1, "bbox": [0, 0, 10, 10]} for i in (1, 4)]
            gts.append({"id": 15, "image_id": 5, "category_id": 1, "bbox": [0, 0, 10, 10], "iscrowd": 1})
            write(ann, {"images": list(imgs.values()), "categories": [
                {"id": 1, "name": "slag"}, {"id": 2, "name": "weld"}], "annotations": gts})
            sha = hashlib.sha256(ann.read_bytes()).hexdigest()
            manifest = root / "manifest.json"
            write(manifest, manifest_for(imgs, sha))
            write(qdir / "export.json", {"experiment": "KDG18", "seed": 43})
            for p, score, h in (("fp16", .9, "a"), ("int8", .7, "b")):
                write(qdir / f"{p}_build.json", {"engine_sha256": h * 64})
                write(qdir / f"tensorrt_{p}_metrics.json", {"images": len(imgs), "annotations_sha256": sha})
                write(qdir / f"tensorrt_{p}_predictions.json", {
                    "backend": "tensorrt", "precision": p, "engine": str(qdir / f"{p}.engine"),
                    "engine_sha256": h * 64, "preprocess": "default", "ids": list(imgs),
                    "results": [{"image_id": g["image_id"], "category_id": 1, "bbox": g["bbox"],
                                 "score": score} for g in gts]})
            args = transfer.parse_args(["--run", str(run), "--annotations", str(ann),
                                        "--split-manifest", str(manifest), "--output", str(root / "out")])
            with patch.object(transfer, "verify_archived_receipts", return_value={"commit": "fixture"}) as verify:
                transfer.run(args)
                verify.assert_called_once_with(qdir, "KDG18", 43)
                result = json.loads((args.output / "summary.json").read_text())
                self.assertEqual(result["budgets"], [.1, .5, 1])
                self.assertEqual(result["classes"]["weld"][0]["pooled"]["int8_refit"]["evaluable_gt"], 0)
                pooled = result["classes"]["slag"][0]["pooled"]
                self.assertEqual(pooled["int8_shared"]["tp"], 0)
                self.assertEqual(pooled["int8_refit"]["tp"], 2)
                self.assertEqual(pooled["int8_refit"]["ignored_detections"], 1)
                with self.assertRaises(FileExistsError):
                    transfer.run(args)
                args.output = root / "bad"
                write(qdir / "int8_build.json", {"engine_sha256": "c" * 64})
                with self.assertRaisesRegex(ValueError, "engine_sha256"):
                    transfer.run(args)
                self.assertFalse(args.output.exists())


if __name__ == "__main__":
    unittest.main()
