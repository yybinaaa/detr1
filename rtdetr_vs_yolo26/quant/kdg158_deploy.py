"""Recheck two JPEG preprocessors on the original #151 KDG18 s42 INT8 engine."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from pa18_metrics import CRITICAL, indexed_predictions
from quant import paired_int8_errors as paired
from quant import pipeline
from quant.evaluate_backend import TensorRTBackend
from quant.paired_timing import measured_engine
from quant.ptq_threshold_transfer import counts, make_folds, rates
from quant.ptq_trial import BASELINE_LIST_SHA, read_json, reserve_output, verify_archived_receipts
from quant.stage_timing import STAGES, timed_pass


CANDIDATES = ("cv2_reduced2", "pil_draft")
ENGINE_SHA = "1954528c229b208619b4ee26659f489d8c0647396d6d3dd8b5b85ed52386a578"


def lock_images(root, images):
    """Bind IDs, dimensions and actual encoded bytes before timing.

    root may be the string stored in an input manifest (JSON), as the #161 online re-checks pass it."""
    root = Path(root).resolve()
    rows = []
    for iid, image in sorted(images.items()):
        name = image["file_name"]
        path = (root / name).resolve()
        if root not in path.parents or Path(name).is_absolute() or min(image["width"], image["height"]) < 1:
            raise ValueError(f"Invalid image path or dimensions: {name}")
        rows.append({"id": iid, "file_name": name, "width": image["width"], "height": image["height"],
                     "sha256": common.sha256(path)})
    if not rows or len({r["file_name"] for r in rows}) != len(rows):
        raise ValueError("Require nonempty, unique image filenames")
    digest = hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    return {"root": str(root), "images": rows, "list_sha256": digest}


def independent_workpieces(workpieces, split, field_images):
    known = {part: split["splits"][part]["images"] for part in ("train", "val")}
    groups = {}
    for part, images in {**known, "field": field_images}.items():
        mapping = workpieces[part]
        if (set(mapping) != {im["file_name"] for im in images}
                or any(not isinstance(w, str) or not w.strip() or w != w.strip() for w in mapping.values())):
            raise ValueError(f"{part}: require a workpiece ID for every image")
        groups[part] = set(mapping.values())
    if groups["field"] & (groups["train"] | groups["val"]):
        raise ValueError("Field workpieces overlap training or validation")
    hashes = {im["sha256"] for records in known.values() for im in records}
    if hashes & {im["sha256"] for im in field_images}:
        raise ValueError("Field image bytes overlap training or validation")
    return {part: sorted(ids) for part, ids in groups.items()}


def gt_counts(images, cats, gt):
    return {cat["name"]: sum(not (g.get("iscrowd") or g.get("ignore")) for iid in images for g in gt[cid, iid])
            for cid, cat in cats.items()}


def prepare_field(args, reference_cats):
    if not args.field_coco or not args.field_images:
        raise ValueError("Supply --field-coco and --field-images together")
    raw = read_json(args.field_coco)
    images = paired.index_rows(raw["images"])
    field = lock_images(args.field_images, images)
    field.update(source=str(args.field_coco.resolve()), source_sha256=common.sha256(args.field_coco))
    if "annotations" not in raw:
        return field, (images, None, None, None)
    if not args.workpieces:
        raise ValueError("Labelled field evaluation requires --workpieces")
    _, cats, gt, field["annotations_sha256"] = paired.read_gt(args.field_coco)
    if {i: c["name"] for i, c in cats.items()} != {i: c["name"] for i, c in reference_cats.items()}:
        raise ValueError("Field categories differ from the validation detector mapping")
    split = read_json(common.SPLIT_MANIFEST)
    field["workpieces"] = independent_workpieces(read_json(args.workpieces), split, field["images"])
    field["workpieces_sha256"] = common.sha256(args.workpieces)
    field["evaluable_gt"] = gt_counts(images, cats, gt)
    return field, (images, cats, gt, args.field_coco)


def prepare_inputs(args):
    annotation = common.annotation_path("val")
    images, cats, gt, annotation_sha = paired.read_gt(annotation)
    split, split_sha = paired.load(common.SPLIT_MANIFEST)
    if len(images) != 349 or [c["name"] for _, c in sorted(cats.items())] != common.CLASSES:
        raise ValueError("Expected the frozen 349-image, six-category validation set")
    folds, _ = make_folds(split, images, annotation_sha, 151)
    val = lock_images(common.DATA_ROOT / "images/val", images)
    expected = {r["id"]: r["sha256"] for r in split["splits"]["val"]["images"]}
    if any(r["sha256"] != expected[r["id"]] for r in val["images"]):
        raise ValueError("Validation image bytes differ from the split manifest")

    qdir = args.run / "quant"
    archive = verify_archived_receipts(qdir, "KDG18", 42)
    engine = measured_engine(args.run, "int8", annotation_sha, sorted(images))
    build = read_json(qdir / "int8_build.json")
    calibration = Path(build["calibration_list"])
    if (engine["experiment"] != "KDG18" or engine["seed"] != 42 or engine["sha256"] != ENGINE_SHA
            or build["calibrator"] != "IInt8EntropyCalibrator2" or build["calibration_images"] != 500
            or common.sha256(calibration) != BASELINE_LIST_SHA or build["calibration_list_sha256"] != BASELINE_LIST_SHA):
        raise ValueError("Expected the original #151 KDG18 s42 engine and calibration recipe")
    inputs = {"engine": engine, "archive": archive, "build_sha256": common.sha256(qdir / "int8_build.json"),
              "calibration_list": str(calibration), "calibration_sha256": BASELINE_LIST_SHA,
              "split_sha256": split_sha, "fold_seed": 151, "fold_ids": folds,
              "batch": 1, "canvas": pipeline.SIZE, "rounds": 4, "warmup_calls": 50,
              "datasets": {"validation": val}, "tensorrt_build": build["tensorrt"]}
    val["annotations_sha256"] = annotation_sha
    val["annotation_path"] = str(annotation)
    val["evaluable_gt"] = gt_counts(images, cats, gt)
    return inputs, (images, cats, gt, annotation)


def percentiles(samples):
    values = np.asarray(samples, dtype=np.float64)
    if not len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Missing, negative or nonfinite latency")
    return {"p50": float(np.median(values)), "p95": float(np.quantile(values, .95)), "n": len(values)}


def timing_summary(rounds, arms):
    fields = [*STAGES, "total"]
    def stats(rows):
        result = {arm: {k: percentiles([x[k] for x in rows[arm]]) for k in fields} for arm in arms}
        relative = {}
        for k in fields:
            relative[k] = {}
            for stat in ("p50", "p95"):
                base = result["default"][k][stat]
                relative[k][stat] = 100 * (result[arms[1]][k][stat] / base - 1) if base else None
        return {"arms_ms": result, "change_percent": relative}
    pooled = {arm: [row for r in rounds for row in r["samples"][arm]] for arm in arms}
    return {"rounds": [{"round": r["round"], "order": r["order"], **stats(r["samples"])} for r in rounds],
            "pooled": stats(pooled)}


def measure_pair(backend, root, images, candidate, labelled):
    arms = ("default", candidate)
    predictions = {}
    for arm in arms:
        _, _, preprocess = pipeline.steps("rtdetr", arm)
        tensor, _, _ = preprocess(root / images[0]["file_name"])
        for _ in range(50):
            backend(tensor)
        detections = [] if labelled else None
        timed_pass(backend, "rtdetr", images, arm, image_root=root, detections=detections)
        if labelled:
            predictions[arm] = {"ids": [im["id"] for im in images], "results": detections}
    rounds = []
    for n in range(4):
        order = arms if n % 2 == 0 else arms[::-1]
        samples = {}
        for arm in order:
            times = timed_pass(backend, "rtdetr", images, arm, image_root=root)
            samples[arm] = [{"image_id": im["id"], **{k: v[i] for k, v in times.items()}}
                            for i, im in enumerate(images)]
        rounds.append({"round": n + 1, "order": list(order), "samples": samples})
    return rounds, predictions


def frozen_metrics(images, cats, gt, predictions, folds, frozen=None):
    """Fit once on the primary default. Reuse cross-fit cuts on validation and full cuts in the field."""
    indexed = {arm: indexed_predictions(data, images, cats) for arm, data in predictions.items()}
    output, fitted = {}, {}
    for cid, cat in cats.items():
        name = cat["name"]
        events, num_gt = [], []
        for ids in folds:
            num_gt.append(sum(not (g.get("ignore") or g.get("iscrowd")) for iid in ids for g in gt[cid, iid]))
            fold_events = {}
            for arm, det in indexed.items():
                rows = []
                for iid in ids:
                    classified, _ = paired.classify(gt[cid, iid], det[cid, iid], .5)
                    rows.extend(classified)
                fold_events[arm] = rows
            events.append(fold_events)
        if frozen is None:
            if len(folds) != 2:
                raise ValueError("Validation cutoff fitting requires the two historical folds")
            cuts = [paired.budget_threshold(events[1-i]["default"], len(folds[1-i])) for i in (0, 1)]
            fitted[name] = {"held": cuts, "full": paired.budget_threshold(
                events[0]["default"] + events[1]["default"], len(images))}
        else:
            cuts = frozen[name]["held"] if len(folds) == 2 else [frozen[name]["full"]]
        pooled = {arm: Counter() for arm in indexed}
        held = []
        for i, ids in enumerate(folds):
            per_arm = {}
            for arm, rows in events[i].items():
                raw = counts(rows, cuts[i], len(ids), num_gt[i])
                per_arm[arm] = rates(raw)
                pooled[arm].update(raw)
            held.append({"fold": i, "cutoff": cuts[i], "arms": per_arm})
        output[name] = {"held": held, "pooled": {arm: rates(raw) for arm, raw in pooled.items()}}
    return output, fitted if frozen is None else frozen


def verdict(candidate, ap, classes, pooled_timing):
    per_class = {}
    for name in CRITICAL:
        base, arm = (classes[name]["pooled"][k] for k in ("default", candidate))
        delta = (100 * (arm["tp"] - base["tp"]) / arm["evaluable_gt"]) if arm["evaluable_gt"] else None
        per_class[name] = {"recall_delta_pp": delta, "default_within_budget": base["fp_per_image"] <= 1,
                           "candidate_within_budget": arm["fp_per_image"] <= 1,
                           "passed": delta is not None and delta >= -1 and arm["fp_per_image"] <= 1}
    gap = None if None in ap.values() else 100 * (ap[candidate] - ap["default"])
    latency = pooled_timing["change_percent"]["total"]["p95"]
    passed = (latency is not None and latency <= -20 + 1e-10 and gap is not None and gap >= -.30 - 1e-10
              and all(r["passed"] for r in per_class.values()))
    return {"ap_delta_pp": gap, "pooled_end_to_end_p95_change_percent": latency,
            "critical_classes": per_class, "passed": passed}


def official_ap(python, annotations, pred_path, image_count):
    metrics = pred_path.with_name(pred_path.name.replace("_predictions", "_metrics"))
    subprocess.run([str(python), str(common.HERE / "unified_eval.py"), "--predictions", str(pred_path),
                    "--annotations", str(annotations), "--output", str(metrics), "--fast"], check=True)
    report = read_json(metrics)
    value = report["metrics"][0]  # StableCOCOeval AP50:95, maxDets=100.
    if report["images"] != image_count or not (value == -1 or 0 <= value <= 1):
        raise ValueError("Incomplete COCO evaluation or invalid AP")
    return None if value == -1 else value


def gpu_settings():
    fields = "index,uuid,name,power.limit,clocks.applications.graphics,clocks.applications.memory,clocks.current.graphics,clocks.current.memory"
    return subprocess.check_output(["nvidia-smi", "--query-gpu=" + fields, "--format=csv"], text=True).strip()


def assess_dataset(args, destination, backend, data, locked, folds, cutoffs, historical_ap=None):
    images, cats, gt, annotation = data
    root = Path(locked["root"])
    results = {}
    for candidate in CANDIDATES:
        dest = destination / candidate
        rounds, preds = measure_pair(backend, root, locked["images"], candidate, annotation is not None)
        timing = timing_summary(rounds, ("default", candidate))
        common.save_json(dest / "latency_samples.json", rounds)
        common.save_json(dest / "latency_summary.json", timing)
        result = {"gpu_settings_after": gpu_settings(), "timing": timing["pooled"], "status": "timing_only"}
        if annotation is not None:
            classes, cutoffs = frozen_metrics(images, cats, gt, preds, folds, cutoffs)
            ap = {}
            for arm, predictions in preds.items():
                pred_file = dest / f"{arm}_predictions.json"
                common.save_json(pred_file, {**predictions, "preprocess": arm, "engine_sha256": ENGINE_SHA})
                ap[arm] = official_ap(args.eval_python, annotation, pred_file, len(images))
            result.update(status="evaluated", ap50_95=ap, classes=classes,
                          frozen_default_cutoffs=cutoffs, decision=verdict(candidate, ap, classes, timing["pooled"]))
            if historical_ap is not None and ap["default"] is not None:
                result["default_ap_delta_vs_151_pp"] = 100 * (ap["default"] - historical_ap)
            if candidate != CANDIDATES[0]:
                first_ap = results[CANDIDATES[0]]["ap50_95"]["default"]
                result["default_ap_drift_vs_primary_pair_pp"] = (
                    100 * (ap["default"] - first_ap) if None not in (first_ap, ap["default"]) else None)
        results[candidate] = result
        common.save_json(dest / "comparison.json", result)
    if lock_images(root, images)["list_sha256"] != locked["list_sha256"]:
        raise ValueError(f"{root}: image bytes changed during measurement")
    if annotation is not None and common.sha256(annotation) != locked["annotations_sha256"]:
        raise ValueError(f"{annotation}: annotations changed during measurement")
    return results, cutoffs


def run(args):
    args.run, output = args.run.resolve(), args.output.resolve()
    if output.exists() or any(output.is_relative_to(p.resolve()) for p in (args.run, common.DATA_ROOT)):
        raise ValueError("Output must be new and outside source runs and images")
    inputs, validation = prepare_inputs(args)
    reserve_output(args.run, output)
    import tensorrt
    if tensorrt.__version__ != inputs["tensorrt_build"]:
        raise ValueError("TensorRT runtime differs from the historical engine build")
    inputs.update(device=args.device, runtime=tensorrt.__version__, environment=common.environment_record(),
                  gpu_settings=gpu_settings())
    common.save_json(output / "input_manifest.json", inputs)
    backend = TensorRTBackend(inputs["engine"]["engine"], args.device)
    results, cutoffs = assess_dataset(args, output / "validation", backend, validation,
                                      inputs["datasets"]["validation"], inputs["fold_ids"], None,
                                      historical_ap=inputs["engine"]["ap50_95"])
    report = {"validation_scope": "349-image validation recheck", "candidate_priority": list(CANDIDATES),
              "preferred_validation_candidate": next((c for c in CANDIDATES if results[c]["decision"]["passed"]), None),
              "cutoff_reference": "first validation default INT8 (default vs cv2_reduced2)",
              "independent_acceptance": "pending_no_labelled_independent_workpieces", "datasets": {"validation": results}}
    common.save_json(output / "summary.json", report)
    if args.field_coco or args.field_images or args.workpieces:
        phase = "field_preflight"
        try:
            if args.field_images and output.is_relative_to(args.field_images.resolve()):
                raise ValueError("Field images and output must be in separate directories")
            locked, data = prepare_field(args, validation[1])
            common.save_json(output / "field/input_manifest.json", locked)
            phase = "field_evaluation"
            field_results, _ = assess_dataset(args, output / "field", backend, data, locked,
                                              [sorted(data[0])], cutoffs)
            report["datasets"]["field"] = field_results
            if data[3] is not None:
                report["independent_acceptance"] = {c: (field_results[c]["decision"]["passed"]
                    and results[c]["decision"]["passed"]) for c in CANDIDATES}
        except Exception as error:
            # Field evidence is optional. Keep its failure and the completed validation result independently.
            report["independent_acceptance"] = "unverified_field_evidence"
            report["field_error"] = {"phase": phase, "type": type(error).__name__, "reason": str(error)}
        common.save_json(output / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="read-only original #151 KDG18_s42 directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eval-python", type=Path, required=True, help="training environment's Python with pycocotools")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--field-images", type=Path)
    parser.add_argument("--field-coco", type=Path, help="COCO data; omit annotations key for timing-only images")
    parser.add_argument("--workpieces", type=Path, help="JSON keyed by train, val, field, each mapping filename to workpiece ID")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
