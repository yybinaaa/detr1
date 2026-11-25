"""Compare PA18 runs at 1 FP/image and at B0 cutoffs transferred between image-hash folds."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import common
from quant import paired_int8_errors as paired
from quant.fp32_verification import require_verified_engine
from quant.ptq_threshold_transfer import counts, make_folds, rates


B0 = "PA18-B0"
FAMILIES = {"MS-DETR": ("M1", "M2", "M3"), "Group DETR": ("G2", "G3"),
            "H-DETR": ("H1", "H2", "H3"), "Co-DETR": ("C1", "C2", "C3")}
IDS = [B0] + ["PA18-" + s for group in FAMILIES.values() for s in group]
ORIGINAL = "KDG18"
LOW_B0 = "PA18-B0-LR025"
LOW_G2 = "PA18-G2-LR025"
CRITICAL = ("overlap", "porosity", "slag", "spatter")


def duplicate_count(gt, dets):
    """Count surplus score>=.5 boxes covering an already detected, same-class GT."""
    eligible = [g for g in gt if not (g.get("ignore") or g.get("iscrowd"))]
    hits, rest, _ = paired.match(eligible, [d for d in dets if d["score"] >= .5], .5)
    ignored = [g for g in gt if g.get("ignore") and not g.get("iscrowd")]
    _, rest, _ = paired.match(ignored, rest, .5)
    crowd = [g for g in gt if g.get("iscrowd")]
    return sum(any(paired.iou(d["bbox"], g["bbox"]) >= .5 for g, _, _ in hits)
               and not any(paired.crowd_overlap(d, g) >= .5 for g in crowd) for d in rest)


def operating_point(cid, folds, gt, pred, reference_cuts=None, baseline=False):
    events, gt_counts, duplicates = [], [], 0
    for ids in folds:
        fold_events = []
        gt_count = 0
        for iid in ids:
            annotations, detections = gt[cid, iid], pred[cid, iid]
            classified, _ = paired.classify(annotations, detections, .5)
            fold_events.extend(classified)
            gt_count += sum(not (g.get("ignore") or g.get("iscrowd")) for g in annotations)
            duplicates += duplicate_count(annotations, detections)
        events.append(fold_events)
        gt_counts.append(gt_count)
    n_images = sum(map(len, folds))
    joint = events[0] + events[1]
    cutoff = paired.budget_threshold(joint, n_images)
    primary = rates(counts(joint, cutoff, n_images, sum(gt_counts)))
    primary["cutoff"] = cutoff
    if baseline:  # index is the held-out fold
        reference_cuts = [paired.budget_threshold(events[1-i], len(folds[1-i])) for i in (0, 1)]
    held_out = []
    pooled = Counter()
    if reference_cuts is not None:
        for i in (0, 1):
            raw = counts(events[i], reference_cuts[i], len(folds[i]), gt_counts[i])
            held_out.append({"held_fold": i, "cutoff": reference_cuts[i], **rates(raw)})
            pooled.update(raw)
    transfer = rates(pooled) if pooled else None
    if transfer:
        transfer["over_budget_fp_per_image"] = max(0., transfer["fp_per_image"] - 1.)
    return {"primary": primary, "duplicate_count": duplicates, "duplicates_per_image": duplicates / n_images,
            "b0_cutoffs": reference_cuts, "held_out": held_out, "held_out_pooled": transfer}


def indexed_predictions(data, images, categories):
    if (not isinstance(data["ids"], list) or len(data["ids"]) != len(images)
            or set(data["ids"]) != set(images) or any(type(i) is not int for i in data["ids"])):
        raise ValueError("Expected each validation image ID exactly once, including empty images")
    by_image, indexed = defaultdict(list), defaultdict(list)
    for d in data["results"]:
        if d["image_id"] not in images or d["category_id"] not in categories or not 0 <= d["score"] <= 1:
            raise ValueError("Invalid prediction category, image or score")
        paired.check_box(d["bbox"])
        if d["score"] >= paired.SCORE_THRESHOLD:
            by_image[d["image_id"]].append(d)
    for iid, rows in by_image.items():
        for d in sorted(rows, key=lambda d: -d["score"])[:paired.MAX_DETECTIONS]:
            indexed[d["category_id"], iid].append(d)
    return indexed


def load_arm(exp, stage, images, cats, ann_sha, fingerprint):
    run = common.run_dir(exp, 42)
    report = json.loads((run / "run_report.json").read_text())
    if report.get("status") != "success" or report.get("training_completed") is not True:
        raise ValueError("Formal training has not completed successfully")
    if exp in (LOW_B0, LOW_G2):
        cfg = json.loads((run / "experiment_config/configs/rtdetr.json").read_text())
        entry = common.experiment(exp)
        if (cfg["comparison"]["experiment"] != exp or cfg["seed"] != 42 or
                cfg["initialization"] != "pa18_ema" or cfg["pa18"] != entry["pa18"] or
                cfg["comparison"]["weights_sha256"] != entry["weights_sha256"] or
                (cfg["lr"], cfg["lr_backbone"]) != (7.5e-6, 7.5e-7) or
                {g["lr"] for g in report["optimizer_groups"]} != {cfg["lr"], cfg["lr_backbone"]}):
            raise ValueError("Low-LR run does not match the registered initialization and optimizer groups")
    if stage == "step6000":
        if (report.get("early_stopped") is True and type(report.get("optimizer_updates")) is int
                and 0 <= report["optimizer_updates"] < 6000 and not (run / "step_006000.pth").exists()):
            return None, {"status": "not_reached", "optimizer_updates": report["optimizer_updates"],
                          "reason": "early_stopping"}
    if stage in ("fp16", "int8"):
        stem = run / "quant" / ("tensorrt_" + stage)
        pred_path = stem.with_name(stem.name + "_predictions.json")
        metrics_path = stem.with_name(stem.name + "_metrics.json")
        gate = require_verified_engine(run, stage)
        expected_ck = common.sha256(run / "best.pth")
        if (gate["experiment"], gate["seed"], gate["bindings"]["checkpoint"]["sha256"]) != (exp, 42, expected_ck):
            raise ValueError("TensorRT deployment and best training checkpoint differ")
        build = json.loads((run / "quant" / f"{stage}_build.json").read_text())
        pred, bindings = paired.read_predictions(pred_path, stage, images, cats, build["engine_sha256"])
        if bindings["preprocess"] != "default":
            raise ValueError("Expected frozen default deployment preprocessing")
    else:
        stem = "step006000" if stage == "step6000" else stage
        pred_path = run / "eval" / (stem + "_predictions.json")
        metrics_path = run / "eval" / (stem + ("_predictions_metrics.json" if stage == "step6000" else "_metrics.json"))
        ck = run / {"best": "best.pth", "last": "checkpoint.pth", "step6000": "step_006000.pth"}[stage]
        data, pred_sha = paired.load(pred_path)
        expected_ck = common.sha256(ck)
        if stage == "step6000":
            saved = report["pa18_step"]
            if (saved["filename"], saved["sha256"], saved["optimizer_updates"]) != (ck.name, expected_ck, 6000):
                raise ValueError("Equal-update receipt does not identify the 6000th update checkpoint")
        if (data["experiment"], data["seed"], data["checkpoint_sha256"], data["split_fingerprint"]) != (
                exp, 42, expected_ck, fingerprint):
            raise ValueError("Prediction identity differs from the requested PA18 checkpoint or split")
        if stage == "best" and exp in (LOW_B0, LOW_G2):
            epoch = report["best_epoch"]
            with (run / "metrics.jsonl").open() as history:
                all_epochs = (json.loads(line) for line in history if line.strip())
                selected = [r for r in all_epochs if r["epoch"] == epoch]
            if (data.get("weights") != "EMA" or data.get("checkpoint_epoch") != epoch or
                    len(selected) != 1 or selected[0].get("total_updates", 0) < 1):
                raise ValueError("Low-LR best must be the EMA from an epoch with successful updates")
        if exp == ORIGINAL and stage == "best" and expected_ck != common.experiment(B0)["weights_sha256"]:
            raise ValueError("Original KDG18 best differs from the PA18 warm start")
        pred = indexed_predictions(data, images, cats)
        bindings = {"path": str(pred_path), "file_sha256": pred_sha}
    metrics, metrics_sha = paired.load(metrics_path)
    if (metrics["images"] != len(images) or metrics["annotations_sha256"] != ann_sha
            or Path(metrics["predictions"]).resolve() != pred_path.resolve()
            or metrics["split_fingerprint"] != fingerprint):
        raise ValueError("Metrics and predictions differ in source or validation cohort")
    if not math.isfinite(metrics["ap50_95"]) or not 0 <= metrics["ap50_95"] <= 1:
        raise ValueError("Invalid AP50:95")
    seconds = report.get("pa18_total_elapsed_seconds")
    gpu_hours = seconds / 3600 if seconds is not None and math.isfinite(seconds) and seconds >= 0 else None
    summary = {k: metrics[k] for k in ("ap50_95", "ap50", "ap75", "size_ap_1280", "per_class")}
    step_hours = report["pa18_step"]["elapsed_seconds_to_step"] / 3600 if stage == "step6000" else None
    return pred, {"status": "complete", "metrics": summary, "gpu_hours": gpu_hours, "step_gpu_hours": step_hours,
                  "checkpoint_sha256": expected_ck, "predictions": bindings,
                  "metrics_path": str(metrics_path), "metrics_sha256": metrics_sha}


def compare(rows, stage, reference=B0):
    baseline = rows[reference]
    if baseline["status"] != "complete":
        return {"status": "waiting_for_B0"}
    for exp, row in rows.items():
        if row["status"] != "complete":
            continue
        row["delta_ap_pp"] = 100 * (row["metrics"]["ap50_95"] - baseline["metrics"]["ap50_95"])
        row["delta_recall_pp"] = {}
        for name, ops in row["classes"].items():
            a = ops["primary"]["recall"]
            b = baseline["classes"][name]["primary"]["recall"]
            row["delta_recall_pp"][name] = None if a is None or b is None else 100 * (a-b)
        if exp != reference and stage == "best":
            critical = [row["delta_recall_pp"][c] for c in CRITICAL]
            row["passes_fp32_screen"] = (row["delta_ap_pp"] >= .3 - 1e-12 and
                                         all(d is not None and d >= -1. - 1e-12 for d in critical))
    if stage != "best":
        return {"status": "not_applicable"}
    if reference != B0:
        return {"status": "paired_comparison", "reference": reference}
    if any(rows.get(exp, {}).get("status") != "complete" for exp in IDS):
        return {"status": "awaiting_complete_matrix"}
    winners = {}
    for family, suffixes in FAMILIES.items():
        pool = ["PA18-" + s for s in suffixes if rows["PA18-" + s]["passes_fp32_screen"]]
        if not pool:
            winners[family] = None
            continue
        def score(exp):
            row = rows[exp]
            mean_recall = sum(row["classes"][c]["primary"]["recall"] for c in CRITICAL) / len(CRITICAL)
            return row["metrics"]["ap50_95"], mean_recall
        best = max(map(score, pool))
        tied = [exp for exp in pool if score(exp) == best]
        if len(tied) > 1:
            if any(rows[exp]["gpu_hours"] is None for exp in tied):
                return {"status": "gpu_time_required_for_tie", "family": family, "tied": tied}
            tied.sort(key=lambda exp: rows[exp]["gpu_hours"])
        winners[family] = tied[0]
    return {"status": "complete", "winners": winners}


def run(args):
    images, cats, gt, ann_sha = paired.read_gt(common.annotation_path("val"))
    manifest, manifest_sha = paired.load(common.SPLIT_MANIFEST)
    folds, groups = make_folds(manifest, images, ann_sha, 151)
    rows = {}
    reference_exp = getattr(args, "reference", B0)
    for exp in dict.fromkeys([reference_exp] + args.ids):
        try:
            pred, row = load_arm(exp, args.stage, images, cats, ann_sha, manifest["fingerprint"])
            if pred is None:
                rows[exp] = row
                continue
            row["classes"] = {}
            for cid, category in cats.items():
                name = category["name"]
                reference = rows.get(reference_exp, {}).get("classes", {}).get(name, {}).get("b0_cutoffs")
                row["classes"][name] = operating_point(cid, folds, gt, pred, reference, baseline=exp == reference_exp)
            row["duplicates_per_image"] = sum(class_metrics["duplicates_per_image"] for class_metrics in row["classes"].values())
            rows[exp] = row
        except FileNotFoundError as exc:
            rows[exp] = {"status": "missing", "reason": str(exc)}
        except (ValueError, KeyError, OSError, TypeError) as exc:
            rows[exp] = {"status": "invalid", "reason": str(exc)}
    report = {"stage": args.stage, "training_seed": 42, "iou": .5, "per_class_fp_budget": 1.,
              "score_floor": paired.SCORE_THRESHOLD, "max_detections_per_image": paired.MAX_DETECTIONS,
              "annotations_sha256": ann_sha, "fold_seed": 151, "folds": folds,
              "split_manifest_sha256": manifest_sha, "unique_image_hashes": groups,
              "reference": reference_exp, "selection": compare(rows, args.stage, reference_exp), "arms": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("best", "last", "step6000", "fp16", "int8"), required=True)
    parser.add_argument("--ids", nargs="+", choices=IDS + [ORIGINAL, LOW_B0, LOW_G2], default=IDS)
    parser.add_argument("--reference", choices=[B0, ORIGINAL, LOW_B0], default=B0)
    parser.add_argument("--output", type=Path, required=True, help="New JSON file")
    args = parser.parse_args()
    result = run(args)
    print("PA18_METRICS", args.output, result["selection"]["status"], flush=True)
    if any(arm["status"] not in ("complete", "not_reached") for arm in result["arms"].values()):
        raise SystemExit(1)
