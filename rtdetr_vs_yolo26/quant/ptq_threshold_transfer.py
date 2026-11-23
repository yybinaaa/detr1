"""Two-fold, image-hash-grouped threshold transfer for a #151 FP16/INT8 pair (CPU)."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import paired_int8_errors as paired
from quant.calib_cohort import valid_hash
from quant.ptq_trial import read_json, verify_archived_receipts


def make_folds(manifest, images, annotation_sha, seed):
    val = manifest["splits"]["val"]
    if (manifest["problem_counts"] or val["annotation_sha256"] != annotation_sha
            or manifest["fingerprint"]["instances_val.json"] != annotation_sha):
        raise ValueError("Validation annotations differ from the frozen split or split has unresolved problems")
    records = paired.index_rows(val["images"])
    if records.keys() != images.keys():
        raise ValueError("Frozen validation image IDs differ from annotations")
    groups = defaultdict(list)
    for iid, row in records.items():
        if row["file_name"] != images[iid]["file_name"] or not valid_hash(row.get("sha256")):
            raise ValueError(f"Image {iid}: validation filename mismatch or missing frozen image SHA256")
        groups[row["sha256"]].append(iid)
    if len(groups) < 2:
        raise ValueError("Two folds require at least two independent image hashes")
    # Place larger byte-identical groups first, breaking size ties by a seeded digest.
    ordered = sorted(groups, key=lambda h: (
        -len(groups[h]), hashlib.sha256(f"{seed}:{h}".encode("ascii")).digest()))
    folds = [[], []]
    for h in ordered:
        target = min(folds, key=len)
        target.extend(groups[h])
    return [sorted(ids) for ids in folds], len(groups)


def archived_predictions(run, images, cats, annotation_sha):
    qdir = run / "quant"
    export = read_json(qdir / "export.json")
    source = verify_archived_receipts(qdir, export["experiment"], export["seed"])
    preds, bindings = {}, {}
    for engine in paired.ENGINES:
        build = read_json(qdir / f"{engine}_build.json")
        stem = qdir / f"tensorrt_{engine}"
        metrics = read_json(stem.with_name(stem.name + "_metrics.json"))
        if metrics["images"] != len(images) or metrics["annotations_sha256"] != annotation_sha:
            raise ValueError("Validation set differs from the archived TensorRT evaluation")
        preds[engine], bindings[engine] = paired.read_predictions(
            stem.with_name(stem.name + "_predictions.json"), engine, images, cats, build["engine_sha256"])
    if (bindings["fp16"]["engine_sha256"] == bindings["int8"]["engine_sha256"]
            or any(ref["preprocess"] != "default" for ref in bindings.values())):
        raise ValueError("Expected two distinct archived engines evaluated with default preprocessing")
    return preds, {"experiment": export["experiment"], "model_seed": export["seed"],
                   "archive": source, "predictions": bindings}


def counts(events, cutoff, n_images, n_gt):
    accepted = Counter(status for score, status in events if paired.active(score, cutoff))
    return {"images": n_images, "evaluable_gt": n_gt, "tp": accepted["tp"], "fn": n_gt - accepted["tp"],
            "fp": accepted["fp"], "ignored_detections": accepted["ignored"]}


def rates(raw):
    return {**raw, "recall": raw["tp"] / raw["evaluable_gt"] if raw["evaluable_gt"] else None,
            "fp_per_image": raw["fp"] / raw["images"]}


def evaluate_budget(events, sizes, n_gt, budget):
    policies = {"fp16_reference": ("fp16", "fp16"), "int8_shared": ("int8", "fp16"),
                "int8_refit": ("int8", "int8")}
    by_fold = []
    pooled = {name: Counter() for name in policies}
    for held in (0, 1):
        fit = 1 - held
        max_fp = int(Decimal(str(budget)) * sizes[fit])
        cuts = {key: paired.budget_threshold(events[fit][key], max_fp) for key in paired.ENGINES}
        fit_rates = {p: rates(counts(events[fit][p], cuts[p], sizes[fit], n_gt[fit])) for p in paired.ENGINES}
        evaluated = {}
        for name, (engine, cutoff_source) in policies.items():
            raw = counts(events[held][engine], cuts[cutoff_source], sizes[held], n_gt[held])
            evaluated[name] = rates(raw)
            pooled[name].update(raw)
        by_fold.append({"held_out_fold": held, "fit_fold": fit, "fit_max_fp": max_fp,
                        "fit_cutoffs": cuts, "fit_operating_points": fit_rates, "held_out": evaluated})
    combined = {name: rates(counts_) for name, counts_ in pooled.items()}
    for name in ("int8_shared", "int8_refit"):
        combined[name]["recall_delta_vs_fp16_pp"] = (
            100 * (combined[name]["tp"] - combined["fp16_reference"]["tp"]) / sum(n_gt) if sum(n_gt) else None)
    return {"fp_per_image_budget": budget, "fold_results": by_fold, "pooled": combined}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Original #151 server run with quant/ predictions")
    parser.add_argument("--annotations", type=Path, default=common.annotation_path("val"))
    parser.add_argument("--split-manifest", type=Path,
                        default=common.ROOT / "rtdetr_vs_yolo26/split/split_manifest.json")
    parser.add_argument("--budgets", type=float, nargs="+", default=[0.1, 0.5, 1.0], metavar="FP_PER_IMAGE")
    parser.add_argument("--seed", type=int, default=151, help="Fold assignment seed, held fixed across models")
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--output", type=Path, required=True, help="New directory")
    return parser.parse_args(argv)


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    if not 0 < args.iou <= 1 or len(set(args.budgets)) != len(args.budgets) or any(
            not math.isfinite(b) or b < 0 for b in args.budgets):
        raise ValueError("Require distinct finite nonnegative budgets and 0 < IoU <= 1")
    images, categories, gt, ann_sha = paired.read_gt(args.annotations)
    manifest, manifest_sha = paired.load(args.split_manifest)
    folds, group_count = make_folds(manifest, images, ann_sha, args.seed)
    preds, bindings = archived_predictions(args.run, images, categories, ann_sha)
    sizes = [len(ids) for ids in folds]
    report = {**bindings, "annotations_sha256": ann_sha, "split_manifest_sha256": manifest_sha,
              "fold_seed": args.seed, "unique_image_hashes": group_count, "fold_image_ids": folds,
              "iou": args.iou, "budgets": args.budgets, "score_floor": paired.SCORE_THRESHOLD,
              "max_detections_per_image": paired.MAX_DETECTIONS,
              "scope": "Two complementary validation folds grouped by identical image bytes. Each cutoff is fitted "
                       "on the opposite fold; pooled rates use held-out counts. All budgets are per class. "
                       "A null cutoff disables detections. Realized FP/image on held-out images can exceed budget.",
              "classes": {}}
    for cid, cat in sorted(categories.items()):
        n_gt, events = [], []
        for ids in folds:
            events_for_fold = {}
            n_gt.append(sum(not (g.get("ignore") or g.get("iscrowd")) for iid in ids for g in gt[cid, iid]))
            for p in paired.ENGINES:
                detections = []
                for iid in ids:
                    classified, _ = paired.classify(gt[cid, iid], preds[p][cid, iid], args.iou)
                    detections.extend(classified)
                events_for_fold[p] = detections
            events.append(events_for_fold)
        report["classes"][cat["name"]] = [evaluate_budget(events, sizes, n_gt, b) for b in args.budgets]
    args.output.mkdir(parents=True, exist_ok=False)
    paired.write_json(args.output / "summary.json", report)
    return report


if __name__ == "__main__":
    options = parse_args()
    run(options)
    print("PTQ_THRESHOLD_TRANSFER_DONE", options.output)
