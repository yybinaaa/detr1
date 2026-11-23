#!/usr/bin/env python
"""Compare two #151 TensorRT prediction files on the exact same annotated images (CPU).

Operating points: a shared score cutoff (optionally per class), and one cutoff
per engine and class at a common FP/image budget. A cutoff fitted on this set
is a descriptive FROC point. Reuse thresholds.json on independent images with
--locked-thresholds for an evaluation at previously selected operating points.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import groupby
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_cases import iou, match
from unified_eval import MAX_DETECTIONS, SCORE_THRESHOLD

ENGINES = ("fp16", "int8")
STATES = ("retained", "lost", "gained", "missed_both")


def load(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def check_box(box, *, gt=False):
    if (not isinstance(box, list) or len(box) != 4
            or any(not math.isfinite(x) for x in box)
            or min(box[2:]) < 0 or (gt and min(box[2:]) == 0)):
        raise ValueError(f"Invalid COCO xywh box: {box}")


def index_rows(rows):
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows) or not all(type(k) is int for k in by_id):
        raise ValueError("Expected unique integer COCO IDs")
    return by_id


def read_gt(path):
    data, digest = load(path)
    images = index_rows(data["images"])
    categories = index_rows(data["categories"])
    if not images or not categories or len({c["name"] for c in categories.values()}) != len(categories):
        raise ValueError("Expected nonempty images and uniquely named categories")
    gts = defaultdict(list)
    for row in index_rows(data["annotations"]).values():
        if row["image_id"] not in images or row["category_id"] not in categories:
            raise ValueError("Unknown image or category in GT")
        check_box(row["bbox"], gt=True)
        gts[row["category_id"], row["image_id"]].append(row)
    return images, categories, gts, digest


def read_predictions(path, precision, images, categories, expected_engine):
    data, digest = load(path)
    if not isinstance(data, dict) or data.get("backend") != "tensorrt" or data.get("precision") != precision:
        raise ValueError(f"{path}: expected TensorRT {precision} predictions with #151 metadata")
    ids = data.get("ids")
    if (not isinstance(ids, list) or not all(type(i) is int for i in ids)
            or len(ids) != len(images) or set(ids) != images.keys()):
        raise ValueError(f"{path}: prediction ids must cover every GT image exactly once")
    sha = data.get("engine_sha256", "")
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha) or (expected_engine and expected_engine != sha):
        raise ValueError(f"{path}: invalid or unexpected engine_sha256")
    if any(not isinstance(data.get(k), str) or not data[k] for k in ("preprocess", "engine")):
        raise ValueError(f"{path}: missing engine or preprocess metadata")
    by_image = defaultdict(list)
    for det in data["results"]:
        if det["image_id"] not in images or det["category_id"] not in categories:
            raise ValueError(f"{path}: unknown image or category in predictions")
        if not 0 <= det["score"] <= 1:
            raise ValueError(f"{path}: invalid score")
        check_box(det["bbox"])
        if det["score"] >= SCORE_THRESHOLD:
            by_image[det["image_id"]].append(det)
    by_key = defaultdict(list)
    for iid, dets in by_image.items():
        for det in sorted(dets, key=lambda d: -d["score"])[:MAX_DETECTIONS]:
            by_key[det["category_id"], iid].append(det)
    metadata = {k: data[k] for k in ("backend", "precision", "preprocess", "engine", "engine_sha256")}
    metadata.update(path=str(path), file_sha256=digest)
    return by_key, metadata


def crowd_overlap(det, crowd):
    # COCO crowd overlap uses intersection / detection area instead of IoU.
    x, y, w, h = det["bbox"]
    gx, gy, gw, gh = crowd["bbox"]
    inter = max(0, min(x + w, gx + gw) - max(x, gx)) * max(0, min(y + h, gy + gh) - max(y, gy))
    return inter / (w * h) if w * h else 0


def classify(gts, dets, overlap):
    """One category/image: eligible GT first; single-use ignored GT; repeatable crowd."""
    normal = [g for g in gts if not (g.get("iscrowd") or g.get("ignore"))]
    ignored = [g for g in gts if g.get("ignore") and not g.get("iscrowd")]
    crowds = [g for g in gts if g.get("iscrowd")]
    tp, leftovers, _ = match(normal, dets, overlap)
    ignored_tp, leftovers, _ = match(ignored, leftovers, overlap)
    events = [(d["score"], "tp") for _, d, _ in tp]
    events += [(d["score"], "ignored") for _, d, _ in ignored_tp]
    for d in leftovers:
        ignored_det = any(crowd_overlap(d, g) >= overlap for g in crowds)
        events.append((d["score"], "ignored" if ignored_det else "fp"))
    hits = {g["id"]: {"score": d["score"], "iou": ov, "bbox": d["bbox"]} for g, d, ov in tp}
    return events, hits


def budget_threshold(events, max_fp):
    """Lowest observed cutoff within budget; include complete score ties. None = detect nothing."""
    fp, threshold = 0, None
    for score, same in groupby(sorted(events, key=lambda e: -e[0]), key=lambda e: e[0]):
        fp += sum(status == "fp" for _, status in same)
        if fp > max_fp:
            break
        threshold = score
    return threshold


def active(score, cutoff):
    return cutoff is not None and score >= cutoff


def recall_delta_interval(cases, images, reps, seed):
    """Percentile interval for a ratio of paired counts, resampling whole images."""
    if not cases or len(images) < 2 or not reps:
        return None
    by_image = defaultdict(Counter)
    for row in cases:
        by_image[row["image_id"]][row["state"]] += 1
    rows = [by_image[i] for i in sorted(images)]
    changes = np.array([r["gained"] - r["lost"] for r in rows])
    totals = np.array([sum(r.values()) for r in rows])
    rng = np.random.default_rng(seed)
    estimates = []
    for offset in range(0, reps, 64):
        ids = rng.integers(len(rows), size=(min(64, reps - offset), len(rows)))
        den = totals[ids].sum(axis=1)
        ok = den > 0
        estimates.extend(100 * changes[ids].sum(axis=1)[ok] / den[ok])
    if not estimates:
        return None
    return {"percentiles_2_5_and_97_5_pp": np.quantile(estimates, [.025, .975]).tolist(),
            "nonempty_draws": len(estimates), "requested_draws": reps, "seed": seed}


def miss_evidence(gt, dets):
    """Best same-class overlap in the scored candidate set, independently of assignment/cutoff."""
    if not dets:
        return None
    ov, _, d = max(((iou(gt["bbox"], d["bbox"]), d["score"], d) for d in dets),
                   key=lambda row: row[:2])
    return {"score": d["score"], "iou": ov, "bbox": d["bbox"]} if ov > 0 else None


def working_point(gts, images, matches, events, cutoffs):
    counts = {p: Counter(status for score, status in events[p] if active(score, cutoffs[p])) for p in ENGINES}
    n = len(gts)
    summary = {}
    for p in ENGINES:
        tp, fp = counts[p]["tp"], counts[p]["fp"]
        summary[p] = {"cutoff": cutoffs[p], "tp": tp, "fn": n - tp, "fp": fp,
                      "ignored_detections": counts[p]["ignored"], "recall": tp / n if n else None,
                      "precision": tp / (tp + fp) if tp + fp else None,
                      "fp_per_image": fp / len(images)}
    cases = []
    for gt in gts:
        pair = {}
        for p in ENGINES:
            hit = matches[p].get(gt["id"])
            pair[p] = hit if hit and active(hit["score"], cutoffs[p]) else None
        key = (pair["fp16"] is not None, pair["int8"] is not None)
        state = {(True, True): "retained", (True, False): "lost",
                 (False, True): "gained", (False, False): "missed_both"}[key]
        cases.append({"gt_id": gt["id"], "image_id": gt["image_id"], "category_id": gt["category_id"],
                      "gt_bbox": gt["bbox"], "state": state, **pair})
    transitions = Counter(row["state"] for row in cases)
    return {**summary, "evaluable_gt": n, "paired": {s: transitions[s] for s in STATES},
            "recall_delta_pp": 100 * (transitions["gained"] - transitions["lost"]) / n if n else None}, cases


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("annotations", "fp16", "int8", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--score", type=float, help="shared default business score, default 0.5")
    p.add_argument("--class-score", action="append", default=[], metavar="NAME=SCORE")
    p.add_argument("--fp-per-image", type=float, help="per-class FP/image budget, default 1.0")
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--class-name", action="append", help="repeat for selected classes; default: all")
    p.add_argument("--max-probes", type=int, default=32)
    p.add_argument("--bootstrap", type=int, default=2000, help="image-cluster bootstrap draws, 0 disables CI")
    p.add_argument("--bootstrap-seed", type=int, default=151)
    p.add_argument("--locked-thresholds", type=Path)
    for key in ENGINES:
        p.add_argument(f"--{key}-engine-sha256", help=f"optional expected {key} engine digest")
    return p.parse_args(argv)


def run(a):
    if a.output.exists():
        raise FileExistsError(f"Output already exists: {a.output}")
    if not 0 < a.iou <= 1 or min(a.max_probes, a.bootstrap, a.bootstrap_seed) < 0:
        raise ValueError("Expected 0 < IoU <= 1 and nonnegative probe, bootstrap and seed settings")
    images, cats, by_gt, ann_sha = read_gt(a.annotations)
    names = {c["name"]: k for k, c in cats.items()}
    selected = a.class_name or list(names)
    if set(selected) - names.keys() or len(set(selected)) != len(selected):
        raise ValueError("Unknown or duplicate class name")
    preds, meta = {}, {}
    for p in ENGINES:
        preds[p], meta[p] = read_predictions(getattr(a, p), p, images, cats, getattr(a, f"{p}_engine_sha256"))
    hashes = {p: meta[p]["engine_sha256"] for p in ENGINES}
    if len(set(hashes.values())) != 2 or meta["fp16"]["preprocess"] != meta["int8"]["preprocess"]:
        raise ValueError("Require distinct FP16/INT8 engines and identical preprocessing")
    run_ids = [re.findall(r"(?:^|[/\\])([^/\\]+_s\d+)(?=[/\\])", meta[p]["engine"]) for p in ENGINES]
    if all(run_ids) and run_ids[0][-1] != run_ids[1][-1]:
        raise ValueError(f"Prediction engine paths refer to different runs: {run_ids}")
    binding = {"schema": 1, "engine_sha256": hashes, "preprocess": meta["fp16"]["preprocess"],
               "iou": a.iou, "category_ids": {k: names[k] for k in selected}}
    fixed_score = 0.5 if a.score is None else a.score
    fixed = dict.fromkeys(selected, fixed_score)
    for spec in a.class_score:
        name, _, value = spec.partition("=")
        if name not in fixed:
            raise ValueError(f"Unknown or unselected class {name}")
        fixed[name] = float(value)
    budget = 1.0 if a.fp_per_image is None else a.fp_per_image
    if not (math.isfinite(budget) and budget >= 0) or any(not 0 <= x <= 1 for x in fixed.values()):
        raise ValueError("Invalid score or FP/image budget")
    locked = None
    thresholds = {**binding, "fit_annotations_sha256": ann_sha, "fp_per_image": budget, "classes": {}}
    if a.locked_thresholds:
        locked, lock_sha = load(a.locked_thresholds)
        if any(locked.get(k) != v for k, v in binding.items()):
            raise ValueError("Locked policy differs in class set, category IDs, engines, preprocessing or IoU")
        if a.score is not None or a.class_score or (a.fp_per_image is not None and budget != locked["fp_per_image"]):
            raise ValueError("Locked policy supplies the operating points; remove conflicting threshold overrides")
        thresholds = locked
        budget = locked["fp_per_image"]
        if not math.isfinite(budget) or budget < 0:
            raise ValueError("Invalid locked FP/image budget")
    summary = {"annotations": str(a.annotations), "annotations_sha256": ann_sha, "predictions": meta,
               "image_count": len(images), "iou": a.iou, "fp_per_image_budget": budget,
               "candidate_filter": {"score_floor": SCORE_THRESHOLD, "max_detections_per_image": MAX_DETECTIONS,
                                    "per_category_cap": None},
               "threshold_source": {"locked_file_sha256": lock_sha} if locked else "fitted_on_evaluated_images",
               "same_annotations_as_threshold_fit": ann_sha == thresholds["fit_annotations_sha256"],
               "ci_definition": "Per-engine-pair conditional 95% percentile CI for recall(INT8) - recall(FP16) in points. Sample all images with replacement, preserving GT pairing within images and holding thresholds fixed. Zero-GT draws excluded. Assumes independent images; does not include threshold-selection, seed or class-selection uncertainty; no CI for a budget fitted in this evaluation.",
               "definition": "Greedy same-class score matching; ignore=1 is single-use, crowd uses repeatable detection-area overlap. FP/image uses all images including empty ones. Equal scores are indivisible. Read fitted operating points as descriptive.",
               "classes": {}}
    cases = []
    probe_counts = defaultdict(Counter)
    for name in selected:
        cid = names[name]
        gts = [g for iid in images for g in by_gt[cid, iid] if not (g.get("ignore") or g.get("iscrowd"))]
        events = defaultdict(list)
        hits = defaultdict(dict)
        for p in ENGINES:
            for iid in images:
                ev, matched = classify(by_gt[cid, iid], preds[p][cid, iid], a.iou)
                events[p].extend(ev)
                hits[p].update(matched)
        if not locked:
            thresholds["classes"][name] = {"fixed": fixed[name], "budget": {
                p: budget_threshold(events[p], math.floor(budget * len(images))) for p in ENGINES}}
        policy = thresholds["classes"][name]
        if not 0 <= policy["fixed"] <= 1 or any(
                policy["budget"][p] is not None and not 0 <= policy["budget"][p] <= 1 for p in ENGINES):
            raise ValueError("Invalid locked score")
        summary["classes"][name] = {}
        for point, cuts in (("fixed", dict.fromkeys(ENGINES, policy["fixed"])), ("budget", policy["budget"])):
            point_summary, rows = working_point(gts, images, hits, events, cuts)
            ci_eligible = point == "fixed" or (locked and not summary["same_annotations_as_threshold_fit"])
            point_summary["recall_delta_ci"] = (recall_delta_interval(rows, images, a.bootstrap, a.bootstrap_seed)
                                                 if ci_eligible else None)
            summary["classes"][name][point] = point_summary
            for gt, row in zip(gts, rows):
                iid = gt["image_id"]
                row.update(point=point, class_name=name, file_name=images[iid]["file_name"])
                if row["state"] in ("lost", "gained"):
                    absent = "int8" if row["state"] == "lost" else "fp16"
                    row["best_overlap_on_missed_side"] = miss_evidence(gt, preds[absent][cid, iid])
                    if point == "fixed":
                        probe_counts[iid][row["state"]] += 1
                cases.append(row)
    ranked = sorted(probe_counts, key=lambda i: (-probe_counts[i]["lost"], -probe_counts[i]["gained"], i))
    probes = {"annotations_sha256": ann_sha, "engine_sha256": hashes,
              "predictions_sha256": {p: meta[p]["file_sha256"] for p in ENGINES},
              "preprocess": meta["fp16"]["preprocess"],
              "iou": a.iou,
              "selection": "fixed operating point; most lost GTs, then most gained, then image ID; diagnostic cases only",
              "image_ids": ranked[:a.max_probes], "images": [
                  {"image_id": i, "file_name": images[i]["file_name"], **probe_counts[i]} for i in ranked[:a.max_probes]]}
    a.output.mkdir(parents=True, exist_ok=False)
    write_json(a.output / "thresholds.json", thresholds)
    with (a.output / "cases.jsonl").open("w", encoding="utf-8") as f:
        for row in cases:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    write_json(a.output / "probe_images.json", probes)
    write_json(a.output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    args = parse_args()
    run(args)
    print("PAIRED_INT8_ERRORS_DONE", args.output)
