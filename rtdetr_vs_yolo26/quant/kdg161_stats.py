"""Preregister paired group bootstrap draws; reuse per-image COCO matches across samples."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
import unified_eval
from pa18_metrics import CRITICAL, indexed_predictions
from quant import paired_int8_errors as paired
from quant.kdg158_ort_worker import reserve
from quant.pa18_replay import read


ORIGINAL = common.REPO / "results/rtdetr_vs_yolo26_kdg18_followup_2026-11-26/native/B/input_manifest.json"
SEED = 161
REPETITIONS = 2000


def groups_for(images, mapping=None):
    groups = defaultdict(list)
    if mapping is not None and set(mapping) != {r["file_name"] for r in images}:
        raise ValueError("Expected exactly one workpiece ID per validation filename")
    same_bytes, components = {}, {}
    for row in images:
        key = row["sha256"] if mapping is None else mapping[row["file_name"]]
        if not isinstance(key, str) or not key.strip() or key != key.strip():
            raise ValueError("Empty or invalid resampling group")
        components.setdefault(key, {key})
        first = same_bytes.setdefault(row["sha256"], key)
        if components[first] is not components[key]:
            joined = components[first] | components[key]
            for work in joined:
                components[work] = joined
        groups[key].append(row["id"])
    units = defaultdict(list)
    for key, values in groups.items():
        units[min(components[key])].extend(values)
    return [sorted(units[key]) for key in sorted(units)]


def register(output, workpieces=None):
    original = read(ORIGINAL)
    cohort = original["datasets"]["validation"]
    ann = common.annotation_path("val")
    images = cohort["images"]
    ids = sorted(r["id"] for r in images)
    if (len(set(ids)) != 349 or len(ids) != 349 or common.sha256(ann) != cohort["annotations_sha256"]
            or sorted(i for fold in original["fold_ids"] for i in fold) != ids):
        raise ValueError("The #158 validation cohort or annotations changed")
    groups = groups_for(images, read(workpieces)["val"] if workpieces else None)
    reserve(output, [common.REPO / "results", common.DATA_ROOT, *([workpieces] if workpieces else [])])
    rng = np.random.Generator(np.random.PCG64(SEED))
    draws = rng.integers(len(groups), size=(REPETITIONS, len(groups)), dtype=np.int32)
    np.save(output / "draws.npy", draws, allow_pickle=False)
    manifest = {"seed": SEED, "repetitions": REPETITIONS, "generator": "PCG64",
                "grouping": "workpiece" if workpieces else "image_sha256", "groups": groups,
                "workpieces_sha256": common.sha256(workpieces) if workpieces else None,
                "annotation_sha256": common.sha256(ann), "fold_ids": original["fold_ids"],
                "draws_sha256": common.sha256(output / "draws.npy")}
    common.save_json(output / "registration.json", manifest)


def coco_cells(annotations, predictions, ids):
    """IoU matching is image-local. Reuse only matches, never interpolated per-image AP."""
    from pycocotools.coco import COCO
    gt = COCO(str(annotations))
    det, _, _ = unified_eval.load_predictions(predictions, ids)
    ev = unified_eval.run_eval(gt, det, img_ids=ids)
    return {cid: {cell["image_id"]: cell for cell in ev.evalImgs
                  if cell is not None and cell["category_id"] == cid
                  and cell["aRng"] == ev.params.areaRng[0] and cell["maxDet"] == 100}
            for cid in ev.params.catIds}, float(ev.stats[0])


def sample_ap(cells, image_ids):
    """Each position is a distinct virtual COCO image, including repeated selections.

    Stable score sorting uses virtual image ID (draw order) to break ties, as in
    evaluating a fresh COCO file with image and annotation IDs copied per occurrence.
    """
    aps = []
    recall_grid = np.linspace(0, 1, 101)
    for category in cells.values():
        rows = [category[i] for i in image_ids if i in category]
        positives = sum(np.count_nonzero(row["gtIgnore"] == 0) for row in rows)
        if not positives:
            continue
        scores = np.concatenate([row["dtScores"] for row in rows])
        if not scores.size:
            aps.append(0.)
            continue
        order = np.argsort(-scores, kind="mergesort")
        matched = np.concatenate([row["dtMatches"] > 0 for row in rows], axis=1)[:, order]
        valid = ~np.concatenate([row["dtIgnore"] for row in rows], axis=1)[:, order].astype(bool)
        tp = np.cumsum(matched & valid, axis=1)
        count = np.cumsum(valid, axis=1)
        precision = tp / (count + np.spacing(1))
        envelope = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]
        values = np.zeros((tp.shape[0], 101))
        for t, recall in enumerate(tp / positives):
            loc = recall.searchsorted(recall_grid)
            ok = loc < len(recall)
            values[t, ok] = envelope[t, loc[ok]]
        aps.append(values.mean())
    return np.mean(aps) if aps else np.nan


def interval(values):
    valid = values[np.isfinite(values)]
    return {"valid": int(valid.size), "requested": int(values.size),
            "percentile_95": np.quantile(valid, [.025, .975]).tolist() if valid.size else None}


def count_matrix(images, cats, gt, predictions, policies, folds):
    by_id = indexed_predictions(predictions, images, cats)
    fold = {iid: n for n, part in enumerate(folds) for iid in part}
    ordered_ids = sorted(images)
    matrices = {}
    for policy, cuts in policies.items():
        for cid, cat in cats.items():
            if cat["name"] not in CRITICAL:
                continue
            limits = cuts[cat["name"]]
            if len(limits) != len(folds):
                raise ValueError("Expected one held-out cutoff per fold")
            rows = []
            for iid in ordered_ids:
                g = gt[cid, iid]
                events, _ = paired.classify(g, by_id[cid, iid], .50)
                active_tp = sum(outcome == "tp" and paired.active(score, limits[fold[iid]])
                                for score, outcome in events)
                rows.append((active_tp, sum(not (x.get("ignore") or x.get("iscrowd")) for x in g)))
            matrices[f"{policy}/{cat['name']}"] = np.asarray(rows, dtype=np.int64)
    return matrices


def summarize(reg_dir, spec_path, output, reference):
    reg = read(reg_dir / "registration.json")
    spec = read(spec_path)
    ann = common.annotation_path("val")
    images, cats, gt, digest = paired.read_gt(ann)
    ids = sorted(images)
    if (reg["annotation_sha256"] != digest or reg["seed"] != SEED or reg["repetitions"] != REPETITIONS
            or common.sha256(reg_dir / "draws.npy") != reg["draws_sha256"]
            or sorted(i for group in reg["groups"] for i in group) != ids):
        raise ValueError("Resampling registration no longer matches the cohort or saved indices")
    folds = spec["fold_ids"]
    if folds not in (reg["fold_ids"], [ids]) or reference not in spec["streams"]:
        raise ValueError("Invalid fold identity or reference stream")
    draws = np.load(reg_dir / "draws.npy", allow_pickle=False)
    groups = reg["groups"]
    if draws.shape != (REPETITIONS, len(groups)) or draws.min() < 0 or draws.max() >= len(groups):
        raise ValueError("Invalid saved bootstrap indices")
    samples = [[iid for group in row for iid in groups[group]] for row in draws]
    position = {iid: n for n, iid in enumerate(ids)}
    weights = np.asarray([np.bincount([position[i] for i in row], minlength=len(ids)) for row in samples])
    reserve(output, [common.REPO / "results", common.DATA_ROOT, reg_dir, spec_path.parent])
    results, values, hashes = {}, {}, {}
    for name, stream in spec["streams"].items():
        path = Path(stream["predictions"])
        hashes[name] = common.sha256(path)
        if stream.get("sha256", hashes[name]) != hashes[name]:
            raise ValueError(f"Predictions changed: {path}")
        cells, ap = coco_cells(ann, path, ids)
        if not np.isclose(sample_ap(cells, ids), ap, atol=1e-12, rtol=0):
            raise ValueError("Bootstrap point AP differs from the official COCO evaluator")
        scores = {"AP50_95": np.asarray([sample_ap(cells, sample) for sample in samples])}
        for key, m in count_matrix(images, cats, gt, read(path), stream["policies"], folds).items():
            totals = weights @ m
            scores[key] = np.divide(totals[:, 0], totals[:, 1], out=np.full(len(totals), np.nan),
                                    where=totals[:, 1] > 0)
        values[name] = scores
        results[name] = {key: interval(vector * 100) for key, vector in scores.items()}
    base = values[reference]
    for name, scores in values.items():
        results[name]["paired_delta_pp"] = {key: interval((v - base[key]) * 100)
                                             for key, v in scores.items() if key in base}
    common.save_json(output / "intervals.json", {"reference": reference, "units": "percent or percentage points",
        "registration_sha256": common.sha256(reg_dir / "registration.json"), "inputs_sha256": common.sha256(spec_path),
        "predictions_sha256": hashes, "streams": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    lock = sub.add_parser("register")
    lock.add_argument("--workpieces", type=Path)
    for action in ("seal", "verify"):
        sub.add_parser(action).add_argument("--root", type=Path, required=True)
    calculate = sub.add_parser("intervals")
    calculate.add_argument("--registration", type=Path, required=True)
    calculate.add_argument("--inputs", type=Path, required=True)
    calculate.add_argument("--reference", default="default")
    for p in (lock, calculate):
        p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command in ("seal", "verify"):
        paths = ("bootstrap/registration.json", "bootstrap/draws.npy", "C-plan/plan.json", "implementation.sha")
        hashes = {name: common.sha256(args.root / name) for name in paths}
        receipt = args.root / "preregistration.json"
        if args.command == "seal":
            with receipt.open("x", encoding="utf-8") as f:
                json.dump(hashes, f, indent=2)
        elif read(receipt) != hashes:
            raise ValueError("Preregistration changed since the experiment was prepared")
    elif args.command == "register":
        register(args.output, args.workpieces)
    else:
        summarize(args.registration, args.inputs, args.output, args.reference)


if __name__ == "__main__":
    main()
