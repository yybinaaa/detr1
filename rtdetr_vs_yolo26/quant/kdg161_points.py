"""Image-paired operating points for the #161 detector and decoder comparisons."""
from collections import Counter, defaultdict
from decimal import Decimal

from pa18_metrics import CRITICAL, indexed_predictions
from quant import paired_int8_errors as paired
from quant.ptq_threshold_transfer import rates


POLICIES = ("A2", "A1", "A0")
BUDGETS = {"A0": 1, "A1": 1, "A2": Decimal("0.90")}
ANCHOR = {"overlap": (108, 112), "porosity": (549, 1636), "slag": (324, 453), "spatter": (80, 130)}


def size_band(row):
    short = min(row["width"], row["height"])
    if short >= 3840:
        return "ge3840"
    return "ge3072_lt3840" if short >= 3072 else "lt3072"


def events_for_stream(images, cats, gt, predictions):
    """Assign stable per-image/category score ranks and original COCO GT ids once, before thresholding."""
    det = indexed_predictions(predictions, images, cats)
    result = {}
    for cid, cat in cats.items():
        by_image = {}
        for iid in images:
            boxes = det[cid, iid]
            annotations = gt[cid, iid]
            normal = [g for g in annotations if not (g.get("ignore") or g.get("iscrowd"))]
            ignored = [g for g in annotations if g.get("ignore") and not g.get("iscrowd")]
            crowds = [g for g in annotations if g.get("iscrowd")]
            matches, remaining, _ = paired.match(normal, boxes, .50)
            _, remaining, _ = paired.match(ignored, remaining, .50)
            hit_ids = {id(d): g["id"] for g, d, _ in matches}
            fp_ids = {id(d) for d in remaining if not any(paired.crowd_overlap(d, g) >= .50 for g in crowds)}
            rows = [(d["score"], "tp" if id(d) in hit_ids else "fp" if id(d) in fp_ids else "ignored",
                     hit_ids.get(id(d))) for d in boxes]
            by_image[iid] = {"rows": rows, "n_gt": len(normal)}
        result[cat["name"]] = by_image
    return result


def fit_cuts(events, folds, budget):
    def fit(by_image, ids):
        rows = [(score, kind) for iid in ids for score, kind, _ in by_image[iid]["rows"]]
        return paired.budget_threshold(rows, int(Decimal(str(budget)) * len(ids)))

    if len(folds) != 2 or set(folds[0]) & set(folds[1]) or not all(folds):
        raise ValueError("Two nonempty disjoint folds are required")
    all_ids = folds[0] + folds[1]
    if any(set(all_ids) != set(by_image) or len(all_ids) != len(by_image) for by_image in events.values()):
        raise ValueError("Cross-fit folds must cover each image exactly once")
    held = {name: [fit(by_image, folds[1]), fit(by_image, folds[0])] for name, by_image in events.items()}
    full = {name: fit(by_image, all_ids) for name, by_image in events.items()}
    return held, full


def evaluate_points(events, images, folds, held):
    """Apply fixed held-fold cutoffs. Full-data field cutoffs use one evaluation fold."""
    classes, details = {}, {}
    for name, by_image in events.items():
        pooled = Counter()
        bands = defaultdict(Counter)
        per_fold = []
        per_image = {}
        for index, ids in enumerate(folds):
            cut = held[name][index]
            fold_stat = Counter()
            for iid in ids:
                entry = by_image[iid]
                hit, excluded_hit, false_positive, excluded_fp = [], [], [], []
                ignored = 0
                for rank, (score, kind, gt_id) in enumerate(entry["rows"]):
                    active = paired.active(score, cut)
                    if kind == "tp":
                        (hit if active else excluded_hit).append(gt_id)
                    elif kind == "fp":
                        (false_positive if active else excluded_fp).append(rank)
                    elif active:
                        ignored += 1
                stat = dict(images=1, evaluable_gt=entry["n_gt"], tp=len(hit), fp=len(false_positive),
                            fn=entry["n_gt"] - len(hit), ignored_detections=ignored)
                fold_stat.update(stat)
                bands[size_band(images[iid])].update(stat)
                per_image[iid] = {"hit_gt_ids": hit, "excluded_gt_ids": excluded_hit,
                                  "fp_ranks": false_positive, "excluded_fp_ranks": excluded_fp}
            pooled.update(fold_stat)
            per_fold.append({"cutoff": cut, **rates(fold_stat)})
        classes[name] = {"folds": per_fold, "pooled": rates(pooled), "size_bands": {
            band: rates(raw) for band, raw in bands.items()}}
        details[name] = per_image
    return classes, details


def quality(ap, reference_ap, classes, anchor):
    """Apply recall floors relative to the original default (or independent same-field default)."""
    per = {}
    for name in CRITICAL:
        raw = classes[name]["pooled"]
        ref_tp, den = anchor[name]
        if den != raw["evaluable_gt"]:
            raise ValueError(f"{name}: candidate and reference denominators differ")
        delta = 100 * (raw["tp"] - ref_tp) / den if den else None
        per[name] = {"recall_delta_pp": delta, "fp_per_image": raw["fp_per_image"],
                     "passed": delta is not None and delta >= -1 and raw["fp"] <= raw["images"]}
    ap_delta = 100 * (ap - reference_ap) if None not in (ap, reference_ap) else None
    return {"ap_delta_pp": ap_delta, "critical": per, "passed": ap_delta is not None and
            ap_delta >= -.30 - 1e-10 and all(row["passed"] for row in per.values())}


def transitions(reference, observed, images):
    by_class = {}
    for name, by_image in observed.items():
        changes = {}
        for iid, row in by_image.items():
            first, second = set(reference[name][iid]["hit_gt_ids"]), set(row["hit_gt_ids"])
            changes[iid] = {"size_band": size_band(images[iid]), "lost": sorted(first - second),
                            "gained": sorted(second - first)}
        by_class[name] = changes
    return by_class
