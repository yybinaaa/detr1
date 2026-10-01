#!/usr/bin/env python
"""Confirm the precision-envelope workaround preserves COCO results."""

from pathlib import Path
import sys, pickle, copy, json, contextlib, io
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rtdetr_pytorch"))
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from src.data.coco.stable_coco_eval import StableCOCOeval

rows = []


def compare(name, e):
    ref = copy.deepcopy(e)
    new = copy.deepcopy(e)
    with contextlib.redirect_stdout(io.StringIO()):
        COCOeval.accumulate(ref)
        StableCOCOeval.accumulate(new)
        ref.summarize()
        new.summarize()
    for key in ("precision", "recall", "scores"):
        np.testing.assert_array_equal(ref.eval[key], new.eval[key])
    np.testing.assert_array_equal(ref.stats, new.stats)
    rows.append({"case": name, "arrays_exactly_equal": True, "metrics": new.stats.tolist()})


with (ROOT / "reports/coco_1280_diagnostic.pkl").open("rb") as f:
    compare("actual_517_validation_images", pickle.load(f))
dataset = {
    "images": [{"id": i, "width": 100, "height": 100} for i in [1, 2, 3]],
    "categories": [{"id": i, "name": str(i)} for i in [0, 1, 2]],
    "annotations": [
        {"id": 1, "image_id": 1, "category_id": 0, "bbox": [20, 20, 10, 10], "area": 100, "iscrowd": 0},
        {"id": 2, "image_id": 2, "category_id": 1, "bbox": [30, 30, 20, 20], "area": 400, "iscrowd": 1},
        {"id": 3, "image_id": 3, "category_id": 1, "bbox": [0, 0, 80, 80], "area": 6400, "iscrowd": 0},
    ],
}
detections = [
    {"image_id": 1, "category_id": 0, "bbox": [20, 20, 10, 10], "score": 0.9},
    {"image_id": 1, "category_id": 0, "bbox": [20, 20, 10, 10], "score": 0.8},
    {"image_id": 1, "category_id": 1, "bbox": [50, 50, 10, 10], "score": 0.7},
    {"image_id": 2, "category_id": 1, "bbox": [30, 30, 10, 10], "score": 0.95},
    {"image_id": 3, "category_id": 1, "bbox": [0, 0, 80, 80], "score": 0.6},
]
for name, dets in [
    ("mixed_true_false_duplicate_crowd", detections),
    ("one_detection", detections[:1]),
    ("empty_detections", []),
]:
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = copy.deepcopy(dataset)
        gt.createIndex()
        if dets:
            dt = gt.loadRes(copy.deepcopy(dets))
        else:
            dt = COCO()
            dt.dataset = {**copy.deepcopy(dataset), "annotations": []}
            dt.createIndex()
        e = COCOeval(gt, dt, "bbox")
        e.evaluate()
    compare(name, e)
report = {
    "status": "success",
    "change": "Equivalent reverse cumulative maximum replaces Python precision-envelope loop.",
    "root_cause": "The original float/list exception was transient and not reproduced in five standalone replays; no hardware or interpreter cause is established.",
    "cases": rows,
}
(ROOT / "reports/coco_compat_validation.json").write_text(json.dumps(report, indent=2))
print(json.dumps({"status": "success", "exactly_equal_cases": [x["case"] for x in rows]}, indent=2))
