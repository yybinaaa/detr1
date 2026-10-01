#!/usr/bin/env python
"""Run the unchanged COCO evaluator in a fresh CPU-only process.

Input: {"ids": [...], "results": [COCO detections]}; output: {"metrics": [12 COCO stats], "images": N}.
"""

import argparse
import copy
import importlib.util
import json
import math
import os
from pathlib import Path

from pycocotools.coco import COCO

from project_paths import DATA_ROOT, rtdetr_stable_coco_eval


def load_stable_cocoeval():
    spec = importlib.util.spec_from_file_location("stable_coco", rtdetr_stable_coco_eval())
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.StableCOCOeval


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()

    StableCOCOeval = load_stable_cocoeval()
    data = json.loads(Path(a.input).read_text())
    coco = COCO(str(DATA_ROOT / "annotations/instances_val.json"))
    if data["results"]:
        dt = coco.loadRes(data["results"])
    else:  # no detections at all: evaluate against an empty result set
        dt = COCO()
        dt.dataset = {**copy.deepcopy(coco.dataset), "annotations": []}
        dt.createIndex()

    evaluator = StableCOCOeval(coco, dt, "bbox")
    evaluator.params.imgIds = data["ids"]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    metrics = evaluator.stats.tolist()
    assert len(metrics) == 12 and all(math.isfinite(x) for x in metrics)

    out = Path(a.output)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps({"metrics": metrics, "images": len(data["ids"])}))
    os.replace(tmp, out)


if __name__ == "__main__":
    main()
