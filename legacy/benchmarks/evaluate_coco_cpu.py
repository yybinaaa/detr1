#!/usr/bin/env python
"""Run the unchanged COCO evaluator in a fresh CPU-only process."""

import argparse, copy, importlib.util, json, math, os
from pathlib import Path
from pycocotools.coco import COCO

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("--input", required=True)
p.add_argument("--output", required=True)
a = p.parse_args()
spec = importlib.util.spec_from_file_location(
    "stable_coco", ROOT / "rtdetr_pytorch/src/data/coco/stable_coco_eval.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
data = json.loads(Path(a.input).read_text())
coco = COCO(str(ROOT / "data/weld/annotations/instances_val.json"))
if data["results"]:
    dt = coco.loadRes(data["results"])
else:
    dt = COCO()
    dt.dataset = {**copy.deepcopy(coco.dataset), "annotations": []}
    dt.createIndex()
evaluator = module.StableCOCOeval(coco, dt, "bbox")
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
