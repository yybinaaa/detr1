#!/usr/bin/env python
import argparse
import json
import sys
from pathlib import Path

import torch

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--version", default="v1_base")
a = p.parse_args()
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
import model_factory as mf
import weld_data as wd
from project_paths import REPORTS_ROOT

torch.set_num_threads(4)
model, criterion, post, args = mf.build(a.model, a.version)
pretrained = mf.load_coco_weights(a.model, model)
classes = wd.dataset_classes()
assert args.num_classes == len(classes) == 6
logits_classes = 7 if a.model == "detr" else 6
outputs = {
    "pred_logits": torch.randn(1, 900 if a.model == "dino" else 300, logits_classes),
    "pred_boxes": torch.rand(1, 900 if a.model == "dino" else 300, 4),
}
pred = post["bbox"](outputs, torch.tensor([[960, 1280]]))[0]
assert ((pred["labels"] >= 0) & (pred["labels"] < 6)).all()
for key in ["boxes", "scores"]:
    assert torch.isfinite(pred[key]).all()
assert criterion.num_classes == 6
params = sum(v.numel() for v in model.parameters())
report = {
    "status": "success",
    "model": a.model,
    "classes": classes,
    "num_classes": 6,
    "parameters": params,
    "pretrained": pretrained,
    "postprocessor_category_bounds_checked": True,
    "train_images": len(wd.WeldDataset("train", 1280, False)),
    "val_images": len(wd.WeldDataset("val", 1280, False)),
}
(REPORTS_ROOT / "checks").mkdir(parents=True, exist_ok=True)
(REPORTS_ROOT / f"checks/cpu_validation_{a.model}.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report), flush=True)
