#!/usr/bin/env python
"""Verify a completed one-epoch run against its saved configuration."""

from pathlib import Path
import argparse, sys, json, math, ctypes

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rtdetr_pytorch"))
import torch, yaml
from src.core import YAMLConfig

p = argparse.ArgumentParser()
p.add_argument("--output", default="outputs/smoke_r50_weld_1280")
p.add_argument("--report", default="reports/final_validation.json")
args = p.parse_args()
torch.set_num_threads(4)
out = (ROOT / args.output).resolve()
report = json.loads((out / "run_report.json").read_text())
assert report["status"] == "success"
assert report["peak_torch_reserved_mb"] < report["total_vram_mb"]
assert report["observed_data_workers"] >= report["train_workers"]
assert report["data_worker_cpu_seconds"] > 0
saved = yaml.safe_load((out / "resolved_config.yml").read_text())
# Resolved snapshots contain all settings and need no relative includes.
saved.pop("__include__", None)
snapshot = out / "verified_config.yml"
snapshot.write_text(yaml.safe_dump(saved, sort_keys=False))
cfg = YAMLConfig(str(snapshot), use_amp=True)
size = report["resolution"]
assert report["val_resolution"] == size
assert saved["HybridEncoder"]["eval_spatial_size"] == size
assert saved["RTDETRTransformer"]["eval_spatial_size"] == size
checkpoint = torch.load(out / "best.pth", map_location="cpu")
assert checkpoint["last_epoch"] == 0
assert checkpoint["model"]["decoder.enc_score_head.weight"].shape[0] == saved["num_classes"]
assert all(torch.isfinite(v).all().item() for v in checkpoint["model"].values() if torch.is_floating_point(v))
cfg.model.load_state_dict(checkpoint["model"], strict=True)
steps = [float(s["step"]) for s in checkpoint["optimizer"]["state"].values() if "step" in s]
assert steps and min(steps) > 0
record = json.loads((out / "log.txt").read_text().splitlines()[-1])
assert math.isfinite(record["train_loss"])
assert len(record["test_coco_eval_bbox"]) == 12
assert all(math.isfinite(v) for v in record["test_coco_eval_bbox"])
tr = saved["train_dataloader"]
va = saved["val_dataloader"]
ntrain = len(json.loads(Path(tr["dataset"]["ann_file"]).read_text())["images"])
nval = len(json.loads(Path(va["dataset"]["ann_file"]).read_text())["images"])
nbatch = ntrain // tr["batch_size"] if tr["drop_last"] else math.ceil(ntrain / tr["batch_size"])
report.update(
    checkpoint_load_strict=True,
    checkpoint_parameters_finite=True,
    optimizer_step_min=min(steps),
    optimizer_step_max=max(steps),
    mean_train_loss=record["train_loss"],
    smoke_ap=record["test_coco_eval_bbox"][0],
    smoke_ap50=record["test_coco_eval_bbox"][1],
    checkpoint=str(out / "best.pth"),
    train_batches=nbatch,
    train_images_per_epoch=nbatch * tr["batch_size"] if tr["drop_last"] else ntrain,
    train_images_total=ntrain,
    val_images=nval,
    val_batches=math.ceil(nval / va["batch_size"]),
    note="Single-epoch smoke test; metrics are not final accuracy.",
)
lib = ctypes.CDLL("libnvrtc.so")
major, minor = ctypes.c_int(), ctypes.c_int()
assert lib.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor)) == 0
report["nvrtc_version"] = [major.value, minor.value]
ctypes.CDLL("libcudnn_cnn_infer.so.8")
report["cuda_libraries_load"] = True
(ROOT / args.report).write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
print("FINAL_VALIDATION_SUCCESS")
