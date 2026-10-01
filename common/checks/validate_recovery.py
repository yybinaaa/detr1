#!/usr/bin/env python
import json
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import validation as m
from checkpointing import atomic_save
from coco_eval_runner import run_metrics
from project_paths import DATA_ROOT, REPORTS_ROOT
from weld_data import dataset_classes

data = json.loads((DATA_ROOT / "annotations/instances_val.json").read_text())
with tempfile.TemporaryDirectory(prefix="cpu_recovery_") as tmp:
    out = Path(tmp)
    pred = out / "predictions.json"
    pred.write_text(
        json.dumps(
            {
                "ids": [v["id"] for v in data["images"]],
                "results": [
                    {
                        "image_id": a["image_id"],
                        "category_id": a["category_id"],
                        "bbox": a["bbox"],
                        "score": 1.0,
                    }
                    for a in data["annotations"]
                    if not a.get("iscrowd", 0)
                ],
            }
        )
    )
    result = run_metrics(pred, out / "metrics.json", len(data["images"]))
    assert result["images"] == 349 and result["metrics"][0] > 0.999999
    retry = out / "retry.py"
    retry.write_text(
        "import json,sys\nfrom pathlib import Path\np=Path(sys.argv[1]);n=int(p.read_text()) if p.exists() else 0;p.write_text(str(n+1))\nif n==0:raise RuntimeError('intentional one-shot CPU evaluator failure')\nPath(sys.argv[2]).write_text(json.dumps({'images':349,'metrics':[1.0]*12}))\n"
    )
    result2 = run_metrics(
        pred,
        out / "retry_metrics.json",
        349,
        command=[sys.executable, str(retry), str(out / "attempts"), str(out / "retry_metrics.json")],
    )
    assert (out / "attempts").read_text() == "2"
    # Exercise atomic completion preserving full checkpoint state and best selection.
    ck = {
        "epoch": 0,
        "updates": 2,
        "best_ap": -1.0,
        "config": {"classes": dataset_classes()},
        "model": {"weight": torch.ones(2)},
        "ema": {"weight": torch.ones(2)},
        "optimizer": {"state": {}},
        "scheduler": {"last_epoch": 1},
        "scaler": {"scale": 65536.0},
        "training_stats": {
            "train_images": 12,
            "train_batches": 2,
            "optimizer_updates": 2,
            "total_updates": 2,
            "train_loss": 3.5,
        },
        "evaluation_pending": True,
    }
    atomic_save(ck, out / "training_pending.pth")
    m.evaluate = lambda *args: ([0.5, 0.7] + [0.1] * 10, 349)
    cli = type("CLI", (), {"model": "detr", "max_val_images": 0})()
    best = m.finalize_epoch(ck, cli, None, None, None, None, out, -1.0)
    loaded = torch.load(out / "checkpoint.pth", map_location="cpu")
    assert best == 0.5 and loaded["evaluation_pending"] == False
    assert all(
        k in loaded
        for k in [
            "model",
            "ema",
            "optimizer",
            "scheduler",
            "scaler",
            "rng_python",
            "rng_numpy",
            "rng_torch",
            "rng_cuda",
        ]
    )
    assert not (out / "training_pending.pth").exists() and (out / "best.pth").exists()
    assert len((out / "metrics.jsonl").read_text().splitlines()) == 1
    report = {
        "status": "success",
        "actual_validation_images": result["images"],
        "perfect_prediction_ap": result["metrics"][0],
        "fresh_process_retry_recovery_attempts": 2,
        "pending_training_state_finalize_verified": True,
    }
    (REPORTS_ROOT / "checks").mkdir(parents=True, exist_ok=True)
    (REPORTS_ROOT / "checks/cpu_recovery_validation.json").write_text(json.dumps(report, indent=2))
    print("CPU_RECOVERY_PASS", json.dumps(report))
