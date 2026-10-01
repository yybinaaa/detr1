#!/usr/bin/env python
import json
import subprocess
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
COMMON = HERE.parent
sys.path.insert(0, str(COMMON))
from project_paths import REPORTS_ROOT, SERVER_ROOT

ROOT = SERVER_ROOT
RESULTS = REPORTS_ROOT / "checks"
RESULTS.mkdir(parents=True, exist_ok=True)
out = ROOT / "outputs/weld_only/smoke_pending_resume_v1"
common = [
    "--model",
    "detr",
    "--epochs",
    "1",
    "--max-train-batches",
    "12",
    "--max-val-images",
    "16",
    "--output",
    str(out),
]
fail_log = RESULTS / "pending_expected_failure.log"
with fail_log.open("w") as f:
    failed = subprocess.run(
        [sys.executable, "-u", str(HERE / "pending_failure_probe.py"), *common],
        stdout=f,
        stderr=subprocess.STDOUT,
    )
assert failed.returncode != 0 and (out / "training_pending.pth").exists()
assert not (out / "metrics.jsonl").exists() and not (out / "checkpoint.pth").exists()
ck = torch.load(out / "training_pending.pth", map_location="cpu")
assert ck["epoch"] == 0 and ck["evaluation_pending"] and ck["updates"] > 0
assert all(
    k in ck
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
saved_updates = ck["updates"]
del ck
resume_log = RESULTS / "pending_resume_completion.log"
with resume_log.open("w") as f:
    resumed = subprocess.run(
        [
            sys.executable,
            "-u",
            str(COMMON / "train.py"),
            *common,
            "--resume",
            str(out / "training_pending.pth"),
        ],
        stdout=f,
        stderr=subprocess.STDOUT,
    )
assert resumed.returncode == 0, resume_log.read_text()[-3000:]
text = resume_log.read_text()
assert "RESUME_PENDING_EVALUATION 1" in text and "\nTRAIN " not in text
rows = [json.loads(s) for s in (out / "metrics.jsonl").read_text().splitlines()]
assert len(rows) == 1 and rows[0]["epoch"] == 1 and rows[0]["total_updates"] == saved_updates
assert not (out / "training_pending.pth").exists()
ck = torch.load(out / "checkpoint.pth", map_location="cpu")
assert ck["epoch"] == 0 and not ck["evaluation_pending"] and ck["updates"] == saved_updates
report = json.loads((out / "run_report.json").read_text())
assert report["status"] == "success" and report["checkpoint_strict_reload"]
result = {
    "status": "success",
    "expected_failed_evaluation_preserved_full_training_state": True,
    "resume_evaluated_same_epoch_without_training_again": True,
    "metrics_rows": len(rows),
    "optimizer_updates_preserved": saved_updates,
    "checkpoint_strict_reload": True,
    "output": str(out),
}
(RESULTS / "gpu_pending_resume_validation.json").write_text(json.dumps(result, indent=2))
print("PENDING_RESUME_PASS", json.dumps(result), flush=True)
