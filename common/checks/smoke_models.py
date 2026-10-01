#!/usr/bin/env python
import datetime
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMMON = HERE.parent
sys.path.insert(0, str(COMMON))
from project_paths import REPORTS_ROOT, SERVER_ROOT

ROOT = SERVER_ROOT
RESULTS = REPORTS_ROOT / "checks"
RESULTS.mkdir(parents=True, exist_ok=True)
status = {
    "status": "running",
    "models": [],
    "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
}
path = RESULTS / "gpu_smoke_status.json"
for name, batches in [
    ("rtdetr", 24),
    ("detr", 24),
    ("deformable_detr", 24),
    ("dab_detr", 24),
    ("dn_detr", 72),
    ("dino", 72),
]:
    out = ROOT / "outputs/weld_only" / ("smoke_" + name + "_6class_v1")
    log = RESULTS / ("smoke_" + name + "_6class_v1.log")
    status["current_model"] = name
    path.write_text(json.dumps(status, indent=2))
    cmd = [
        sys.executable,
        "-u",
        str(COMMON / "train.py"),
        "--model",
        name,
        "--epochs",
        "1",
        "--max-train-batches",
        str(batches),
        "--max-val-images",
        "16",
        "--output",
        str(out),
    ]
    with log.open("w") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    report = json.loads((out / "run_report.json").read_text()) if (out / "run_report.json").exists() else {}
    result = {
        "model": name,
        "returncode": p.returncode,
        "output": str(out),
        "log": str(log),
        "status": report.get("status"),
        "optimizer_updates": report.get("optimizer_updates"),
        "peak_allocated_mib": report.get("peak_allocated_mib"),
        "peak_reserved_mib": report.get("peak_reserved_mib"),
        "checkpoint_strict_reload": report.get("checkpoint_strict_reload"),
    }
    status["models"].append(result)
    valid = (
        p.returncode == 0
        and report.get("status") == "success"
        and report.get("optimizer_updates", 0) > 0
        and report.get("checkpoint_strict_reload")
        and report.get("peak_reserved_mib", 99999) < 24 * 1024
    )
    print("MODEL_SMOKE", json.dumps(result), flush=True)
    if not valid:
        status["status"] = "failed"
        path.write_text(json.dumps(status, indent=2))
        raise SystemExit(1)
    path.write_text(json.dumps(status, indent=2))
status["status"] = "success"
status["finished_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
status.pop("current_model", None)
path.write_text(json.dumps(status, indent=2))
print("ALL_SIX_MODELS_PASS", flush=True)
