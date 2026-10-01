#!/usr/bin/env python
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
COMMON = HERE.parent
sys.path.insert(0, str(COMMON))
from project_paths import DATA_ROOT, REPORTS_ROOT, SERVER_ROOT

ROOT = SERVER_ROOT
RESULTS = REPORTS_ROOT / "checks"
RESULTS.mkdir(parents=True, exist_ok=True)
NAMES = ["overlap", "porosity", "slag", "spatter", "undercut", "weld"]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(out, resume=None):
    command = [sys.executable, str(COMMON / "train.py"), "--model", "detr", "--output", str(out)]
    if resume:
        command += ["--resume", str(resume)]
    return subprocess.run(
        command, capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    )


checks = []
with tempfile.TemporaryDirectory(prefix="cpu_preflight_") as temp:
    base = Path(temp)
    out = base / "existing_output"
    out.mkdir()
    config = out / "config.json"
    report = out / "run_report.json"
    config.write_bytes(b'{"preserve":"prior config bytes"}\n')
    report.write_bytes(b'{"preserve":"prior report bytes"}\n')
    before = {p.name: sha(p) for p in [config, report]}
    old = ROOT / "outputs/benchmarks/detr_r50_1280_120ep/checkpoint.pth"
    assert old.is_file()
    result = run(out, old)
    assert result.returncode != 0 and "Checkpoint classes mismatch" in result.stderr, result.stderr
    assert {p.name: sha(p) for p in [config, report]} == before and not (out / ".run.lock").exists()
    checks.append(
        {
            "case": "actual_old_seven_class_resume_rejected_before_output_write",
            "checkpoint": str(old),
            "metadata_sha256_unchanged": before,
            "cuda_visible_devices": "",
        }
    )
    valid_cfg = {
        "model": "detr",
        "classes": NAMES,
        "dataset_root": str(DATA_ROOT),
        "annotations_sha256": {p.name: sha(p) for p in (DATA_ROOT / "annotations").glob("instances_*.json")},
    }
    for field, value, expected in [
        ("model", "dino", "Checkpoint model mismatch"),
        ("dataset_root", str(ROOT / "data/weld"), "Checkpoint dataset root mismatch"),
        ("annotations_sha256", {}, "Checkpoint dataset fingerprint mismatch"),
    ]:
        cfg = {**valid_cfg, field: value}
        checkpoint = base / (field + ".pth")
        torch.save({"config": cfg}, checkpoint)
        result = run(out, checkpoint)
        assert result.returncode != 0 and expected in result.stderr, result.stderr
        assert {p.name: sha(p) for p in [config, report]} == before and not (out / ".run.lock").exists()
        checks.append({"case": field + "_mismatch_rejected", "metadata_unchanged": True})
    for name in ["training_pending.pth", "checkpoint.pth", "best.pth", "metrics.jsonl"]:
        file = out / name
        file.write_bytes(b"existing training state sentinel")
        state_sha = sha(file)
        result = run(out)
        assert (
            result.returncode != 0 and "use --resume" in result.stderr and name in result.stderr
        ), result.stderr
        assert sha(file) == state_sha and {p.name: sha(p) for p in [config, report]} == before
        assert not (out / ".run.lock").exists()
        file.unlink()
        checks.append({"case": "fresh_rejected_with_" + name, "metadata_and_state_unchanged": True})
    print("CPU_PREFLIGHT_GATES_PASS", len(checks), flush=True)
    result = {"status": "success", "checks": checks, "no_cuda_used": True}
    (RESULTS / "cpu_output_preflight_validation.json").write_text(json.dumps(result, indent=2))
