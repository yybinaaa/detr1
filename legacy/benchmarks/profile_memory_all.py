#!/usr/bin/env python
from pathlib import Path
import json, subprocess, sys

root = Path(__file__).resolve().parents[1]
results = []
for name in ["detr", "deformable_detr", "dab_detr", "dn_detr", "dino"]:
    p = subprocess.run(
        [sys.executable, str(root / "benchmarks/profile_inference_memory.py"), name],
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    print(p.stdout, flush=True)
    if p.returncode:
        raise RuntimeError(f"{name} profiling failed")
    results.append(json.loads((root / "reports" / f"inference_memory_{name}.json").read_text()))
(root / "reports/inference_memory_comparison.json").write_text(
    json.dumps({"status": "success", "models": results}, indent=2)
)
