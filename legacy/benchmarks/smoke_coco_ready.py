from pathlib import Path
import subprocess, json, time

r = Path("/home/seu/Desktop/detr")
results = []
for name in ["detr", "deformable_detr", "dab_detr", "dn_detr", "dino"]:
    out = r / "outputs/benchmarks" / ("smoke_" + name + "_coco_ready_v6")
    log = r / "logs" / ("benchmark_smoke_" + name + "_coco_ready_v6.log")
    cmd = [
        str(r / "benchmarks/run.sh"),
        name,
        "--epochs",
        "1",
        "--max-train-batches",
        "72",
        "--max-val-images",
        "32",
        "--output",
        str(out),
    ]
    start = time.time()
    with log.open("w") as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        (r / "logs/benchmark_smoke_current.json").write_text(
            json.dumps({"model": name, "pid": p.pid, "output": str(out), "log": str(log)})
        )
        code = p.wait()
    row = {
        "model": name,
        "returncode": code,
        "elapsed_seconds": time.time() - start,
        "output": str(out),
        "log": str(log),
    }
    results.append(row)
    (r / "reports/benchmark_smoke_coco_ready_v6.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(row), flush=True)
