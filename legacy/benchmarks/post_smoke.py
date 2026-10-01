from pathlib import Path
import time, subprocess, json

r = Path("/home/seu/Desktop/detr")
while True:
    p = r / "reports/benchmark_smoke_full_v2.json"
    if p.exists() and len(json.loads(p.read_text())) == 5:
        break
    time.sleep(5)
results = []
for name, extra in [
    ("coco_detr", ["--init", "coco", "--epochs", "1"]),
    (
        "resume_detr",
        ["--resume", str(r / "outputs/benchmarks/smoke_detr_full_v2/checkpoint.pth"), "--epochs", "2"],
    ),
]:
    log = r / "logs" / ("benchmark_" + name + "_v3.log")
    out = r / "outputs/benchmarks" / ("smoke_" + name + "_v3")
    with log.open("w") as f:
        code = subprocess.call(
            [
                str(r / "benchmarks/run.sh"),
                "detr",
                "--max-train-batches",
                "72",
                "--max-val-images",
                "32",
                "--output",
                str(out),
            ]
            + extra,
            stdin=subprocess.DEVNULL,
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    results.append({"test": name, "returncode": code, "output": str(out), "log": str(log)})
    (r / "reports/benchmark_extra_checks.json").write_text(json.dumps(results, indent=2))
