from pathlib import Path
import subprocess, json, time

R = Path("/home/seu/Desktop/detr")
names = ["detr", "deformable_detr", "dab_detr", "dn_detr", "dino"]
queue = R / "reports/benchmark_smoke_coco_ready_v6.json"
while not queue.exists() or len(json.loads(queue.read_text())) < 5:
    time.sleep(2)
paths = {}
for name in names:
    out = R / "outputs/benchmarks" / ("smoke_" + name + "_coco_ready_v6")
    d = json.loads((out / "run_report.json").read_text())
    if d["status"] == "success" and d["peak_reserved_mib"] < 22000:
        paths[name] = str(out)
        continue
    for version, batch in ([(7, 6), (8, 3), (9, 2)] if name == "dn_detr" else [(7, 3), (8, 2), (9, 1)]):
        cfgpath = R / "benchmarks/configs" / (name + ".json")
        cfg = json.loads(cfgpath.read_text())
        cfg["batch_size"] = batch
        cfgpath.write_text(json.dumps(cfg, indent=2) + "\n")
        out = R / "outputs/benchmarks" / ("smoke_" + name + "_coco_ready_v" + str(version))
        log = R / "logs" / ("benchmark_smoke_" + name + "_coco_ready_v" + str(version) + ".log")
        with log.open("w") as f:
            code = subprocess.call(
                [
                    str(R / "benchmarks/run.sh"),
                    name,
                    "--epochs",
                    "1",
                    "--max-train-batches",
                    "72",
                    "--max-val-images",
                    "32",
                    "--output",
                    str(out),
                ],
                stdin=subprocess.DEVNULL,
                stdout=f,
                stderr=subprocess.STDOUT,
            )
        d = json.loads((out / "run_report.json").read_text())
        print(name, batch, code, d.get("peak_reserved_mib"), d.get("error"), flush=True)
        if code and "OutOfMemoryError" not in str(d.get("error")):
            raise RuntimeError(name + " failed for a non-memory reason: " + str(d.get("error")))
        if code == 0 and d["peak_reserved_mib"] < 22000:
            paths[name] = str(out)
            break
    else:
        raise RuntimeError(name + " has no validated memory-safe configuration")
(R / "reports/benchmark_final_probe_paths.json").write_text(json.dumps(paths, indent=2))
print("ALL_READY", paths, flush=True)
