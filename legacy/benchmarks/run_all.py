#!/usr/bin/env python
"""Sequential 120-epoch runs. Never skips or resumes an existing run silently."""

from pathlib import Path
import argparse, datetime, fcntl, json, subprocess, sys, os

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("--resume", action="store_true")
p.add_argument("--epochs", type=int, default=120)
p.add_argument(
    "--models",
    nargs="+",
    choices=["detr", "deformable_detr", "dab_detr", "dn_detr", "dino"],
    default=["detr", "deformable_detr", "dab_detr", "dn_detr", "dino"],
)
a = p.parse_args()
lock = (ROOT / "benchmarks/.queue.lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
state = {"pid": os.getpid(), "status": "running", "epochs": a.epochs, "models": a.models, "runs": []}
status = ROOT / "reports/benchmark_queue_status.json"


def save():
    temp = status.with_suffix(".tmp")
    temp.write_text(json.dumps(state, indent=2))
    temp.replace(status)


save()
try:
    for name in a.models:
        out = ROOT / "outputs/benchmarks" / f"{name}_r50_1280_{a.epochs}ep"
        ck = out / "checkpoint.pth"
        report = out / "run_report.json"
        if a.resume and report.exists():
            old = json.loads(report.read_text())
            if old.get("status") == "success" and old.get("last_epoch", 0) >= a.epochs:
                state["runs"].append({"model": name, "status": "already_complete", "output": str(out)})
                save()
                continue
        cmd = [str(ROOT / "benchmarks/run.sh"), name, "--epochs", str(a.epochs), "--output", str(out)]
        if a.resume and ck.exists():
            cmd += ["--resume", str(ck)]
        log = ROOT / "logs" / f"{name}_r50_1280_{a.epochs}ep.log"
        with log.open("a") as f:
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT)
            state["current"] = {"model": name, "pid": proc.pid, "output": str(out), "log": str(log)}
            save()
            code = proc.wait()
        state["runs"].append({"model": name, "returncode": code, "output": str(out), "log": str(log)})
        save()
        if code:
            raise RuntimeError(f"{name} failed, see {log}")
    state["status"] = "success"
except BaseException as e:
    state["status"] = "failed"
    state["error"] = repr(e)
    raise
finally:
    state["finished_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    save()
