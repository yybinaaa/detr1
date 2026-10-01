#!/usr/bin/env python
import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path

import psutil

parser = argparse.ArgumentParser()
parser.add_argument("--pid", type=int, required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()
active = True


def stop(*_):
    global active
    active = False


signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
parent = psutil.Process(args.pid)
parent_exe = parent.exe()
rows = []
worker_cpu = {}
while active:
    try:
        if not parent.is_running():
            break
        procs = [parent] + [p for p in parent.children(recursive=True) if p.pid != os.getpid()]
        rss = 0
        workers = 0
        for p in procs:
            try:
                rss += p.memory_info().rss
                if p.pid != parent.pid and p.ppid() == parent.pid and p.exe() == parent_exe:
                    workers += 1
                    t = p.cpu_times()
                    worker_cpu[str(p.pid)] = max(worker_cpu.get(str(p.pid), 0), t.user + t.system)
            except psutil.Error:
                pass
        row = {"time": time.time(), "rss_mb": rss / 2**20, "data_workers": workers}
        q = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,utilization.gpu,utilization.memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if q.returncode == 0:
            values = [float(v.strip()) for v in q.stdout.splitlines()[0].split(",")]
            row.update(gpu_used_mb=values[0], gpu_util_percent=values[1], memory_util_percent=values[2])
        rows.append(row)
        time.sleep(2)
    except psutil.NoSuchProcess:
        break
    except Exception as e:
        rows.append({"time": time.time(), "monitor_error": str(e)})
report = {
    "samples": rows,
    "max_gpu_used_mb": max((r.get("gpu_used_mb", 0) for r in rows), default=0),
    "max_gpu_util_percent": max((r.get("gpu_util_percent", 0) for r in rows), default=0),
    "max_data_workers": max((r.get("data_workers", 0) for r in rows), default=0),
    "max_process_tree_rss_mb": max((r.get("rss_mb", 0) for r in rows), default=0),
    "worker_cpu_seconds": worker_cpu,
    "total_worker_cpu_seconds": sum(worker_cpu.values()),
}
Path(args.output).write_text(json.dumps(report, indent=2))
