#!/usr/bin/env python
from pathlib import Path
import time, subprocess, sys

r = Path(__file__).resolve().parents[1]
deadline = time.monotonic() + 3600
while time.monotonic() < deadline:
    log = (r / "logs/setup_environment.log").read_text()
    if "SETUP_SUCCESS" in log:
        break
    time.sleep(5)
else:
    raise TimeoutError("Environment setup did not finish")
print("RUNNING_PREFLIGHT", flush=True)
with (r / "logs/preflight.log").open("w") as f:
    subprocess.run(
        [str(r / ".venv/bin/python"), "-u", str(r / "scripts/preflight.py")],
        stdout=f,
        stderr=subprocess.STDOUT,
        check=True,
    )
print("PREFLIGHT_PASSED", flush=True)
while time.monotonic() < deadline:
    if (r / "weights/rtdetr_r50vd_coco.pth").exists():
        break
    time.sleep(5)
else:
    raise TimeoutError("Checkpoint download did not finish")
print("STARTING_FULL_EPOCH_SMOKE", flush=True)
with (r / "logs/smoke_train.log").open("w") as f:
    child = subprocess.Popen(
        [str(r / "smoke_test.sh")], stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL
    )
    (r / "logs/smoke_train.pid").write_text(str(child.pid))
    code = child.wait()
(r / "logs/smoke_exit_code.txt").write_text(str(code))
print("SMOKE_EXIT", code, flush=True)
sys.exit(code)
