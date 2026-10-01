#!/usr/bin/env python
"""Train the seven models one after another on one GPU, then profile each best checkpoint.

Started in the background by scripts/start_queue.sh. Status is written to
<server>/reports/weld_only/queue_status.json, logs to <server>/logs/.
With --resume, finished models are skipped and existing performance reports
for the same best checkpoint are reused.
"""

import argparse
import datetime
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import traceback

from project_paths import (
    BASE_VERSION,
    COMMON_DIR,
    DATA_ROOT,
    LOGS_ROOT,
    REPO_ROOT,
    REPORTS_ROOT,
    SERVER_ROOT,
    default_output,
    version_dir,
)

ALL_MODELS = ["yolo", "rtdetr", "detr", "deformable_detr", "dab_detr", "dn_detr", "dino"]
CLASSES = ["overlap", "porosity", "slag", "spatter", "undercut", "weld"]
MAX_EPOCHS = 120
SCRIPTS = REPO_ROOT / "scripts"


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


class Queue:
    def __init__(self, models, resume, version):
        self.models = models
        self.resume = resume
        self.version = version
        self.status_path = REPORTS_ROOT / "queue_status.json"
        self.active = None
        self.state = {
            "pid": os.getpid(),
            "status": "running",
            "dataset": str(DATA_ROOT),
            "classes": CLASSES,
            "epochs": MAX_EPOCHS,
            "models": models,
            "version": version,
            "runs": [],
            "started_at": utc_now(),
            "max_epochs": MAX_EPOCHS,
            "early_stopping": {
                "metric": "validation_COCO_mAP50_95",
                "patience": 20,
                "min_delta": 0.0,
                "scope": "running_and_pending_DETR_models",
                "after_stop": "profile_best_checkpoint_then_next_model",
            },
        }

    def save(self):
        tmp = self.status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2))
        tmp.replace(self.status_path)

    def execute(self, command, log, stage, name):
        with log.open("a") as f:
            self.active = subprocess.Popen(
                command,
                cwd=SERVER_ROOT,
                stdin=subprocess.DEVNULL,
                stdout=f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            self.state["current"] = {
                "model": name,
                "stage": stage,
                "pid": self.active.pid,
                "log": str(log),
                "command": command,
            }
            self.save()
            code = self.active.wait()
            self.active = None
            return code

    def stop_active(self):
        if self.active and self.active.poll() is None:
            os.killpg(self.active.pid, signal.SIGTERM)
            try:
                self.active.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(self.active.pid, signal.SIGKILL)
                self.active.wait()

    # ----------------------------------------------------------------------- per model

    def version_of(self, name):
        return BASE_VERSION if name == "yolo" else self.version

    def log_name(self, name, kind):
        version = self.version_of(name)
        suffix = "" if version == BASE_VERSION else f"_{version}"
        return LOGS_ROOT / f"weld_only_{name}{suffix}_{kind}.log"

    def is_complete(self, report):
        if not self.resume or report.get("status") not in {"success", "completed"}:
            return False
        epochs = int(report.get("last_epoch") or report.get("epochs_completed") or 0)
        return (
            report.get("training_completed", False)
            or report.get("early_stopped", False)
            or epochs >= MAX_EPOCHS
        )

    def train(self, name, out, complete):
        log = self.log_name(name, "1280_120ep")
        if name == "yolo":
            command = ["bash", str(SCRIPTS / "yolo_run.sh")]
        else:
            command = ["bash", str(SCRIPTS / "train.sh"), name, "--version", self.version]
        command += ["--output", str(out)]
        if self.resume and not complete:
            if name == "yolo":
                checkpoints = [out / "weights/last.pt"]
            else:
                checkpoints = [out / "training_pending.pth", out / "checkpoint.pth"]
            ck = next((x for x in checkpoints if x.exists()), None)
            if ck:
                command += ["--resume", str(ck)]

        if complete:
            print("SKIP_COMPLETED", name, flush=True)
            return
        print("TRAIN_START", name, flush=True)
        code = self.execute(command, log, "training", name)
        if code:
            raise RuntimeError(f"{name} training failed with exit {code}: {log}")

    def profile_is_reusable(self, best, profile_report):
        previous = json.loads(profile_report.read_text()) if profile_report.exists() else {}
        if not (self.resume and previous.get("status") == "success"):
            return False
        best_sha = hashlib.sha256(best.read_bytes()).hexdigest()
        precisions = previous.get("precisions", [])
        return len(precisions) == 2 and all(
            x.get("status") == "success" and x.get("model_metadata", {}).get("checkpoint_sha256") == best_sha
            for x in precisions
        )

    def profile(self, name, best, run):
        profile_log = self.log_name(name, "performance")
        command = ["bash", str(SCRIPTS / "profile_run.sh"), name, "--checkpoint", str(best)]
        if name != "yolo":
            command += ["--version", self.version]
        if name == "rtdetr":
            command += ["--config", str(version_dir("rtdetr", self.version) / "rtdetr_native.yml")]

        if self.profile_is_reusable(best, REPORTS_ROOT / "performance" / f"{name}.json"):
            print("SKIP_PROFILE_EXISTING", name, flush=True)
            code = 0
            run["performance_reused"] = True
        else:
            code = self.execute(command, profile_log, "performance", name)
        if code:
            print("PROFILE_RETRY", name, flush=True)
            code = self.execute(command, profile_log, "performance_retry", name)
        run["performance_status"] = "success" if code == 0 else "failed"
        run["performance_log"] = str(profile_log)
        self.save()
        return code

    def run_model(self, name):
        out = default_output(name, self.version_of(name))
        out.mkdir(parents=True, exist_ok=True)
        report_path = out / "run_report.json"
        old = json.loads(report_path.read_text()) if report_path.exists() else {}
        complete = self.is_complete(old)

        self.train(name, out, complete)

        finished = json.loads(report_path.read_text())
        if finished.get("early_stopped"):
            training_status = "early_stopped"
        else:
            training_status = "already_complete" if complete else "success"
        run = {
            "model": name,
            "output": str(out),
            "training_status": training_status,
            "last_epoch": finished.get("last_epoch"),
            "best_epoch": finished.get("best_epoch"),
            "best_ap": finished.get("best_ap"),
            "early_stopped": finished.get("early_stopped", False),
        }
        self.state["runs"].append(run)
        self.save()

        best = out / "weights/best.pt" if name == "yolo" else out / "best.pth"
        assert best.is_file(), best
        code = self.profile(name, best, run)

        summary_code = subprocess.call(
            [sys.executable, str(COMMON_DIR / "perf_training_summary.py")], cwd=SERVER_ROOT
        )
        run["summary_exit_code"] = summary_code
        self.save()
        if code:
            print("PROFILE_FAILED", name, "continuing training; failure retained", flush=True)


def check_dataset():
    manifest = json.loads((DATA_ROOT / "dataset_manifest.json").read_text())
    assert manifest["num_classes"] == 6
    assert manifest["splits"]["train"]["images"] == 1865 and manifest["splits"]["val"]["images"] == 349
    assert manifest["exact_train_val_duplicate_images_after_filter"] == 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--models", nargs="+", choices=ALL_MODELS, default=ALL_MODELS)
    p.add_argument(
        "--version", default=BASE_VERSION, help="DETR model version folder (YOLO always uses its own)"
    )
    a = p.parse_args()

    REPORTS_ROOT.mkdir(exist_ok=True)
    lock = (REPORTS_ROOT / ".queue.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    queue = Queue(a.models, a.resume, a.version)

    def stop(signum, frame):
        raise KeyboardInterrupt("Training queue stopped by signal")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    queue.save()
    try:
        check_dataset()
        for name in a.models:
            queue.run_model(name)
        all_profiled = all(x["performance_status"] == "success" for x in queue.state["runs"])
        queue.state["status"] = "success" if all_profiled else "training_complete_with_profile_failures"
    except BaseException as error:
        queue.state.update(
            status="stopped" if isinstance(error, KeyboardInterrupt) else "failed",
            error=repr(error),
            traceback=traceback.format_exc(),
        )
        raise
    finally:
        queue.stop_active()
        queue.state["finished_at"] = utc_now()
        queue.save()


if __name__ == "__main__":
    main()
