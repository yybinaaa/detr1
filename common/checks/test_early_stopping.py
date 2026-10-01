#!/usr/bin/env python
"""CPU-only checks of early stopping and pending-epoch replay (no torch or GPU needed).

python3 common/checks/test_early_stopping.py
"""

import ast
import copy
import json
import sys
import tempfile
from pathlib import Path

COMMON = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COMMON))

from early_stopping import metric_early_stopping_state as state  # noqa: E402
from project_paths import REPORTS_ROOT  # noqa: E402

checks = []


def check(name, condition):
    assert condition, name
    checks.append(name)


def rows(values, start=1):
    return [{"epoch": i, "coco_metrics": [v]} for i, v in enumerate(values, start)]


def load_functions(source, names, namespace):
    """Execute only the named top-level functions of a module (avoids importing torch)."""
    tree = ast.parse(source.read_text())
    body = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name in names]
    exec(compile(ast.Module(body=body, type_ignores=[]), str(source), "exec"), namespace)
    return namespace


def test_counter():
    flat = rows([0.5] * 21)
    check("19 stalls continue", not state(flat[:20])["should_stop"])
    check("20 stalls stop", state(flat)["should_stop"] and state(flat)["epochs_without_improvement"] == 20)
    check("ties do not reset", state(flat)["best_epoch"] == 1)
    improved = rows([0.5] * 20 + [0.6] + [0.6] * 19)
    check(
        "improvement resets counter",
        state(improved)["best_epoch"] == 21 and not state(improved)["should_stop"],
    )
    check("20 after new best stop", state(improved + rows([0.6], 41))["should_stop"])
    check("disabled option", not state(rows([0.5] * 100), 0)["should_stop"])
    seed = json.loads(json.dumps(state(flat[:18])))
    check("full-history resume counts once", state(flat, 20, seed) == state(flat))
    check("counter-only resume", state(flat[18:], 20, seed) == state(flat))
    for name, bad in [("nonfinite", rows([float("nan")])), ("duplicate", [flat[0], flat[0]])]:
        try:
            state(bad)
        except ValueError:
            checks.append("reject " + name)
        else:
            raise AssertionError(name)


def test_finalize_epoch():
    with tempfile.TemporaryDirectory(prefix="early_stop_test_") as tmp:
        out = Path(tmp)
        history = rows([0.5] * 20)
        (out / "metrics.jsonl").write_text("".join(json.dumps(x) + "\n" for x in history))
        (out / "best.pth").write_text("best-preserved")
        (out / "training_pending.pth").write_text("pending")

        writes = []

        def save(obj, path):
            writes.append((path.name, copy.deepcopy(obj)))

        ns = {
            "evaluate": lambda *args: ([0.5] * 12, 349),
            "json": json,
            "rng_state": lambda: {"rng_python": 0, "rng_numpy": 0, "rng_torch": 0, "rng_cuda": []},
            "atomic_save": save,
            "metric_early_stopping_state": state,
        }
        load_functions(COMMON / "validation.py", {"finalize_epoch", "read_metric_rows"}, ns)
        finalize_epoch = ns["finalize_epoch"]

        ck = {
            "epoch": 20,
            "config": {"early_stop_patience": 20},
            "training_stats": {"train_images": 1860},
            "early_stopping": state(history),
        }
        cli = type("CLI", (), {"model": "detr", "max_val_images": 0, "early_stop_patience": 20})()
        finalize_epoch(ck, cli, None, None, None, None, out, 0.5)
        check(
            "checkpoint carries stop counter",
            ck["early_stopping"]["should_stop"] and ck["early_stopping"]["epochs_without_improvement"] == 20,
        )
        check(
            "best preserved",
            (out / "best.pth").read_text() == "best-preserved"
            and not any(p == "best.pth" for p, _ in writes),
        )
        check("pending removed", not (out / "training_pending.pth").exists())
        finalize_epoch(ck, cli, None, None, None, None, out, 0.5)
        check(
            "pending replay idempotent",
            len((out / "metrics.jsonl").read_text().splitlines()) == 21
            and ck["early_stopping"]["epochs_without_improvement"] == 20,
        )


def main():
    test_counter()
    test_finalize_epoch()
    for name in ["train.py", "validation.py", "run_queue.py", "early_stopping.py"]:
        ast.parse((COMMON / name).read_text())
    report = {"status": "success", "checks": checks, "count": len(checks), "gpu_used": False}
    if REPORTS_ROOT.is_dir():
        target = REPORTS_ROOT / "checks/cpu_early_stopping.json"
        target.parent.mkdir(exist_ok=True)
        target.write_text(json.dumps(report, indent=2))
    print("CPU_EARLY_STOP_TESTS", report)


if __name__ == "__main__":
    main()
