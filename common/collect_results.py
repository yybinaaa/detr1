#!/usr/bin/env python
"""Copy the small log and result files of one training run into its version folder.

Raw outputs (checkpoints, predictions) stay on the server; this copies only text
files worth keeping in Git:

    python3 common/collect_results.py detr                # models/detr/v1_base
    python3 common/collect_results.py detr --version v2_xxx
    python3 common/collect_results.py yolo
    python3 common/collect_results.py --all

Only the Python standard library is needed.
"""

import argparse
import shutil
from pathlib import Path

from project_paths import BASE_VERSION, DETR_MODELS, LOGS_ROOT, REPORTS_ROOT, default_output, version_dir

DETR_RESULT_FILES = [
    "config.json",
    "run_report.json",
    "metrics.jsonl",
    "upstream_args.json",
    "validation_metrics.json",
]
YOLO_RESULT_FILES = [
    "args.yaml",
    "results.csv",
    "run_report.json",
    "unified_coco_metrics.json",
    "epoch_resources.jsonl",
]


def copy_if_exists(source: Path, target_dir: Path, copied: list, missing: list):
    if source.is_file():
        target_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target_dir / source.name)
        copied.append(source)
    else:
        missing.append(source)


def collect(model: str, version: str):
    if model == "yolo":
        version = BASE_VERSION
    folder = version_dir(model, version)
    out = default_output(model, version)
    suffix = "" if version == BASE_VERSION else f"_{version}"
    copied, missing = [], []

    result_files = YOLO_RESULT_FILES if model == "yolo" else DETR_RESULT_FILES
    for name in result_files:
        copy_if_exists(out / name, folder / "results", copied, missing)
    performance = REPORTS_ROOT / "performance"
    copy_if_exists(performance / f"{model}.json", folder / "results/performance", copied, missing)
    for precision in ["fp32", "autocast_fp16"]:
        copy_if_exists(performance / f"{model}.{precision}.log", folder / "logs", copied, missing)

    for kind in ["1280_120ep", "performance"]:
        copy_if_exists(LOGS_ROOT / f"weld_only_{model}{suffix}_{kind}.log", folder / "logs", copied, missing)

    print(f"[{model}/{version}] copied {len(copied)} files into {folder}")
    for path in missing:
        print("  missing:", path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", nargs="?", choices=DETR_MODELS + ["yolo"])
    p.add_argument("--version", default=BASE_VERSION)
    p.add_argument("--all", action="store_true", help="all seven models, version v1_base")
    a = p.parse_args()
    if a.all:
        for model in DETR_MODELS + ["yolo"]:
            collect(model, BASE_VERSION)
    elif a.model:
        collect(a.model, a.version)
    else:
        p.error("give a model or --all")


if __name__ == "__main__":
    main()
