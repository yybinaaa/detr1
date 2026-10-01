#!/usr/bin/env python
"""YOLO best checkpoint evaluation with the shared six-class COCO evaluator."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).resolve().parent  # models/yolo26n/<version>/code

REPO_ROOT = HERE.parents[3]
sys.path.append(str(REPO_ROOT / "common"))
from project_paths import COMMON_DIR, DATA_ROOT, DETR_PYTHON, SERVER_ROOT  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    annotation = DATA_ROOT / "annotations/instances_val.json"
    dataset = json.loads(annotation.read_text())
    expected = ["overlap", "porosity", "slag", "spatter", "undercut", "weld"]
    assert [x["name"] for x in dataset["categories"]] == expected
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    images = sorted(dataset["images"], key=lambda x: x["id"])
    paths = [str(DATA_ROOT / "images/val" / x["file_name"]) for x in images]
    by_name = {x["file_name"]: x["id"] for x in images}
    assert len(by_name) == len(images) and all(Path(x).is_file() for x in paths)
    if args.prepare_only:
        print("COCO_PREPARED", len(paths), "images", len(dataset["categories"]), "categories")
        return
    model = YOLO(args.checkpoint)
    assert list(model.names.values()) == expected, model.names
    predicted, seen = [], []
    start = time.time()
    results = model.predict(
        source=str(DATA_ROOT / "images/val"),
        stream=True,
        batch=1,
        imgsz=1280,
        rect=False,
        half=False,
        device=args.device,
        conf=0.001,
        max_det=300,
        verbose=False,
        save=False,
    )
    for result in results:
        image_id = by_name[Path(result.path).name]
        seen.append(image_id)
        if len(seen) % 50 == 0:
            print("COCO_INFERENCE", len(seen), len(images), flush=True)
        if result.boxes is not None:
            coordinates = result.boxes.xyxy.cpu().tolist()
            classes = result.boxes.cls.cpu().tolist()
            scores = result.boxes.conf.cpu().tolist()
            for (x1, y1, x2, y2), cls, score in zip(coordinates, classes, scores):
                predicted.append(
                    {
                        "image_id": image_id,
                        "category_id": int(cls),
                        "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                        "score": float(score),
                    }
                )
    assert sorted(seen) == sorted(x["id"] for x in images), "Incomplete validation inference"
    prediction_file = output.with_name(output.stem + "_predictions.json")
    prediction_file.write_text(json.dumps({"ids": seen, "results": predicted}))
    result_file = output.with_name(output.stem + "_evaluator.json")
    attempts = []
    child_env = dict(os.environ)
    child_env["CUDA_VISIBLE_DEVICES"] = ""
    child_env.pop("PYTHONPATH", None)
    child_env["LD_LIBRARY_PATH"] = str(SERVER_ROOT / ".venv/lib/python3.11/site-packages/torch/lib")
    for attempt in range(1, 4):
        log = output.with_name(output.stem + f"_evaluate_attempt{attempt}.log")
        with log.open("w") as handle:
            run = subprocess.run(
                [
                    str(DETR_PYTHON),
                    str(COMMON_DIR / "evaluate_coco_cpu.py"),
                    "--input",
                    str(prediction_file),
                    "--output",
                    str(result_file),
                ],
                env=child_env,
                stdout=handle,
                stderr=subprocess.STDOUT,
            )
        attempts.append({"attempt": attempt, "returncode": run.returncode, "log": str(log)})
        if run.returncode == 0 and result_file.exists():
            evaluated = json.loads(result_file.read_text())
            assert evaluated["images"] == len(images)
            report = {
                "model": "yolo26n",
                "checkpoint": args.checkpoint,
                "checkpoint_sha256": hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
                "annotation_sha256": hashlib.sha256(annotation.read_bytes()).hexdigest(),
                "images": len(images),
                "categories": expected,
                "metrics": evaluated["metrics"],
                "map50_95": evaluated["metrics"][0],
                "map50": evaluated["metrics"][1],
                "metric_definition": "shared StableCOCOeval, maxDets100 summary AP, all six classes",
                "inference_settings": {
                    "size": 1280,
                    "batch": 1,
                    "rect": False,
                    "precision": "FP32",
                    "conf": 0.001,
                    "max_det": 300,
                },
                "predictions": str(prediction_file),
                "evaluation_attempts": attempts,
                "elapsed_seconds": time.time() - start,
            }
            temporary = output.with_suffix(".tmp")
            temporary.write_text(json.dumps(report, indent=2))
            os.replace(temporary, output)
            print(
                "UNIFIED_COCO",
                json.dumps({k: report[k] for k in ["images", "map50_95", "map50"]}),
                flush=True,
            )
            return
    raise RuntimeError(f"COCO evaluation failed after three independent attempts: {attempts}")


if __name__ == "__main__":
    main()
