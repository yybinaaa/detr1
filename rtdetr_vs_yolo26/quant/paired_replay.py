"""Replay the same FP32 input tensor through verified #151 backends on selected images.

The observable graph outputs are final top-300 labels, boxes (1280-canvas xyxy)
and scores. They do not contain encoder query indices, pre-sigmoid logits or
layer activations, and an implicit-INT8 engine is not a portable Q/DQ graph.
"""
import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import pipeline
from quant.evaluate_backend import OnnxRuntimeBackend, TensorRTBackend
from quant.fp32_verification import require_verified_engine, require_verified_fp32
from quant.ptq_trial import reserve_output, verify_archived_receipts

SCORE_ATOL = 1e-5
BOX_ATOL_PX = 1e-3


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def select_images(probe, val, annotation_sha):
    if probe["annotations_sha256"] != annotation_sha or probe["preprocess"] != "default":
        raise ValueError("Probe annotations or preprocessing do not match default #151 evaluation")
    selected = probe["image_ids"]
    if not selected or len(set(selected)) != len(selected) or not all(type(i) is int for i in selected):
        raise ValueError("Probe image IDs must be a non-empty list of unique integers")
    if [row["image_id"] for row in probe["images"]] != selected:
        raise ValueError("Probe image rows and image_ids differ")
    images = {im["id"]: im for im in val["images"]}
    for row in probe["images"]:
        src = images.get(row["image_id"])
        if src is None or row["file_name"] != src["file_name"]:
            raise ValueError(f"Probe image is missing or has a different filename: {row}")
    return [images[i] for i in selected]


def compare(replay, stored):
    """Compare native ranked COCO lists without rematching, resorting or relative tolerance."""
    outcome = {"passed": len(replay) == len(stored), "count": len(replay), "stored_count": len(stored),
               "first_mismatch_index": None, "max_score_abs_diff": 0., "max_bbox_abs_diff_px": 0.}
    for i, (a, b) in enumerate(zip(replay, stored)):
        scores = np.array([a["score"], b["score"]], dtype=np.float64)
        boxes = np.array([a["bbox"], b["bbox"]], dtype=np.float64)
        if boxes.shape != (2, 4) or not np.isfinite(scores).all() or not np.isfinite(boxes).all():
            raise ValueError("Non-finite score or malformed bbox in a COCO detection")
        ds, db = abs(float(scores[0] - scores[1])), float(np.max(np.abs(boxes[0] - boxes[1])))
        outcome["max_score_abs_diff"] = max(outcome["max_score_abs_diff"], ds)
        outcome["max_bbox_abs_diff_px"] = max(outcome["max_bbox_abs_diff_px"], db)
        if (a["image_id"] != b["image_id"] or a["category_id"] != b["category_id"]
                or ds > SCORE_ATOL or db > BOX_ATOL_PX):
            outcome["passed"] = False
            if outcome["first_mismatch_index"] is None:
                outcome["first_mismatch_index"] = i
    if len(replay) != len(stored) and outcome["first_mismatch_index"] is None:
        outcome["first_mismatch_index"] = min(len(replay), len(stored))
    return outcome


def bind_backends(run, probe, export, include_ort, all_ids, device):
    backend_map, stored, records = {}, {}, {}
    for precision in ["fp16", "int8"] + (["fp32"] if include_ort else []):
        is_ort = precision == "fp32"
        backend = "onnxruntime" if is_ort else "tensorrt"
        engine = Path(export["onnx"]) if is_ort else run / f"quant/{precision}.engine"
        engine_sha = common.sha256(engine)
        if not is_ort:
            require_verified_engine(run, precision)
            if engine_sha != probe["engine_sha256"][precision]:
                raise ValueError(f"Probe {precision} engine SHA256 differs from replay engine")
        pred_path = run / f"quant/{backend}_{precision}_predictions.json"
        pred_sha = common.sha256(pred_path)
        if not is_ort and pred_sha != probe["predictions_sha256"][precision]:
            raise ValueError(f"Stored {precision} predictions changed since the probe was selected")
        pred = read(pred_path)
        if (pred["backend"] != backend or pred["precision"] != precision or pred["preprocess"] != "default"
                or pred["engine_sha256"] != engine_sha or pred["ids"] != all_ids):
            raise ValueError(f"Stored {backend}/{precision} predictions do not match the engine or validation IDs")
        ref = defaultdict(list)
        selected = set(probe["image_ids"])
        for row in pred["results"]:
            if row["image_id"] in selected:
                ref[row["image_id"]].append(row)
        stored[precision] = ref
        records[precision] = {"backend": backend, "precision": precision, "engine_path": str(engine),
                              "engine_sha256": engine_sha, "predictions_sha256": pred_sha}
        backend_map[precision] = (OnnxRuntimeBackend if is_ort else TensorRTBackend)(engine, device)
    return backend_map, stored, records


def replay_image(image, backends, stored, destination):
    image_id = image["id"]
    image_root = (common.DATA_ROOT / "images/val").resolve()
    path = (image_root / image["file_name"]).resolve()
    if not path.is_relative_to(image_root):
        raise ValueError(f"Image {image_id} is outside validation root")
    raw = path.read_bytes()
    x, transform, (w, h) = pipeline.transform_rtdetr(pipeline.decode_rtdetr(raw))
    if (w, h) != (image["width"], image["height"]):
        raise ValueError(f"Decoded image dimensions differ from validation annotation for {image_id}")
    input_sha = hashlib.sha256(x).hexdigest()
    row = {"image_id": image_id, "file_name": image["file_name"], "original_wh": [w, h],
           "source_image_sha256": hashlib.sha256(raw).hexdigest(), "input_sha256": input_sha,
           "input_shape": list(x.shape), "input_dtype": str(x.dtype), "transform": transform, "checks": {}}
    arrays = {}
    for name, backend in backends.items():
        outputs = backend(x)
        if hashlib.sha256(x).hexdigest() != input_sha:
            raise ValueError(f"{name} modified input tensor for image {image_id}")
        for key, shape in (("labels", (1, 300)), ("boxes", (1, 300, 4)), ("scores", (1, 300))):
            a = outputs[key]
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError(f"Unexpected {name} output {key} for image {image_id}")
            arrays[f"{name}_{key}"] = a.copy()
        dets = pipeline.postprocess("rtdetr", outputs, transform, w, h, image_id)
        row["checks"][name] = compare(dets, stored[name].get(image_id, []))
    path = destination / f"image_{image_id}.npz"
    np.savez_compressed(path, **arrays)
    row.update(raw_outputs=path.name, raw_outputs_sha256=common.sha256(path))
    return row


def execute(run, probe_path, output, include_ort=False):
    run, output = run.resolve(), output.resolve()
    reserve_output(run, output)
    try:
        common.save_json(output / "status.json", {"state": "running"})
        export = read(run / "quant/export.json")
        if export["family"] != "rtdetr" or export["weights_selection"] != "best":
            raise ValueError("Expected an RT-DETR best export")
        references = verify_archived_receipts(run / "quant", export["experiment"], export["seed"])
        gate = require_verified_fp32(run, export["onnx"])
        if (export["onnx_sha256"] != gate["bindings"]["onnx"]["sha256"]
                or common.sha256(run / "quant/export.json") != gate["bindings"]["export"]["sha256"]):
            raise ValueError("Current export differs from verified ONNX")
        val_path = common.annotation_path("val")
        annotation_sha = common.sha256(val_path)
        probe, val = read(probe_path), read(val_path)
        images = select_images(probe, val, annotation_sha)
        backends, stored, bindings = bind_backends(run, probe, export, include_ort,
                                                 sorted(im["id"] for im in val["images"]), "cuda:0")
        rows = [replay_image(image, backends, stored, output) for image in images]
        passed = all(check["passed"] for row in rows for check in row["checks"].values())
        common.save_json(output / "replay.json", {
            "passed": passed, "experiment": export["experiment"], "seed": export["seed"],
            "archive_reference": references, "probe_sha256": common.sha256(probe_path),
            "annotations_sha256": annotation_sha,
            "onnx_sha256": export["onnx_sha256"], "checkpoint_sha256": export["checkpoint_sha256"],
            "export_sha256": common.sha256(run / "quant/export.json"),
            "preprocess": "default", "backends": bindings, "score_atol": SCORE_ATOL,
            "bbox_atol_original_px": BOX_ATOL_PX, "comparison": "ordered postprocessed COCO detections",
            "export_boundary": "post-decoder final top-300 labels, xyxy canvas boxes and scores; no intermediate logits, encoder queries or Q/DQ tensors",
            "images": rows})
        if not passed:
            raise ValueError("Replayed outputs disagree with their historical COCO detections; see replay.json")
        common.save_json(output / "status.json", {"state": "complete"})
    except (KeyboardInterrupt, Exception, SystemExit) as error:
        common.save_json(output / "status.json", {"state": "failed", "error": str(error)})
        raise
    print("PAIRED_REPLAY_DONE", output / "replay.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True, help="probe_images.json from ptq-errors")
    parser.add_argument("--output", type=Path, required=True, help="New directory outside historical runs")
    parser.add_argument("--include-ort", action="store_true", help="Also replay the verified ONNX FP32 export on ORT CUDA")
    args = parser.parse_args()
    execute(args.run, args.probe, args.output, args.include_ort)
