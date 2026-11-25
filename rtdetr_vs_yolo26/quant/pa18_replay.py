"""Save three real PA18 evaluation inputs, then replay them in a new ORT process."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import pipeline
from quant.evaluate_backend import OnnxRuntimeBackend
from quant.paired_replay import BOX_ATOL_PX, SCORE_ATOL, compare


PROBE_IDS = (255, 253, 247)


def runtime(backend):
    return {"version": backend.ort.__version__, "device": backend.device,
            "providers": backend.session.get_providers(),
            "provider_options": backend.session.get_provider_options()}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_graph_outputs(outputs):
    for name, shape in (("labels", (1, 300)), ("boxes", (1, 300, 4)), ("scores", (1, 300))):
        values = outputs[name]
        if values.shape != shape or not np.isfinite(values).all():
            raise ValueError(f"Invalid RT-DETR probe output: {name}")


class ProbeCapture:
    def __init__(self, qdir, export, backend, images):
        if not set(PROBE_IDS).issubset(im["id"] for im in images):
            raise ValueError("PA18 verification requires all three registered probe IDs")
        onnx = Path(export["onnx"]).resolve()
        if common.sha256(onnx) != export["onnx_sha256"]:
            raise ValueError("PA18 probe capture ONNX does not match the export")
        number = 1
        while True:
            suffix = "" if number == 1 else f"_{number:03d}"
            self.path = qdir / ("pa18_ort_probes" + suffix)
            try:
                self.path.mkdir()
                break
            except FileExistsError:
                number += 1
        self.manifest = {"state": "capturing", "experiment": export["experiment"], "seed": export["seed"],
                         "checkpoint_sha256": export["checkpoint_sha256"], "onnx": str(onnx),
                         "onnx_sha256": export["onnx_sha256"], "preprocess": pipeline.DEFAULT_VARIANT,
                         "runtime": runtime(backend), "validation_ids": [im["id"] for im in images],
                         "probe_ids": list(PROBE_IDS), "images": {}}
        common.save_json(self.path / "manifest.json", self.manifest)
        print("PA18_ORT_CAPTURE", self.path, flush=True)

    def save(self, iid, x, meta, size, outputs, detections):
        check_graph_outputs(outputs)
        arrays = self.path / f"{iid}_input_outputs.npz"
        ordered = self.path / f"{iid}_predictions.json"
        np.savez_compressed(arrays, input=x, **outputs)
        common.save_json(ordered, detections)
        self.manifest["images"][str(iid)] = {
            "shape": list(x.shape), "dtype": str(x.dtype), "transform": meta, "original_wh": list(size),
            "input_sha256": hashlib.sha256(x.tobytes()).hexdigest(), "arrays_sha256": common.sha256(arrays),
            "ordered_predictions_sha256": common.sha256(ordered)}
        common.save_json(self.path / "manifest.json", self.manifest)

    def finish(self):
        if set(self.manifest["images"]) != {str(i) for i in PROBE_IDS}:
            raise ValueError("Incomplete PA18 probe capture")
        self.manifest["state"] = "captured"
        common.save_json(self.path / "manifest.json", self.manifest)


def replay(capture, output, backend_factory=OnnxRuntimeBackend, *, raw_output=None):
    if raw_output is not None:
        if raw_output.resolve().is_relative_to(capture.resolve()):
            raise ValueError("Raw replay outputs must go outside the historical capture")
        raw_output.mkdir(exist_ok=False)
    # Create the receipt exclusively. A failed or interrupted attempt remains available.
    with output.open("x", encoding="utf-8") as handle:
        json.dump({"status": "running"}, handle)
    report = {"status": "running", "capture": str(capture), "score_atol": SCORE_ATOL,
              "bbox_atol_original_px": BOX_ATOL_PX, "comparisons": {}}
    try:
        manifest = read(capture / "manifest.json")
        report["manifest_sha256"] = common.sha256(capture / "manifest.json")
        if raw_output is not None:
            report["pid"] = os.getpid()
        if manifest["state"] != "captured" or manifest["probe_ids"] != list(PROBE_IDS):
            raise ValueError("Incomplete or unexpected PA18 probe manifest")
        onnx = Path(manifest["onnx"])
        if common.sha256(onnx) != manifest["onnx_sha256"]:
            raise ValueError("Captured ONNX has changed")
        backend = backend_factory(onnx, manifest["runtime"]["device"])
        report["runtime"] = runtime(backend)
        if report["runtime"] != manifest["runtime"]:
            raise ValueError("ORT runtime/provider settings differ from capture")
        for iid in PROBE_IDS:
            row = manifest["images"][str(iid)]
            arrays = capture / f"{iid}_input_outputs.npz"
            ordered = capture / f"{iid}_predictions.json"
            if common.sha256(arrays) != row["arrays_sha256"] or common.sha256(ordered) != row["ordered_predictions_sha256"]:
                raise ValueError(f"Archived input/output or ordered detections changed for image {iid}")
            with np.load(arrays, allow_pickle=False) as source:
                x = source["input"]
                if (list(x.shape) != row["shape"] or str(x.dtype) != row["dtype"]
                        or hashlib.sha256(x.tobytes()).hexdigest() != row["input_sha256"]):
                    raise ValueError(f"Input tensor identity mismatch for image {iid}")
                outputs = backend(x)
                if raw_output is not None and hashlib.sha256(x.tobytes()).hexdigest() != row["input_sha256"]:
                    raise ValueError(f"ORT mutated input tensor for image {iid}")
                check_graph_outputs(outputs)
                raw_equal = {k: np.array_equal(outputs[k], source[k]) for k in ("labels", "boxes", "scores")}
            dets = pipeline.postprocess("rtdetr", outputs, row["transform"], *row["original_wh"], iid)
            report["comparisons"][str(iid)] = {**compare(dets, read(ordered)), "raw_equal": raw_equal}
            if raw_output is not None:
                raw_file = raw_output / f"{iid}.npz"
                np.savez_compressed(raw_file, **{k: outputs[k] for k in ("labels", "boxes", "scores")})
                report["comparisons"][str(iid)]["raw_sha256"] = common.sha256(raw_file)
        report["status"] = "passed" if all(c["passed"] for c in report["comparisons"].values()) else "failed"
    except Exception as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        common.save_json(output, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="Fresh receipt path; defaults to capture/replay.json")
    parser.add_argument("--raw-output", type=Path, help="Also save this inference's raw outputs in a new directory")
    args = parser.parse_args()
    destination = args.output or args.capture / "replay.json"
    result = replay(args.capture, destination, raw_output=args.raw_output)
    print("PA18_ORT_REPLAY", result["status"], destination, flush=True)
    sys.exit(0 if result["status"] == "passed" else 1)
