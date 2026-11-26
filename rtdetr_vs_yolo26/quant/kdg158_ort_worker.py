"""Run the #156 fixed-tensor repetitions in one native ORT session in the quantization environment."""
import argparse
import hashlib
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import pipeline
from quant.evaluate_backend import OnnxRuntimeBackend
from quant.pa18_replay import PROBE_IDS, check_graph_outputs, read, runtime
from quant.paired_replay import compare


KEYS = ("labels", "boxes", "scores")


def checked_file(path, digest):
    if common.sha256(path) != digest:
        raise ValueError(f"SHA256 mismatch: {path}")
    return path


def reserve(path, protected):
    path = Path(path).resolve()
    if any(path.is_relative_to(Path(other).resolve()) for other in protected):
        raise ValueError(f"Output inside a historical input: {path}")
    path.mkdir(parents=True, exist_ok=False)
    return path


def post(raw, meta, iid):
    check_graph_outputs(raw)
    if (not np.issubdtype(raw["labels"].dtype, np.integer)
            or np.any((raw["labels"] < 0) | (raw["labels"] >= len(common.CLASSES)))
            or np.any((raw["scores"] < 0) | (raw["scores"] > 1))):
        raise ValueError(f"Invalid raw labels/scores for image {iid}")
    return pipeline.postprocess("rtdetr", raw, meta["transform"], *meta["original_wh"], iid)


def probe_arrays(capture, iid, row):
    path = checked_file(capture / f"{iid}_input_outputs.npz", row["arrays_sha256"])
    with np.load(path, allow_pickle=False) as z:
        x = z["input"]
        raw = {k: z[k] for k in KEYS}
    if (list(x.shape) != row["shape"] or str(x.dtype) != row["dtype"] or x.dtype != np.float32
            or hashlib.sha256(x.tobytes()).hexdigest() != row["input_sha256"]):
        raise ValueError(f"Capture input tensor changed for image {iid}")
    check_graph_outputs(raw)
    expected = read(checked_file(capture / f"{iid}_predictions.json", row["ordered_predictions_sha256"]))
    return x, raw, expected


def write_rounds(capture, manifest_sha, output, repeats, factory=OnnxRuntimeBackend):
    """One worker, one verified session; every result is derived from the same saved input bytes."""
    manifest = read(checked_file(capture / "manifest.json", manifest_sha))
    onnx = checked_file(Path(manifest["onnx"]), manifest["onnx_sha256"])
    backend = factory(onnx, manifest["runtime"]["device"])
    active_runtime = runtime(backend)
    if active_runtime != manifest["runtime"]:
        raise ValueError("ORT version, effective providers/options or device differ from first capture")
    probes = {iid: probe_arrays(capture, iid, manifest["images"][str(iid)]) for iid in PROBE_IDS}
    rows = []
    for n in range(1, repeats + 1):
        round_dir = output / f"round_{n}"
        round_dir.mkdir()
        images = {}
        for iid, (x, _, ordered) in probes.items():
            meta = manifest["images"][str(iid)]
            observed = backend(x)
            if hashlib.sha256(x.tobytes()).hexdigest() != meta["input_sha256"]:
                raise ValueError(f"ORT mutated input tensor for image {iid}")
            check = compare(post(observed, meta, iid), ordered)
            filename = round_dir / f"{iid}.npz"
            np.savez_compressed(filename, **{k: observed[k] for k in KEYS})
            images[str(iid)] = {"ordered": check, "raw_sha256": common.sha256(filename)}
        rows.append({"round": n, "images": images, "strict_rc": int(any(not x["ordered"]["passed"]
                                                                       for x in images.values()))})
    receipt = {"pid": os.getpid(), "manifest_sha256": manifest_sha, "runtime": active_runtime,
               "rounds": rows, "strict_rc": max(row["strict_rc"] for row in rows)}
    common.save_json(output / "receipt.json", receipt)
    return receipt["strict_rc"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--manifest-sha", required=True)
    parser.add_argument("--repeats", required=True, choices=(1, 3), type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        reserve(args.output, [common.REPO / "results", args.capture.resolve().parent.parent, common.DATA_ROOT])
        return write_rounds(args.capture, args.manifest_sha, args.output, args.repeats)
    except Exception as error:
        print("KDG158_ORT_WORKER_ERROR", type(error).__name__, error, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
