import copy
from collections import defaultdict
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import kdg161_ort as readout
from quant import kdg161_ort_worker as worker


CUDA = {"version": "1.18.0", "device": "cuda:0", "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        "provider_options": {"CUDAExecutionProvider": {"device_id": "0", "use_tf32": "1"}, "CPUExecutionProvider": {}}}


class FixedSession:
    def __init__(self, expected, folder):
        self.device = expected["device"]
        self.ort = SimpleNamespace(__version__=expected["version"])
        self.profile = folder / "profile.json"
        worker.common.save_json(self.profile, [{"cat": "Node", "args": {"provider": expected["providers"][0]}}])
        self.session = SimpleNamespace(end_profiling=lambda: str(self.profile),
                                       get_providers=lambda: expected["providers"],
                                       get_provider_options=lambda: expected["provider_options"])
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        raw = {"labels": np.ones((1, 300), dtype=np.int64), "scores": np.zeros((1, 300), dtype=np.float32),
               "boxes": np.zeros((1, 300, 4), dtype=np.float32)}
        # T1 drops below the cutoff and triggers both mechanism arms while preserving full ranking output.
        raw["scores"][0, 0] = 0.3 if self.calls == 4 else 0.5
        raw["boxes"][0, 0] = [0, 0, 640, 640]
        return raw


class OrtTests(unittest.TestCase):
    def test_quant_worker_help_starts_with_scipy_unavailable(self):
        program = (
            "import runpy, sys\n"
            "class NoScipy:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name.partition('.')[0] == 'scipy': raise RuntimeError('unexpected SciPy import')\n"
            "sys.meta_path.insert(0, NoScipy())\n"
            "sys.argv = sys.argv[1:]\n"
            "runpy.run_path(sys.argv[0], run_name='__main__')\n")
        result = subprocess.run([sys.executable, "-c", program, worker.__file__, "--help"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("capture", result.stdout)

    def test_panel_uses_only_registered_inputs_and_marks_missing_background(self):
        images = {i: {"sha256": hashlib.sha256(str(i).encode()).hexdigest()} for i in range(50)}
        gt = {(0, i): [object()] for i in images}
        old = {i: [{"category_id": c, "score": .4 + i/1000} for c in range(6)] for i in images}
        cuts = {i: .43 for i in range(6)}
        panel = readout.choose_panel(images, old, gt, cuts, anchors=[0, 1, 2])
        self.assertEqual((len(set(panel["ids"])), panel["background_selected"]), (24, 0))
        self.assertEqual(panel["ids"][:3], [0, 1, 2])
        self.assertEqual(sum(r["stratum"] == "sha256_shortfall_fill" for r in panel["strata"]), 5)
        self.assertEqual(panel, readout.choose_panel(dict(reversed(list(images.items()))), old, gt, cuts, [0, 1, 2]))

    def test_runtime_and_trigger_boundaries(self):
        modified = worker.expected_runtime(CUDA, "no_tf32_1")
        self.assertEqual(modified["provider_options"]["CUDAExecutionProvider"]["use_tf32"], "0")
        self.assertEqual(CUDA["provider_options"]["CUDAExecutionProvider"]["use_tf32"], "1")
        self.assertEqual(worker.expected_runtime(CUDA, "cpu_1")["providers"], ["CPUExecutionProvider"])
        q = {"delta_ap_pp": 0.1, "class_counts": {k: {"lost_gt_ids": [], "gained_gt_ids": [],
                   "delta_recall_pp": -1., "delta_fp_per_image": .02} for k in readout.CRITICAL}}
        self.assertFalse(readout.trigger(q))
        q["class_counts"]["spatter"]["lost_gt_ids"] = [21]
        self.assertEqual(readout.trigger(q), ["spatter_GT"])
        with self.assertRaises(ValueError):
            worker.expected_runtime({**CUDA, "version": "1.15.1"}, "capture")
        with tempfile.TemporaryDirectory() as temp:
            backend = FixedSession(worker.expected_runtime(CUDA, "cpu_1"), Path(temp))
            with self.assertRaisesRegex(RuntimeError, "node execution"):
                worker.device_evidence(backend.session, CUDA)

    def test_same_session_fresh_workers_cache_identity_and_all_mechanism_contrasts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ids = sorted(readout.PROBE_IDS)
            network = root / "net.onnx"
            network.write_bytes(b"model")
            images, original, old_raw = {}, {}, {}
            cuts = {cid: .4 for cid in range(6)}
            raw = FixedSession(CUDA, root)(None)
            for iid in ids:
                file = root / f"{iid}.jpg"
                Image.new("RGB", (8, 8), color=(iid, 0, 0)).save(file)
                images[str(iid)] = {"file_name": file.name, "width": 8, "height": 8, "id": iid,
                                    "sha256": worker.common.sha256(file)}
                original[iid] = worker.post(raw, {"transform": [160, 160, 0, 0], "original_wh": [8, 8]}, iid)
                old_raw[iid] = raw
            gt_path = root / "val.json"
            ann = [{"area": 16, "id": iid, "image_id": iid, "category_id": 1,
                    "bbox": [0, 0, 4, 4], "iscrowd": 0} for iid in ids]
            worker.common.save_json(gt_path, {"info": {}, "images": list(images.values()), "annotations": ann,
                                    "categories": [{"id": i, "name": v} for i, v in enumerate(worker.common.CLASSES)]})
            gt = defaultdict(list, {(1, r["image_id"]): [r] for r in ann})
            plan = {"runtime": CUDA, "ids": ids, "panel": {"ids": ids}, "images": images, "image_root": str(root),
                    "onnx": {"path": str(network), "sha256": worker.common.sha256(network)},
                    "annotations": {"path": str(gt_path)}, "old_probe_inputs": {},
                    "frozen_cutoffs": {name: cuts[i] for i, name in enumerate(worker.common.CLASSES)}}
            for i in ids:
                x, _, _ = worker.pipeline.preprocess_rtdetr(root / images[str(i)]["file_name"])
                plan["old_probe_inputs"][str(i)] = worker.tensor_hash(x)
            plan_path = root / "plan.json"
            worker.common.save_json(plan_path, plan)
            destination = root / "new"
            destination.mkdir()
            jobs = []
            def launch(path, sha, p, job, out, capture_sha):
                jobs.append(job)
                folder = out / job
                folder.mkdir()
                return worker.work(p, sha, job, folder, None if job == "capture" else out/"capture", capture_sha,
                                   factory=lambda onnx, expected, directory: FixedSession(expected, directory))
            with patch.object(readout, "launch", side_effect=launch):
                rc = readout.run(plan_path, destination, (plan, original, gt, cuts, old_raw))
            self.assertEqual(rc, 1)
            report = worker.read(destination / "summary.json")
            self.assertEqual(jobs, list(worker.JOBS))
            self.assertTrue(report["complete"])
            self.assertEqual(report["trigger_reasons"]["T1"], ["porosity_GT", "porosity_recall"])
            self.assertFalse(report["trigger_reasons"]["T2"])
            self.assertEqual(report["comparisons"]["T0_vs_historical"]["raw_comparisons"], 3)
            self.assertEqual(report["comparisons"]["cpu_2_vs_cpu_1"]["strict_passed"], 3)
            self.assertEqual(report["comparisons"]["T1_vs_T0"]["changed_gt_images"], 1)
            self.assertEqual(set(worker.read(destination / "stats_inputs.json")["streams"]), {"T0", "T1", "T2"})
            self.assertEqual(len(list(destination.rglob("*.npy"))), 3)
            bad = copy.deepcopy(plan)
            bad["panel"]["ids"].reverse()
            with self.assertRaisesRegex(ValueError, "Locked"):
                readout.run(plan_path, destination, (bad, original, gt, cuts, old_raw))
            cap = destination / "capture"
            row = worker.read(cap / "T0/round.json")["images"][str(ids[0])]
            with self.assertRaisesRegex(ValueError, "Input changed"):
                worker.read_input(cap, ids[0], {**row, "input_sha256": "0"*64})


if __name__ == "__main__":
    unittest.main()
