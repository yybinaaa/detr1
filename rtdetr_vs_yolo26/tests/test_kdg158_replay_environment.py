"""Launch the real Bash dispatch and check that the two ORT entry points have no SciPy dependency."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quant import kdg158_replay as coordinator


class ReplayEnvironmentTests(unittest.TestCase):
    def test_formal_worker_defaults_to_installed_quant_executable_and_preserves_gpu_mask(self):
        with patch.dict(os.environ, {"DETR_PYTHON": "/CPU/bin/python", "CUDA_VISIBLE_DEVICES": "2",
                                    "CUDA_HOME": "/CPU/toolchain", "LD_LIBRARY_PATH": "/CPU/lib"}, clear=True):
            env = coordinator.quant_environment()
        self.assertEqual(env["QUANT_PYTHON"], str(coordinator.common.ROOT / "benchmarks/weld_only/.venv_quant/bin/python"))
        self.assertNotIn("LD_LIBRARY_PATH", env)
        self.assertNotIn("CUDA_HOME", env)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "2")

    def test_real_shell_selects_cpu_for_coordinator_and_clean_quant_for_both_worker_entrypoints(self):
        if os.name == "nt":
            bash = Path(shutil.which("git")).resolve().parents[1] / "bin/bash.exe"
        else:
            bash = Path(shutil.which("bash"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / "interpreters.jsonl"
            shim = root / "inspect_interpreter.py"
            shim.write_text(
                "import json, os, pathlib, runpy, sys\n"
                "role = os.environ['TEST_ROLE']\n"
                "class RejectScipy:\n"
                "    def find_spec(self, name, path=None, target=None):\n"
                "        if name.split('.')[0] == 'scipy': raise ImportError('SciPy absent from the quant environment')\n"
                "if role == 'quant': sys.meta_path.insert(0, RejectScipy())\n"
                "sys.argv = sys.argv[2:]  # discard shim and python -u\n"
                "try: runpy.run_path(sys.argv[0], run_name='__main__')\n"
                "finally:\n"
                "    row = dict(role=role, script=pathlib.Path(sys.argv[0]).name, pid=os.getpid(), scipy='scipy' in sys.modules,\n"
                "               cuda_home=os.environ.get('CUDA_HOME'), pythonpath=os.environ.get('PYTHONPATH'),\n"
                "               libs=os.environ.get('LD_LIBRARY_PATH'), yolo_config=os.environ.get('YOLO_CONFIG_DIR'))\n"
                "    with open(os.environ['TEST_LOG'], 'a', encoding='utf8') as f: print(json.dumps(row), file=f)\n",
                encoding="utf-8")
            for role in ("cpu", "quant"):
                launcher = root / (role + "-python")
                with launcher.open("w", encoding="utf-8", newline="\n") as f:
                    f.write('#!/usr/bin/env bash\n'
                            'if [ "$1" = -c ]; then exec "$TEST_PY" "$@"; fi\n'
                            f'export TEST_ROLE={role}\n'
                            'exec "$TEST_PY" "$TEST_SHIM" "$@"\n')
                launcher.chmod(0o755)
            env = dict(os.environ, TEST_PY=Path(sys.executable).as_posix(), TEST_LOG=str(log),
                       TEST_SHIM=shim.as_posix(), DETR_PYTHON=(root/"cpu-python").as_posix(),
                       QUANT_PYTHON=(root/"quant-python").as_posix())
            script = (coordinator.common.HERE / "run.sh").as_posix()
            # Skip the training server's fixed env.sh path for this local CPU interpreter.
            cpu = subprocess.run([str(bash), script, "kdg158-replay", "155", "--help"],
                                 env={**env, "SKIP_ENV": "1"}, capture_output=True, text=True)
            self.assertEqual(cpu.returncode, 0, cpu.stderr)
            env.pop("SKIP_ENV", None)
            env.update(CUDA_HOME="cpu-toolchain", PYTHONPATH="cpu-modules", LD_LIBRARY_PATH="cpu-cuda")
            with patch.dict(os.environ, env, clear=True):
                worker_env = coordinator.quant_environment()
            for args in (["kdg158-replay", "worker", "--help"], ["pa18-ort-replay", "--help"]):
                # Run yolo_env.sh + quant_env.sh just as a production worker does. No model or GPU is opened.
                worker = subprocess.run([str(bash), script, *args], env=worker_env, capture_output=True, text=True)
                self.assertEqual(worker.returncode, 0, worker.stderr)
            rows = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual([(r["role"], r["script"], r["scipy"]) for r in rows], [
                ("cpu", "kdg158_replay.py", True), ("quant", "kdg158_ort_worker.py", False),
                ("quant", "pa18_replay.py", False)])
            for r in rows[1:]:
                self.assertIsNone(r["cuda_home"])
                self.assertIsNone(r["pythonpath"])
                self.assertNotIn("cpu-cuda", r["libs"] or "")
                self.assertIn(".yolo_settings", r["yolo_config"])


if __name__ == "__main__":
    unittest.main()
