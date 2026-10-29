"""Per-epoch COCO evaluation survives several crashed evaluator processes (benchmarks/weld_only/coco_eval_runner.py)."""
import importlib.util
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402

# Loaded by path: putting benchmarks/weld_only on sys.path would shadow this folder's test_early_stopping.
_spec = importlib.util.spec_from_file_location('weld_coco_eval_runner', common.REPO / 'benchmarks/weld_only/coco_eval_runner.py')
_runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_runner)
run_metrics = _runner.run_metrics

# Fails the first N calls (counted in a file), then writes a valid metrics file, like a crashing evaluator.
FLAKY = '''import json, sys
from pathlib import Path
counter, fail, out = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
n = int(counter.read_text()) if counter.exists() else 0
counter.write_text(str(n + 1))
if n < fail:
    raise SystemExit(-11)
out.write_text(json.dumps({'images': 349, 'metrics': [0.5] * 12}))
'''


class RetryTests(unittest.TestCase):
    def run_flaky(self, fail, env):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / 'flaky.py').write_text(FLAKY)
            command = [sys.executable, str(tmp / 'flaky.py'), str(tmp / 'calls'), str(fail), str(tmp / 'metrics.json')]
            with patch.dict(os.environ, env, clear=False), redirect_stdout(StringIO()):
                try:
                    evaluation = run_metrics(tmp / 'predictions.json', tmp / 'metrics.json', 349, command=command)
                finally:
                    calls = int((tmp / 'calls').read_text())
            return evaluation, calls

    def test_default_survives_five_crashes(self):
        os.environ.pop('COCO_EVAL_MAX_ATTEMPTS', None)
        evaluation, calls = self.run_flaky(5, {})
        self.assertEqual((evaluation['metrics'][0], calls), (0.5, 6))

    def test_default_gives_up_after_eight(self):
        os.environ.pop('COCO_EVAL_MAX_ATTEMPTS', None)
        with self.assertRaisesRegex(RuntimeError, 'after 8 fresh-process attempts'):
            self.run_flaky(8, {})

    def test_environment_overrides_the_attempts(self):
        with self.assertRaisesRegex(RuntimeError, 'after 3 fresh-process attempts'):
            self.run_flaky(5, {'COCO_EVAL_MAX_ATTEMPTS': '3'})


if __name__ == '__main__':
    unittest.main()
