"""quant/memory_probe.py: phase increments, the per-child environment, stopping and saving (no GPU)."""
import os
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from quant import memory_probe  # noqa: E402


class MemoryProbeTests(unittest.TestCase):
    def test_phase_increments_follow_the_phase_order(self):
        phases = {'cuda_context': 300.0, 'trt_runtime': 420.0, 'engine': 450.0, 'context': 600.0,
                  'io_buffers': 620.0, 'inference': 652.0}
        d = memory_probe.deltas(phases)
        self.assertEqual(list(d), list(memory_probe.PHASES))
        self.assertEqual(d, {'cuda_context': 300.0, 'trt_runtime': 120.0, 'engine': 30.0, 'context': 150.0,
                             'io_buffers': 20.0, 'inference': 32.0})
        self.assertAlmostEqual(sum(d.values()), phases['inference'])
        self.assertEqual(memory_probe.deltas({'cuda_context': 300.0, 'engine': 340.0}),
                         {'cuda_context': 300.0, 'engine': 40.0})

    def test_every_child_is_a_fresh_process_with_its_own_module_loading(self):
        src = (HERE / 'quant/memory_probe.py').read_text()
        self.assertIn("if loading != 'inherit':\n        env['CUDA_MODULE_LOADING'] = loading", src)
        self.assertIn("subprocess.run([sys.executable, '-u', __file__, '--child'", src)
        self.assertEqual(memory_probe.LOADING, ('inherit', 'LAZY', 'EAGER'))
        run_sh = (HERE / 'run.sh').read_text()
        self.assertIn('memory-probe) quant quant/memory_probe.py "$@" ;;', run_sh)


class TorchFreeRuntimeTests(unittest.TestCase):
    """The ctypes runtime keeps torch out of the measured process (#174: 386 of 658 MiB are torch's context)."""

    def test_ctypes_runtime_never_imports_torch_and_a_missing_library_is_an_expected_skip(self):
        import ast
        src = (HERE / 'quant/memory_probe.py').read_text()
        self.assertIn('ctypes', memory_probe.RUNTIMES)
        self.assertIn('libcudart not found', memory_probe.EXPECTED_STATUS)
        tree = ast.parse(src)
        child = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'child')
        loader = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'load_libcudart')
        for node in ast.walk(loader):  # the library is located without importing torch
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] + ([node.module] if isinstance(node, ast.ImportFrom) else [])
                self.assertFalse(any(n and n.startswith('torch') for n in names))
        # inside child(), torch is imported only on the torch branch
        torch_imports = [n for n in ast.walk(child) if isinstance(n, ast.Import) and any(a.name == 'torch'
                                                                                         for a in n.names)]
        self.assertEqual(len(torch_imports), 1)
        branch = next(n for n in ast.walk(child) if isinstance(n, ast.If) and torch_imports[0] in ast.walk(n)
                      and "a.runtime == 'torch'" in ast.unparse(n.test))
        self.assertIsNotNone(branch)

    def test_libcudart_lookup_returns_none_when_nothing_loads(self):
        from unittest import mock
        with mock.patch('ctypes.CDLL', side_effect=OSError('missing')), \
                mock.patch('ctypes.util.find_library', return_value=None):
            self.assertEqual(memory_probe.load_libcudart(), (None, None))


class MemoryProbeControlTests(unittest.TestCase):
    """#174: an unexpected child failure stops the probe with a non-zero exit after saving; probe.json and
    memory.csv always hold the same rows, skipped ones included."""

    def run_probe(self, root, children, runs=('KDG18_s42',), extra=()):
        import csv
        import json
        import subprocess
        import tempfile
        from unittest import mock
        import common
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append(kwargs['env'].get('CUDA_MODULE_LOADING'))
            rc, stdout = children[len(calls) - 1]
            return subprocess.CompletedProcess(cmd, rc, stdout=stdout, stderr='boom' if rc else '')
        argv = ['memory_probe.py', '--runs', *runs, '--output', str(Path(root) / 'probe'), *extra]
        environ = {k: v for k, v in os.environ.items() if k != 'CUDA_MODULE_LOADING'}  # inherit = unset here
        with mock.patch.dict(os.environ, environ, clear=True), \
                mock.patch.object(common, 'ROOT', Path(root)), mock.patch.object(sys, 'argv', argv), \
                mock.patch.object(memory_probe.subprocess, 'run', fake_run), \
                mock.patch.object(common, 'environment_record', lambda: {'test': True}):
            error = None
            try:
                memory_probe.main()
            except SystemExit as e:
                error = e
        out = Path(root) / 'probe'
        rows = json.loads((out / 'probe.json').read_text())['rows']
        with open(out / 'memory.csv') as f:
            csv_rows = list(csv.DictReader(f))
        return error, calls, rows, csv_rows

    def measured(self):
        import json
        row = {'engine': 'e', 'runtime': 'torch', 'module_loading': None, 'status': 'measured',
               'phases': dict(zip(memory_probe.PHASES, (300.0, 400.0, 430.0, 580.0, 600.0, 650.0))),
               'engine_file_mib': 30.0, 'engine_device_memory_mib': 140.0, 'io_mib': 20.0}
        return 0, 'noise\nMEMORY_PROBE_ROW ' + json.dumps(row) + '\n'

    def engine(self, root, run='KDG18_s42', precision='int8'):
        q = Path(root) / 'outputs/rtdetr_vs_yolo26' / run / 'quant'
        q.mkdir(parents=True, exist_ok=True)
        (q / f'{precision}.engine').write_bytes(b'engine')

    def test_all_expected_skips_are_saved_in_both_files(self):
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            error, calls, rows, csv_rows = self.run_probe(
                root, [], extra=['--precisions', 'int8', 'fp16', '--runtimes', 'torch', 'cudart'])
        self.assertIsNone(error)
        self.assertEqual(calls, [])
        self.assertEqual(len(rows), 2 * 2 * 3)
        self.assertEqual([r['status'] for r in rows], ['no engine'] * 12)
        self.assertEqual([(r['precision'], r['runtime'], r['loading'], r['status']) for r in csv_rows],
                         [(r['precision'], r['runtime'], r['loading'], r['status']) for r in rows])

    def test_default_runtimes_include_the_torch_free_one(self):
        import tempfile
        with tempfile.TemporaryDirectory() as root:  # no engines: every default combination is an expected skip
            error, calls, rows, csv_rows = self.run_probe(root, [], extra=['--precisions', 'int8'])
        self.assertIsNone(error)
        self.assertEqual(len(rows), len(memory_probe.RUNTIMES) * len(memory_probe.LOADING))
        self.assertEqual({r['runtime'] for r in rows}, set(memory_probe.RUNTIMES))
        self.assertEqual(len(csv_rows), len(rows))

    def test_a_trailing_expected_skip_is_saved_after_a_measured_row(self):
        import tempfile
        from unittest import mock
        with tempfile.TemporaryDirectory() as root, mock.patch.dict(sys.modules, {'cuda': None, 'cuda.cudart': None}):
            self.engine(root)
            error, calls, rows, csv_rows = self.run_probe(
                root, [self.measured()], extra=['--precisions', 'int8', '--loading', 'LAZY',
                                                '--runtimes', 'torch', 'cudart'])
        self.assertIsNone(error)
        self.assertEqual(calls, ['LAZY'])
        self.assertEqual([r['status'] for r in rows], ['measured', 'cuda-python not installed'])
        self.assertEqual([r['status'] for r in csv_rows], ['measured', 'cuda-python not installed'])
        self.assertEqual(float(csv_rows[0]['d_context']), 150.0)

    def test_an_unexpected_child_failure_stops_with_a_nonzero_exit_after_saving(self):
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            self.engine(root)
            error, calls, rows, csv_rows = self.run_probe(
                root, [self.measured(), (1, ''), self.measured()], extra=['--precisions', 'int8',
                                                                          '--runtimes', 'torch'])
        self.assertIsNotNone(error)
        self.assertNotIn(error.code, (0, None))
        self.assertEqual(calls, [None, 'LAZY'])  # stopped: the third child (EAGER) never ran
        self.assertEqual([r['status'] for r in rows], ['measured', 'child rc 1'])
        self.assertEqual([r['status'] for r in csv_rows], ['measured', 'child rc 1'])
        self.assertEqual(rows[1]['stderr_tail'], ['boom'])


if __name__ == '__main__':
    unittest.main()
