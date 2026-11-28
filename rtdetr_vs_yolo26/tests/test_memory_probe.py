"""quant/memory_probe.py: phase increments and the per-child environment (no GPU)."""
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
        self.assertIn("if loading != 'inherit':\n                        env['CUDA_MODULE_LOADING'] = loading", src)
        self.assertIn("subprocess.run([sys.executable, '-u', __file__, '--child'", src)
        self.assertEqual(memory_probe.LOADING, ('inherit', 'LAZY', 'EAGER'))
        run_sh = (HERE / 'run.sh').read_text()
        self.assertIn('memory-probe) quant quant/memory_probe.py "$@" ;;', run_sh)


if __name__ == '__main__':
    unittest.main()
