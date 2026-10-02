"""CPU-only checks of measurement semantics; no model or GPU inference."""
import math
import contextlib
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from performance_metrics import GpuMemoryMonitor, latency_summary, measure_calls, nvml_process_reader


class PerformanceMetricsTests(unittest.TestCase):
    def test_latency_and_throughput_are_measured_not_average_instantaneous_fps(self):
        result = latency_summary([10, 20, 30], batch=2, scope='test')
        self.assertEqual(result['mean'], 20)
        self.assertEqual(result['p95'], 29)
        self.assertEqual(result['fps'], 100)
        self.assertEqual(result['samples_ms'], [10, 20, 30])

    def test_invalid_measurements_are_rejected(self):
        for values in [[], [0], [-1], [math.nan], [math.inf]]:
            with self.assertRaises(ValueError):
                latency_summary(values)

    def test_cpu_memory_is_null_even_with_a_reader(self):
        with GpuMemoryMonitor('cpu', nvml_reader=lambda: 100) as memory:
            pass
        self.assertIsNone(memory.result['nvml_process']['peak_mib'])
        self.assertIsNone(memory.result['pytorch_allocator']['allocated_peak_mib'])

    def test_process_peak_and_increment_are_distinct_from_loading(self):
        values = iter([100, 150, 120])
        with GpuMemoryMonitor('cuda', nvml_reader=lambda: next(values), interval_ms=10000) as memory:
            memory.sample()
        result = memory.result['nvml_process']
        self.assertEqual(result['baseline_mib'], 100)
        self.assertEqual(result['peak_mib'], 150)
        self.assertEqual(result['peak_increment_mib'], 50)
        self.assertEqual(result['sample_count'], 3)

    def test_allocator_peaks_do_not_claim_whole_engine_memory(self):
        calls = []
        fake_cuda = SimpleNamespace(memory_allocated=lambda _: 10 * 2 ** 20,
                                    memory_reserved=lambda _: 20 * 2 ** 20,
                                    max_memory_allocated=lambda _: 15 * 2 ** 20,
                                    max_memory_reserved=lambda _: 22 * 2 ** 20,
                                    reset_peak_memory_stats=lambda _: calls.append('reset'))
        with GpuMemoryMonitor('cuda', torch_module=SimpleNamespace(cuda=fake_cuda),
                              nvml_reader=lambda: 80, interval_ms=10000) as memory:
            pass
        result = memory.result['pytorch_allocator']
        self.assertEqual(calls, ['reset'])
        self.assertEqual(result['allocated_peak_increment_mib'], 5)
        self.assertEqual(result['reserved_peak_increment_mib'], 2)
        self.assertIn('excludes TRT/ORT', result['scope'])

    def test_nvml_counts_only_this_pid_without_compute_graphics_duplication(self):
        fake = SimpleNamespace(nvmlInit=lambda: None, nvmlDeviceGetCount=lambda: 2,
                               nvmlDeviceGetHandleByIndex=lambda i: i, NVMLError=RuntimeError,
                               nvmlDeviceGetComputeRunningProcesses=lambda i: [
                                   SimpleNamespace(pid=123, usedGpuMemory=(100 if i == 0 else 10) * 2 ** 20),
                                   SimpleNamespace(pid=456, usedGpuMemory=999 * 2 ** 20)],
                               nvmlDeviceGetGraphicsRunningProcesses=lambda i: [
                                   SimpleNamespace(pid=123, usedGpuMemory=(100 if i == 0 else 10) * 2 ** 20)])
        with patch.dict(sys.modules, pynvml=fake):
            self.assertEqual(nvml_process_reader(pid=123)(), 110)

    def test_missing_starting_nvml_sample_cannot_invent_a_baseline(self):
        values = iter([None, 150, 120])
        def reader():
            value = next(values)
            if value is None:
                raise RuntimeError('first query failed')
            return value
        with GpuMemoryMonitor('cuda', nvml_reader=reader, interval_ms=10000) as memory:
            memory.sample()
        result = memory.result['nvml_process']
        self.assertIsNone(result['baseline_mib'])
        self.assertIsNone(result['peak_increment_mib'])
        self.assertEqual(result['peak_mib'], 150)

    def test_trt_pure_execution_never_performs_an_input_copy(self):
        from quant.evaluate_backend import TensorRTBackend
        trace = []
        backend = TensorRTBackend.__new__(TensorRTBackend)
        backend.stream = SimpleNamespace(cuda_stream=7, synchronize=lambda: trace.append('sync'))
        backend.context = SimpleNamespace(execute_async_v3=lambda stream: trace.append(('execute', stream)) or True)
        backend.torch = SimpleNamespace(cuda=SimpleNamespace(stream=lambda _: contextlib.nullcontext()),
                                        from_numpy=lambda x: x)
        backend.inputs = ['input']
        backend.buffers = {'input': SimpleNamespace(copy_=lambda x, non_blocking=False: trace.append('copy'))}
        backend.prepare_input('example')
        trace.clear()
        backend.execute_only()
        self.assertEqual(trace, [('execute', 7), 'sync'])

    def test_legacy_loading_delta_is_not_reported_as_inference_memory(self):
        from quant.summarize_quant import performance_rows
        rows = performance_rows('example', 'TRT', {'gpu_memory_mb': 999,
                                'execute_only_ms': {'mean': 1, 'p95': 2, 'runs': 3}})
        self.assertNotIn('999', rows[0])
        self.assertIn('legacy scope unverified', rows[0])

    def test_warmup_is_excluded_and_calls_are_synchronized(self):
        calls = []
        result = measure_calls(lambda: calls.append('run'), runs=2, warmup=3,
                               synchronize=lambda: calls.append('sync'))
        self.assertEqual(calls.count('run'), 5)
        self.assertEqual(calls.count('sync'), 5)
        self.assertEqual(result['runs'], 2)
        self.assertEqual(result['warmup'], 3)
        self.assertIsNone(result['memory']['nvml_process']['peak_mib'])


if __name__ == '__main__':
    unittest.main()
