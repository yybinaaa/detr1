"""Process-local latency and memory measurements; no device-wide cache manipulation.

NVML measures only this PID, summed across physical GPUs. Its sampled peak is a
lower bound. PyTorch peaks cover its allocator only, excluding TRT/ORT allocations.
"""
import math
import os
import threading
import time

MIB = 2 ** 20


def latency_summary(values, *, batch=1, warmup=0, scope=None):
    """Mean/P95 in milliseconds and throughput from total measured time."""
    values = [float(v) for v in values]
    if not values or any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError('Latency samples must be finite and positive')
    if batch <= 0:
        raise ValueError('Batch must be positive')
    ordered = sorted(values)
    position = .95 * (len(ordered) - 1)
    lo, hi = math.floor(position), math.ceil(position)
    p95 = ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)
    mean = sum(values) / len(values)
    return {'mean': mean, 'p95': p95, 'fps': 1000 * batch / mean,
            'runs': len(values), 'warmup': warmup, 'batch': batch,
            'scope': scope, 'sample_unit': 'ms', 'samples_ms': values,
            'fps_definition': 'batch * measured calls / total synchronized wall time'}


def nvml_process_reader(pid=None):
    """Return a callable reporting this PID's MiB, never whole-GPU free memory."""
    import pynvml
    pynvml.nvmlInit()
    pid = os.getpid() if pid is None else pid
    handles = [pynvml.nvmlDeviceGetHandleByIndex(i)
               for i in range(pynvml.nvmlDeviceGetCount())]

    def read():
        total = 0
        readable = False
        for handle in handles:
            device_values = []
            device_readable = False
            for function in [pynvml.nvmlDeviceGetComputeRunningProcesses,
                             pynvml.nvmlDeviceGetGraphicsRunningProcesses]:
                try:
                    processes = function(handle)
                except pynvml.NVMLError:
                    continue
                readable = True
                device_readable = True
                for process in processes:
                    if process.pid == pid:
                        usage = getattr(process, 'usedGpuMemory', None)
                        if usage is None or usage >= 2 ** 64 - 1 or usage == getattr(pynvml, 'NVML_VALUE_NOT_AVAILABLE', -1):
                            raise RuntimeError('NVML process memory is unavailable on this driver')
                        device_values.append(usage)
            if not device_readable:
                raise RuntimeError('NVML could not query one physical GPU; total process memory is unknown')
            # A PID may occur in both compute and graphics lists; count it once.
            total += max(device_values, default=0)
        if not readable:
            raise RuntimeError('NVML process queries are unavailable')
        return total / MIB

    return read


class GpuMemoryMonitor:
    """Measure inference after model/engine loading and warmup in this process.

Resetting PyTorch peak counters affects only the calling process. The NVML
poller reads this PID without changing GPU state. CPU and unavailable metrics
remain null. ``nvml_reader`` is injectable for CPU-only regression tests.
    """
    def __init__(self, device, *, torch_module=None, allocator_scope=None,
                 nvml_reader=None, interval_ms=5):
        self.device = str(device)
        self.cuda = self.device.startswith('cuda')
        self.torch = torch_module
        self.allocator_scope = allocator_scope
        self.interval_ms = interval_ms
        if interval_ms <= 0:
            raise ValueError('Memory sampling interval must be positive')
        self.reader = nvml_reader
        self.samples = []
        self.process_baseline = None
        self.reader_error = None
        self.allocator_error = None
        self.allocator_baseline = None
        self.stop = threading.Event()
        self.thread = None
        self.result = None

    def sample(self):
        if self.reader is not None:
            try:
                value = float(self.reader())
                if not math.isfinite(value) or value < 0:
                    raise ValueError('Invalid NVML process memory sample')
                self.samples.append(value)
            except Exception as error:
                self.reader_error = str(error)

    def _poll(self):
        while not self.stop.wait(self.interval_ms / 1000):
            self.sample()

    def __enter__(self):
        if not self.cuda:
            return self
        if self.reader is None:
            try:
                self.reader = nvml_process_reader()
            except Exception as error:
                self.reader_error = str(error)
        self.sample()
        self.process_baseline = self.samples[0] if self.samples else None
        if self.reader is not None:
            self.thread = threading.Thread(target=self._poll, daemon=True)
            self.thread.start()
        if self.torch is not None:
            try:
                cuda = self.torch.cuda
                self.allocator_baseline = (cuda.memory_allocated(self.device) / MIB,
                                           cuda.memory_reserved(self.device) / MIB)
                cuda.reset_peak_memory_stats(self.device)
            except Exception as error:
                self.allocator_error = str(error)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=2)
        if self.cuda:
            self.sample()
        baseline = self.process_baseline
        peak = max(self.samples) if self.samples else None
        allocated_peak = reserved_peak = None
        if self.cuda and self.torch is not None and self.allocator_baseline is not None:
            try:
                allocated_peak = self.torch.cuda.max_memory_allocated(self.device) / MIB
                reserved_peak = self.torch.cuda.max_memory_reserved(self.device) / MIB
            except Exception as error:
                self.allocator_error = str(error)
        allocated_base, reserved_base = self.allocator_baseline or (None, None)
        self.result = {
            'device': self.device, 'unit': 'MiB',
            'nvml_process': {
                'baseline_mib': baseline, 'peak_mib': peak,
                'peak_increment_mib': None if peak is None or baseline is None else max(0., peak - baseline),
                'sample_count': len(self.samples), 'sample_interval_ms': self.interval_ms,
                'scope': 'this PID summed across physical GPUs; sampled peak is a lower bound',
                'status': 'cpu' if not self.cuda else ('unavailable' if not self.samples else
                          ('partial' if self.reader_error else 'measured')),
                'error': self.reader_error,
            },
            'pytorch_allocator': {
                'allocated_baseline_mib': allocated_base, 'allocated_peak_mib': allocated_peak,
                'allocated_peak_increment_mib': None if allocated_peak is None else max(0., allocated_peak - allocated_base),
                'reserved_baseline_mib': reserved_base, 'reserved_peak_mib': reserved_peak,
                'reserved_peak_increment_mib': None if reserved_peak is None else max(0., reserved_peak - reserved_base),
                'scope': self.allocator_scope or 'PyTorch allocator only; excludes TRT/ORT engine allocations',
                'status': 'cpu' if not self.cuda else ('measured' if allocated_peak is not None else 'unavailable'),
                'error': self.allocator_error,
            },
        }
        return False


def measure_calls(function, *, warmup=50, runs=300, synchronize=None,
                  device='cpu', torch_module=None, scope=None, allocator_scope=None):
    if runs < 1 or warmup < 0:
        raise ValueError('Runs must be positive and warmup nonnegative')
    synchronize = synchronize or (lambda: None)
    for _ in range(warmup):
        function()
    synchronize()
    values = []
    with GpuMemoryMonitor(device, torch_module=torch_module,
                          allocator_scope=allocator_scope) as memory:
        for _ in range(runs):
            synchronize()
            start = time.perf_counter()
            result = function()
            synchronize()
            values.append((time.perf_counter() - start) * 1000)
            del result
    summary = latency_summary(values, warmup=warmup, scope=scope)
    summary['memory'] = memory.result
    return summary
