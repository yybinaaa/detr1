"""Where does the deployment GPU memory of a TensorRT engine go? (#173) No training, no accuracy evaluation.

    bash rtdetr_vs_yolo26/run.sh memory-probe --runs KDG18_s42 PR18-K50_s42 \
        --output outputs/rtdetr_vs_yolo26/memory_probe/r1

#151/#172 report one number per engine: the sampled NVML peak of the evaluating process (658 MiB for the KDG18
INT8 engine, 652 for the pruned one, 724 FP16, 944 FP32), while the engines themselves are 26-118 MiB. Every
measurement here is a fresh child process that reports this PID's NVML memory after each phase:

  cuda_context    CUDA initialised, one tiny allocation (torch, or cuda-python's cudart with --runtime cudart)
  trt_runtime     tensorrt.Runtime created
  engine          engine deserialised (weights on the device); engine.device_memory_size(_v2) = activations
  context         execution context created (its activation memory)
  io_buffers      input and output tensors allocated
  inference       peak while running warmup + runs executions (5 ms polling)

per run x precision (quant/<precision>.engine), x CUDA module loading (inherited / LAZY / EAGER: torch sets LAZY
when the variable is unset) x runtime (torch, the one the latency figures used; cudart, no torch in the process,
when cuda-python is installed). The phase differences say how much is the CUDA context and libraries, how much
the engine weights and its activations; nothing is changed in the engines.

probe.json (all rows), memory.csv (one line per child).
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

PHASES = ('cuda_context', 'trt_runtime', 'engine', 'context', 'io_buffers', 'inference')
LOADING = ('inherit', 'LAZY', 'EAGER')
RUNTIMES = ('torch', 'cudart')
MIB = 1024 ** 2


def child(a):
    """One fresh process: phases in order, a JSON line on stdout."""
    from performance_metrics import nvml_process_reader
    read = nvml_process_reader()
    row = {'engine': a.engine, 'runtime': a.runtime, 'module_loading': os.environ.get('CUDA_MODULE_LOADING'),
           'phases': {}, 'status': 'running'}

    def mark(name):
        row['phases'][name] = read()

    import tensorrt as trt
    if a.runtime == 'torch':
        import torch
        torch.cuda.init()
        torch.empty(1, device='cuda')
        torch.cuda.synchronize()
        row['module_loading_after_init'] = os.environ.get('CUDA_MODULE_LOADING')
    else:
        from cuda import cudart
        err, = cudart.cudaFree(0)
        if err != cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f'cudaFree(0) failed: {err}')
    mark('cuda_context')
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    mark('trt_runtime')
    data = Path(a.engine).read_bytes()
    engine = runtime.deserialize_cuda_engine(data)
    if engine is None:
        raise RuntimeError('TensorRT engine deserialization failed')
    mark('engine')
    row['engine_file_mib'] = len(data) / MIB
    size = getattr(engine, 'device_memory_size_v2', None)
    row['engine_device_memory_mib'] = (size if size is not None else engine.device_memory_size) / MIB
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError('TensorRT execution context creation failed')
    mark('context')
    io_bytes, keep = 0, []
    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    if a.runtime == 'torch':
        dtypes = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int32: torch.int32,
                  trt.int8: torch.int8, trt.bool: torch.bool}
        if hasattr(trt, 'int64'):
            dtypes[trt.int64] = torch.int64
        for name in names:
            t = torch.zeros(tuple(engine.get_tensor_shape(name)), dtype=dtypes[engine.get_tensor_dtype(name)],
                            device='cuda')
            keep.append(t)
            io_bytes += t.numel() * t.element_size()
            context.set_tensor_address(name, int(t.data_ptr()))
        stream = torch.cuda.Stream()
        handle = stream.cuda_stream

        def sync():
            stream.synchronize()
    else:
        import numpy as np
        for name in names:
            shape = tuple(engine.get_tensor_shape(name))
            nbytes = int(np.prod(shape)) * trt.nptype(engine.get_tensor_dtype(name))().itemsize
            err, ptr = cudart.cudaMalloc(nbytes)
            if err != cudart.cudaError_t.cudaSuccess:
                raise RuntimeError(f'cudaMalloc failed: {err}')
            cudart.cudaMemset(ptr, 0, nbytes)
            keep.append(ptr)
            io_bytes += nbytes
            context.set_tensor_address(name, int(ptr))
        err, handle = cudart.cudaStreamCreate()

        def sync():
            cudart.cudaStreamSynchronize(handle)
    mark('io_buffers')
    row['io_mib'] = io_bytes / MIB
    peak, stop = [read()], threading.Event()

    def poll():
        while not stop.is_set():
            peak.append(read())
            time.sleep(0.005)
    thread = threading.Thread(target=poll, daemon=True)
    thread.start()
    for _ in range(a.warmup + a.repeats):
        if not context.execute_async_v3(int(handle)):
            raise RuntimeError('execute_async_v3 failed')
        sync()
    stop.set()
    thread.join()
    peak.append(read())
    row['phases']['inference'] = max(peak)
    row['samples'] = len(peak)
    row['status'] = 'measured'
    print('MEMORY_PROBE_ROW ' + json.dumps(row), flush=True)


def deltas(phases):
    out, previous = {}, 0.0
    for name in PHASES:
        if name in phases:
            out[name] = phases[name] - previous
            previous = phases[name]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--engine', help=argparse.SUPPRESS)
    p.add_argument('--runtime', choices=RUNTIMES, default='torch')
    p.add_argument('--runs', nargs='+', help='run directory names under outputs/rtdetr_vs_yolo26, e.g. KDG18_s42')
    p.add_argument('--precisions', nargs='+', default=['int8', 'fp16', 'fp32'], choices=['int8', 'fp16', 'fp32'])
    p.add_argument('--loading', nargs='+', default=list(LOADING), choices=LOADING)
    p.add_argument('--runtimes', nargs='+', default=list(RUNTIMES), choices=RUNTIMES)
    p.add_argument('--repeats', type=int, default=100)
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--output')
    a = p.parse_args()
    if a.child:
        return child(a)
    import common
    if not a.runs or not a.output:
        raise SystemExit('--runs and --output are required')
    out = common.resolve(a.output)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} is not empty')
    out.mkdir(parents=True, exist_ok=True)
    environment = common.environment_record()  # once, before any child: never inside the measured loop
    rows = []

    def persist():
        """probe.json and memory.csv always cover the same rows, skipped ones included (#174)."""
        common.save_json(out / 'probe.json', {'rows': rows, 'environment': environment})
        write_csv(out / 'memory.csv', rows)

    try:
        import cuda.cudart  # noqa: F401
        have_cudart = True
    except Exception:
        have_cudart = False
    persist()
    for run in a.runs:
        quant = common.resolve('outputs/rtdetr_vs_yolo26') / run / 'quant'
        for precision in a.precisions:
            engine = quant / f'{precision}.engine'
            build = quant / f'{precision}_build.json'
            for runtime in a.runtimes:
                for loading in a.loading:
                    row = {'run': run, 'precision': precision, 'runtime': runtime, 'loading': loading,
                           'engine': str(engine)}
                    if not engine.is_file():
                        row['status'] = 'no engine'
                    elif build.is_file() and json.loads(build.read_text()).get('engine_sha256') != common.sha256(engine):
                        row['status'] = 'engine differs from its build record'
                    elif runtime == 'cudart' and not have_cudart:
                        row['status'] = 'cuda-python not installed'
                    else:
                        row = measure(a, row, engine, runtime, loading)
                    rows.append(row)
                    persist()
                    print('MEMORY_PROBE', run, precision, runtime, loading, row['status'],
                          json.dumps({k: round(v, 1) for k, v in row.get('phases', {}).items()}), flush=True)
                    if row['status'] not in EXPECTED_STATUS:
                        raise SystemExit(f"memory-probe stopped at {run} {precision} {runtime} {loading}: "
                                         f"{row['status']} (rows so far saved in {out})")
    persist()
    print('MEMORY_PROBE_DONE', out, flush=True)


EXPECTED_STATUS = ('measured', 'no engine', 'cuda-python not installed')
CSV_FIELDS = ['run', 'precision', 'runtime', 'loading', 'status', *PHASES, *[f'd_{x}' for x in PHASES],
              'engine_file_mib', 'engine_device_memory_mib', 'io_mib']


def measure(a, row, engine, runtime, loading):
    """One fresh child process; a non-zero return code or a missing result row is the row's status."""
    env = dict(os.environ)  # inherit: whatever run.sh's quant environment set (or nothing)
    if loading != 'inherit':
        env['CUDA_MODULE_LOADING'] = loading
    done = subprocess.run([sys.executable, '-u', __file__, '--child', '--engine', str(engine),
                           '--runtime', runtime, '--repeats', str(a.repeats), '--warmup', str(a.warmup)],
                          env=env, capture_output=True, text=True, cwd=str(HERE))
    line = next((x for x in done.stdout.splitlines() if x.startswith('MEMORY_PROBE_ROW ')), None)
    if done.returncode != 0 or line is None:
        return {**row, 'status': f'child rc {done.returncode}', 'stderr_tail': done.stderr.strip().splitlines()[-15:]}
    measured = json.loads(line[len('MEMORY_PROBE_ROW '):])
    return {**row, **measured, 'deltas': deltas(measured['phases'])}


def write_csv(path, rows):
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow({'run': r['run'], 'precision': r['precision'], 'runtime': r['runtime'],
                             'loading': r['loading'], 'status': r.get('status'),
                             **{x: r.get('phases', {}).get(x) for x in PHASES},
                             **{f'd_{x}': r.get('deltas', {}).get(x) for x in PHASES},
                             **{k: r.get(k) for k in ('engine_file_mib', 'engine_device_memory_mib', 'io_mib')}})


if __name__ == '__main__':
    main()
