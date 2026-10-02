#!/usr/bin/env python
"""Score an exported model on the validation set with the unified evaluator (doc 7.2, 7.3).

    python quant/evaluate_backend.py --exp A1 --seed 42 --backend tensorrt --precision fp16
    python quant/evaluate_backend.py --exp A1 --seed 42 --backend tensorrt --precision int8
    python quant/evaluate_backend.py --exp A1 --seed 42 --backend onnxruntime   # FP32 pipeline check

Every backend uses quant/pipeline.py for pre/post-processing, so the ONNX Runtime FP32 number must
match the PyTorch number of predict_*.py (eval/last_metrics.json) up to rounding; if it does not,
the difference is in the pipeline, not in quantisation. The same engine file is used for accuracy
and latency. Latency (reference only): batch 1, 50 warm-up runs, mean and P95 of (a) engine
execution alone and (b) preprocess + execution + postprocess. GPU memory: device memory taken by
deserialising the engine and creating its execution context, plus I/O buffers.
Writes <run>/quant/<backend>_<precision>_{predictions,metrics,latency}.json.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
from quant import pipeline  # noqa: E402


class OnnxRuntimeBackend:
    def __init__(self, onnx_path, device):
        import onnxruntime as ort
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if device == 'cuda' else ['CPUExecutionProvider']
        self.session = ort.InferenceSession(str(onnx_path), providers=providers)
        self.input = self.session.get_inputs()[0].name
        self.outputs = [o.name for o in self.session.get_outputs()]
        self.memory_mb = None

    def __call__(self, x):
        return dict(zip(self.outputs, self.session.run(self.outputs, {self.input: x})))

    def execute_only(self, x):
        self.session.run(self.outputs, {self.input: x})


class TensorRTBackend:
    def __init__(self, engine_path):
        import tensorrt as trt
        import torch
        self.torch = torch
        free_before = torch.cuda.mem_get_info()[0]
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(Path(engine_path).read_bytes())
        self.context = self.engine.create_execution_context()
        dtypes = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int32: torch.int32,
                  trt.int8: torch.int8, trt.bool: torch.bool}
        if hasattr(trt, 'int64'):
            dtypes[trt.int64] = torch.int64
        self.buffers, self.inputs, self.outputs = {}, [], []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            tensor = torch.empty(shape, dtype=dtypes[self.engine.get_tensor_dtype(name)], device='cuda')
            self.buffers[name] = tensor
            self.context.set_tensor_address(name, int(tensor.data_ptr()))
            (self.inputs if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT else self.outputs).append(name)
        assert len(self.inputs) == 1, self.inputs
        self.stream = torch.cuda.Stream()
        torch.cuda.synchronize()
        self.memory_mb = (free_before - torch.cuda.mem_get_info()[0]) / 2 ** 20

    def execute_only(self, x=None):
        if x is not None:
            self.buffers[self.inputs[0]].copy_(self.torch.from_numpy(x))
        self.context.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()

    def __call__(self, x):
        self.execute_only(x)
        return {name: self.buffers[name].float().cpu().numpy() if self.buffers[name].is_floating_point()
                else self.buffers[name].cpu().numpy() for name in self.outputs}


def percentile(values, q):
    values = sorted(values)
    return values[int(q * (len(values) - 1))]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exp')
    p.add_argument('--seed', type=int)
    p.add_argument('--run')
    p.add_argument('--backend', choices=['onnxruntime', 'tensorrt'], required=True)
    p.add_argument('--precision', choices=['fp32', 'fp16', 'int8'], default='fp32')
    p.add_argument('--device', default='cuda')
    p.add_argument('--limit', type=int, default=0, help='first N images only (pipeline smoke test)')
    p.add_argument('--latency-runs', type=int, default=300)
    p.add_argument('--eval-python', default=str(common.ROOT / 'benchmarks/.venv/bin/python'),
                   help='Python with pycocotools for unified_eval.py')
    a = p.parse_args()
    run = common.resolve(a.run) if a.run else common.run_dir(a.exp, a.seed)
    qdir = run / 'quant'
    export = json.loads((qdir / 'export.json').read_text())
    family = export['family']
    if a.backend == 'tensorrt':
        if a.precision == 'fp32':
            raise SystemExit('Build fp16/int8 engines; the FP32 column is the PyTorch number')
        engine_path = qdir / f'{a.precision}.engine'
        backend = TensorRTBackend(engine_path)
    else:
        engine_path = Path(export['onnx'])
        backend = OnnxRuntimeBackend(engine_path, a.device)
    gt = json.loads(common.annotation_path('val').read_text())
    images = sorted(gt['images'], key=lambda x: x['id'])
    if a.limit:
        images = images[:a.limit]
    preprocess = pipeline.PREPROCESS[family]
    results, ids, end_to_end = [], [], []
    for n, info in enumerate(images, 1):
        t = time.perf_counter()
        x, meta, (w, h) = preprocess(common.DATA_ROOT / 'images/val' / info['file_name'])
        if (w, h) != (info['width'], info['height']):
            raise SystemExit(f"{info['file_name']} decodes to {(w, h)}, COCO says {(info['width'], info['height'])}")
        outputs = backend(x)
        results.extend(pipeline.postprocess(family, outputs, meta, w, h, info['id']))
        end_to_end.append((time.perf_counter() - t) * 1000)
        ids.append(info['id'])
        if n % 50 == 0:
            print('BACKEND_EVAL', n, len(images), flush=True)
    tag = f'{a.backend}_{a.precision}' + (f'_first{a.limit}' if a.limit else '')
    pred_path = qdir / f'{tag}_predictions.json'
    pred_path.write_text(json.dumps({'ids': ids, 'results': results, 'backend': a.backend, 'precision': a.precision,
                                     'engine': str(engine_path)}))
    metric_path = qdir / f'{tag}_metrics.json'
    cmd = [a.eval_python, str(common.HERE / 'unified_eval.py'), '--predictions', str(pred_path), '--output', str(metric_path)]
    if a.limit:
        cmd.append('--fast')
    subprocess.run(cmd, check=True)
    # Latency on the same engine file (reference only).
    x, _, _ = preprocess(common.DATA_ROOT / 'images/val' / images[0]['file_name'])
    for _ in range(50):
        backend.execute_only(x)
    exec_ms = []
    for _ in range(a.latency_runs):
        t = time.perf_counter()
        backend.execute_only(x)
        exec_ms.append((time.perf_counter() - t) * 1000)
    latency = {'backend': a.backend, 'precision': a.precision, 'engine': str(engine_path),
               'engine_mb': Path(engine_path).stat().st_size / 2 ** 20, 'gpu_memory_mb': backend.memory_mb,
               'execute_only_ms': {'mean': float(np.mean(exec_ms)), 'p95': percentile(exec_ms, 0.95), 'runs': len(exec_ms),
                                   'note': 'TensorRT: host->device copy of the input + execution; ORT: session.run'},
               'end_to_end_ms': {'mean': float(np.mean(end_to_end[5:] or end_to_end)),
                                 'p95': percentile(end_to_end[5:] or end_to_end, 0.95), 'images': len(end_to_end),
                                 'note': 'decode + preprocess + inference + postprocess, measured during the accuracy pass'},
               'environment': common.environment_record()}
    common.save_json(qdir / f'{tag}_latency.json', latency)
    print('BACKEND_DONE', metric_path, json.dumps({k: latency[k] for k in ['engine_mb', 'gpu_memory_mb']}))


if __name__ == '__main__':
    main()
