#!/usr/bin/env python
"""Unified accuracy and explicitly scoped backend latency/memory measurements.

Pure execution uses preloaded device I/O. Transfer timing includes H2D, execution
and D2H. Accuracy-pass timing also includes decode, preprocessing and COCO
postprocessing. All GPU operations finish before wall-clock timing ends.
Loading memory is distinct from inference peaks. NVML polls only this PID;
PyTorch allocator counters exclude ORT/TRT's own allocations.

--input-fake-quant (ONNX Runtime FP32 only, #186) rounds the preprocessed image to INT8 levels before inference:
int8-unsigned as TensorRT does for a [0, 1] input (symmetric, amax from the plain INT8 cache: 128 levels on [0, 1]),
int8-signed after mapping it to [-1, 1] (255 levels on [0, 1]), none for the plain FP32 reference on any split.
These runs skip the FP32 verification; files carry an _inq-<mode> suffix.

--onnx-variant TAG (ONNX Runtime FP32 only, #187) evaluates <run>/quant/TAG.onnx, e.g. stemfq-w from
quant/stem_fakequant.py, instead of the verified export; allows --split test, skips the FP32 verification, and its
files carry the tag.

--preprocess (RT-DETR, TensorRT only) swaps the training transform for a deployment variant of
quant/pipeline.py; its files carry a _pre-<variant> suffix, so the default results are never replaced.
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
from performance_metrics import GpuMemoryMonitor, latency_summary, measure_calls  # noqa: E402
from quant import pipeline  # noqa: E402
from quant import precision_segments  # noqa: E402
from quant import gray_split  # noqa: E402
from quant.fp32_verification import (DEFAULT_CLASS_TOLERANCE, DEFAULT_RECALL_TOLERANCE,  # noqa: E402
                                     DEFAULT_TOLERANCE, require_qat_engine, require_verified_engine,
                                     verify_fp32)


class OnnxRuntimeBackend:
    def __init__(self, onnx_path, device, cuda_options=None, session_options=None):
        import onnxruntime as ort
        self.ort = ort
        self.device = str(device)
        self.cuda = self.device.startswith('cuda')
        self.device_id = int(self.device.split(':')[1]) if ':' in self.device else 0
        # Optional CUDA EP settings for diagnostics and strict validation.
        providers = [('CUDAExecutionProvider', {'device_id': self.device_id, **(cuda_options or {})}),
                     'CPUExecutionProvider'] if self.cuda else ['CPUExecutionProvider']
        if self.cuda and 'CUDAExecutionProvider' not in ort.get_available_providers():
            raise RuntimeError('CUDA ORT requested but CUDAExecutionProvider is unavailable')
        options = {} if session_options is None else {"sess_options": session_options}
        self.session = ort.InferenceSession(str(onnx_path), providers=providers, **options)
        self.providers = self.session.get_providers()
        if self.cuda and 'CUDAExecutionProvider' not in self.providers:
            raise RuntimeError('ORT fell back to CPU; refusing to label CPU measurements as CUDA')
        self.input = self.session.get_inputs()[0].name
        self.outputs = [o.name for o in self.session.get_outputs()]
        self.torch = None
        self.binding = None

    def __call__(self, x):
        # CPU NumPy outputs force session.run to finish, including device-to-host copies.
        return dict(zip(self.outputs, self.session.run(self.outputs, {self.input: x})))

    def prepare_input(self, x):
        # Fixed input/output shapes: preload the input and preallocate device outputs once, so pure
        # execution excludes H2D/D2H. The output OrtValues are created and owned here: the ones from
        # IOBinding.get_outputs() in ORT 1.18 point into a temporary vector that is freed right away,
        # and rebinding them corrupted memory (shape verification errors, segfaults).
        reference = self.session.run(self.outputs, {self.input: x})
        kind = 'cuda' if self.cuda else 'cpu'
        self.binding = self.session.io_binding()
        self.input_value = self.ort.OrtValue.ortvalue_from_numpy(x, kind, self.device_id)
        self.binding.bind_ortvalue_input(self.input, self.input_value)
        self.output_values = [self.ort.OrtValue.ortvalue_from_shape_and_type(r.shape, r.dtype.type, kind, self.device_id)
                              for r in reference]
        for name, value in zip(self.outputs, self.output_values):
            self.binding.bind_ortvalue_output(name, value)
        self.binding.synchronize_inputs()
        self.session.run_with_iobinding(self.binding)
        self.binding.synchronize_outputs()
        for name, value, r in zip(self.outputs, self.output_values, reference):
            if tuple(value.shape()) != r.shape:
                raise RuntimeError(f'I/O binding output {name} has shape {value.shape()}, session.run gave {r.shape}')

    def synchronize(self):
        if self.binding is not None:
            self.binding.synchronize_outputs()

    def execute_only(self):
        if self.binding is None:
            raise RuntimeError('prepare_input must preload input before pure execution')
        self.session.run_with_iobinding(self.binding)
        self.binding.synchronize_outputs()


class TensorRTBackend:
    def __init__(self, engine_path, device='cuda'):
        import tensorrt as trt
        import torch
        self.torch = torch
        self.device = str(device)
        if not self.device.startswith('cuda') or not torch.cuda.is_available():
            raise RuntimeError('TensorRT measurements require a CUDA device')
        if self.device == 'cuda':
            self.device = 'cuda:0'
        torch.cuda.set_device(torch.device(self.device))
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
        if self.engine is None:
            raise RuntimeError('TensorRT engine deserialization failed')
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError('TensorRT execution context creation failed')
        dtypes = {trt.float32: torch.float32, trt.float16: torch.float16,
                  trt.int32: torch.int32, trt.int8: torch.int8, trt.bool: torch.bool}
        if hasattr(trt, 'int64'):
            dtypes[trt.int64] = torch.int64
        self.buffers, self.inputs, self.outputs = {}, [], []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            if any(d < 0 for d in shape):
                raise ValueError('Pure latency requires the fixed batch-one export, not dynamic shapes')
            tensor = torch.empty(shape, dtype=dtypes[self.engine.get_tensor_dtype(name)], device=self.device)
            self.buffers[name] = tensor
            self.context.set_tensor_address(name, int(tensor.data_ptr()))
            (self.inputs if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
             else self.outputs).append(name)
        if len(self.inputs) != 1:
            raise ValueError(f'Expected one image input, got {self.inputs}')
        self.stream = torch.cuda.Stream(device=self.device)
        torch.cuda.synchronize(torch.device(self.device))

    def prepare_input(self, x):
        # Copy and execution share a stream; a second stream must not read an unfinished copy.
        with self.torch.cuda.stream(self.stream):
            self.buffers[self.inputs[0]].copy_(self.torch.from_numpy(x), non_blocking=False)
        self.stream.synchronize()

    def synchronize(self):
        self.stream.synchronize()

    def execute_only(self):
        if not self.context.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError('TensorRT execute_async_v3 failed')
        self.stream.synchronize()

    def __call__(self, x):
        self.prepare_input(x)
        self.execute_only()
        with self.torch.cuda.stream(self.stream):
            result = {name: self.buffers[name].float().cpu().numpy()
                      if self.buffers[name].is_floating_point() else
                      self.buffers[name].cpu().numpy() for name in self.outputs}
        self.stream.synchronize()
        return result


def backend_input_name(export):
    """Name of the ONNX graph input (the image), as it appears in the TensorRT calibration cache."""
    import onnx
    model = onnx.load(export['onnx'], load_external_data=False)
    initializers = {t.name for t in model.graph.initializer}
    names = [i.name for i in model.graph.input if i.name not in initializers]
    if len(names) != 1:
        raise SystemExit(f'expected one ONNX input, found {names}')
    return names[0]


def percentile(values, q):
    # Compatibility helper; latency_summary supplies the documented linear P95.
    return float(np.quantile(values, q))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exp')
    p.add_argument('--seed', type=int)
    p.add_argument('--run')
    p.add_argument('--backend', choices=['onnxruntime', 'tensorrt'], required=True)
    p.add_argument('--precision', choices=['fp32', 'fp16', 'int8'], default='fp32')
    p.add_argument('--device', default='cuda')
    p.add_argument('--strict-fp32', action='store_true', help='disable CUDA EP TF32 during complete ONNX validation')
    p.add_argument('--limit', type=int, default=0, help='first N images; never passes full FP32 verification')
    p.add_argument('--split', default='val', help='val, or test for the public datasets (PUBLIC.md; TensorRT only, '
                   'files get a test_ prefix). The ONNX Runtime FP32 verification always uses val')
    p.add_argument('--latency-runs', type=int, default=300)
    p.add_argument('--warmup', type=int, default=50)
    p.add_argument('--fp32-tolerance', type=float, default=DEFAULT_TOLERANCE,
                   help='overall ONNX vs PyTorch metric tolerance, proportion (1e-3 = 0.1 points)')
    p.add_argument('--fp32-recall-tolerance', type=float, default=DEFAULT_RECALL_TOLERANCE,
                   help='overall AR100/AR50@100 tolerance, proportion (2e-3 = 0.2 points)')
    p.add_argument('--fp32-class-tolerance', type=float, default=DEFAULT_CLASS_TOLERANCE,
                   help='per-class tolerance, proportion (1e-2 = 1 point)')
    p.add_argument('--eval-python', default=str(common.ROOT / 'benchmarks/.venv/bin/python'))
    p.add_argument('--preprocess', choices=pipeline.VARIANTS, default=pipeline.DEFAULT_VARIANT,
                   help='RT-DETR deployment preprocessing (TensorRT only); default: the training transform')
    p.add_argument('--engine-variant', help='TensorRT INT8 only: evaluate <run>/quant/int8_<variant>.engine, '
                   'e.g. stemcal-p9999 from build_engine.py --scale-override (#185)')
    p.add_argument('--onnx-variant', help='ONNX Runtime FP32 only: evaluate <run>/quant/<TAG>.onnx (#187)')
    p.add_argument('--input-fake-quant', choices=['none', 'int8-unsigned', 'int8-signed'],
                   help='ONNX Runtime FP32 only: quantize the input image to INT8 levels first (#186); allows --split test')
    p.add_argument('--fp16-segments', nargs='+', default=[], choices=precision_segments.CHOICES,
                   help='TensorRT INT8 only: evaluate the engine built with the same --fp16-segments')
    p.add_argument('--image-domain', help='TensorRT only: read the split\'s images from this other contrast level of '
                   'the dataset (same file names and labels, common.sibling_root), e.g. neu_det_c050 (#191)')
    a = p.parse_args()
    if a.strict_fp32 and (a.backend != 'onnxruntime' or a.precision != 'fp32' or not a.device.startswith('cuda')
                          or a.limit or a.split != 'val' or a.input_fake_quant or a.onnx_variant):
        p.error('--strict-fp32 requires the full, unmodified ONNX CUDA FP32 validation')
    if a.limit < 0 or a.latency_runs < 1 or a.warmup < 0:
        p.error('limit/warmup must be nonnegative and latency-runs positive')
    if a.device == 'cuda':
        # torch.cuda.set_device() (TensorRT backend) rejects a CUDA device without an index (issue #7 v5).
        a.device = 'cuda:0'
    if a.split not in common.SPLITS or a.split == 'train':
        p.error(f'--split must be one of {[s for s in common.SPLITS if s != "train"]} for {common.DATASET}')
    if a.input_fake_quant and (a.backend != 'onnxruntime' or a.precision != 'fp32' or a.limit):
        p.error('--input-fake-quant applies to --backend onnxruntime --precision fp32 on the full split')
    if a.onnx_variant and (a.backend != 'onnxruntime' or a.precision != 'fp32' or a.limit or a.input_fake_quant):
        p.error('--onnx-variant applies to --backend onnxruntime --precision fp32 on the full split, '
                'without --input-fake-quant')
    if a.onnx_variant and not a.onnx_variant.replace('-', '').replace('_', '').isalnum():
        p.error('--onnx-variant is a plain tag')
    if a.split != 'val' and a.backend != 'tensorrt' and not (a.input_fake_quant or a.onnx_variant):
        p.error('ONNX Runtime runs the FP32 verification, which is defined on val; --split test is TensorRT only')
    if a.fp16_segments and (a.backend != 'tensorrt' or a.precision != 'int8'):
        p.error('--fp16-segments selects a mixed-precision TensorRT INT8 engine')
    if a.engine_variant and (a.backend != 'tensorrt' or a.precision != 'int8' or a.fp16_segments):
        p.error('--engine-variant applies to --backend tensorrt --precision int8 without --fp16-segments')
    if a.image_domain and (a.backend != 'tensorrt' or a.limit):
        p.error('--image-domain applies to --backend tensorrt on the full split')
    engine_tag = (f'int8_{a.engine_variant}' if a.engine_variant
                  else precision_segments.artifact_tag(a.precision, a.fp16_segments))
    common.verify_split()
    run = common.resolve(a.run) if a.run else common.run_dir(a.exp, a.seed)
    qdir = run / 'quant'
    export = json.loads((qdir / 'export.json').read_text())
    family = export['family']
    verification = None
    if a.backend == 'tensorrt':
        # TensorRT FP32 separates the backend change from reduced precision; the reference stays PyTorch.
        qat_run = common.explicit_qat(common.experiment(export['experiment']))  # Q/DQ export: no ORT check (#165)
        if qat_run and a.fp16_segments:
            p.error('--fp16-segments applies to calibrated (non-QAT) engines')
        verification = require_qat_engine(run, a.precision) if qat_run else \
            require_verified_engine(run, a.precision, engine_tag)
        engine_path = qdir / f'{engine_tag}.engine'
    else:
        if a.precision != 'fp32':
            p.error('ONNX Runtime pipeline verification uses the FP32 export')
        if a.preprocess != pipeline.DEFAULT_VARIANT:
            p.error('ONNX Runtime FP32 verification uses the training preprocessing; --preprocess is TensorRT only')
        engine_path = qdir / f'{a.onnx_variant}.onnx' if a.onnx_variant else Path(export['onnx'])
        if not engine_path.exists():
            raise SystemExit(f'{engine_path} is missing; write it with quant/stem_fakequant.py')
    if a.onnx_variant:
        engine_tag = a.onnx_variant
    input_amax = None
    if a.input_fake_quant == 'int8-unsigned':
        from quant.build_engine import calibration_cache_key
        key = calibration_cache_key(export, str(common.calibration_list()), common.verify_split(), 'entropy2')
        cache = qdir / f'int8_calibration_{key}.cache'
        if not cache.exists():
            raise SystemExit(f'{cache} is missing: the input amax comes from the plain INT8 calibration cache')
        scales = precision_segments.read_calibration_scales(cache.read_text())
        input_amax = 127.0 * scales[backend_input_name(export)]

    def fake_quant(x):
        if a.input_fake_quant == 'int8-unsigned':
            step = input_amax / 127.0
            return (np.clip(np.round(x / step), -127, 127) * step).astype(np.float32)
        if a.input_fake_quant == 'int8-signed':
            step = 1.0 / 127.0
            return ((np.clip(np.round((2.0 * x - 1.0) / step), -127, 127) * step + 1.0) / 2.0).astype(np.float32)
        return x
    # Separate loading measurements; no inference result uses a loading delta as a peak.
    with GpuMemoryMonitor(a.device) as loading:
        if a.backend == 'tensorrt':
            backend = TensorRTBackend(engine_path, a.device)
        else:
            options = {'use_tf32': 0} if a.strict_fp32 else None
            backend = OnnxRuntimeBackend(engine_path, a.device, cuda_options=options)
            if a.strict_fp32:
                cuda = backend.session.get_provider_options().get('CUDAExecutionProvider', {})
                if cuda.get('use_tf32') != '0':
                    raise RuntimeError('ONNX Runtime did not confirm TF32 was disabled')
    gt = json.loads(common.annotation_path(a.split).read_text())
    images = sorted(gt['images'], key=lambda x: x['id'])
    if a.limit:
        images = images[:a.limit]
    if not images:
        raise ValueError('Validation set is empty')
    capture = None
    if a.backend == 'onnxruntime' and not a.limit and export.get('experiment', '').startswith('PA18-'):
        from quant.pa18_replay import PROBE_IDS, ProbeCapture
        capture = ProbeCapture(qdir, export, backend, images)
    try:
        _, _, preprocess = pipeline.steps(family, a.preprocess)
    except ValueError as error:
        p.error(str(error))
    image_root = common.DATA_ROOT / 'images' / a.split
    image_domain = None
    if a.image_domain:
        domain_root, image_domain = common.sibling_root(a.image_domain, a.split)
        image_root = domain_root / 'images' / a.split
    if (a.onnx_variant or a.engine_variant) in gray_split.TAGS:
        if a.preprocess != pipeline.DEFAULT_VARIANT:
            p.error('gray-split requires default RGB preprocessing')
        gray_split.require_grayscale(image_root / im['file_name'] for im in images)
    first_x, _, _ = preprocess(image_root / images[0]['file_name'])
    for _ in range(a.warmup):
        backend(first_x)
    results, ids, end_to_end = [], [], []
    with GpuMemoryMonitor(a.device, torch_module=backend.torch,
                          allocator_scope='PyTorch I/O buffers only; TRT engine/context allocations excluded') as accuracy_memory:
        for n, info in enumerate(images, 1):
            t = time.perf_counter()
            x, meta, (w, h) = preprocess(image_root / info['file_name'])
            if (w, h) != (info['width'], info['height']):
                raise ValueError(f"{info['file_name']} decodes to {(w, h)}, COCO says {(info['width'], info['height'])}")
            x = fake_quant(x)
            probe = x.copy() if capture and info['id'] in PROBE_IDS else None
            outputs = backend(x)
            detections = pipeline.postprocess(family, outputs, meta, w, h, info['id'])
            results.extend(detections)
            end_to_end.append((time.perf_counter() - t) * 1000)
            if probe is not None:
                capture.save(info['id'], probe, meta, (w, h), outputs, detections)
            ids.append(info['id'])
            if n % 50 == 0:
                print('BACKEND_EVAL', n, len(images), flush=True)
    if capture:
        capture.finish()
    tag = (f'{a.backend}_{engine_tag}' + pipeline.variant_tag(a.preprocess) + (f'_first{a.limit}' if a.limit else '')
           + (f'_inq-{a.input_fake_quant}' if a.input_fake_quant else '')
           + (f'_img-{a.image_domain}' if a.image_domain else ''))
    if a.split != 'val':
        tag = f'{a.split}_{tag}'
    pred_path = qdir / f'{tag}_predictions.json'
    strict = {'tf32': False, 'batch_size': 1} if a.strict_fp32 else {}
    common.save_json(pred_path, {**strict, 'ids': ids, 'results': results, 'backend': a.backend,
                               'precision': a.precision, 'engine_tag': engine_tag, 'fp16_segments': a.fp16_segments,
                               'preprocess': a.preprocess, 'split': a.split,
                               'input_fake_quant': a.input_fake_quant, 'input_amax': input_amax,
                               'image_domain': image_domain,
                               'engine': str(engine_path),
                               'engine_sha256': common.sha256(engine_path)})
    metric_path = qdir / f'{tag}_metrics.json'
    cmd = [a.eval_python, str(common.HERE / 'unified_eval.py'), '--predictions', str(pred_path), '--output', str(metric_path),
           '--split', a.split]
    if a.limit:
        cmd.append('--fast')
    subprocess.run(cmd, check=True)
    if a.backend == 'onnxruntime' and not (a.input_fake_quant or a.onnx_variant):
        verification = verify_fp32(run, metric_path, engine_path,
                                   full_validation=not bool(a.limit), tolerance=a.fp32_tolerance,
                                   recall_tolerance=a.fp32_recall_tolerance,
                                   class_tolerance=a.fp32_class_tolerance)
    # Preload once. Pure execution excludes both input and output transfers.
    backend.prepare_input(first_x)
    pure = measure_calls(backend.execute_only, warmup=a.warmup, runs=a.latency_runs,
                         synchronize=backend.synchronize, device=a.device,
                         torch_module=backend.torch,
                         scope='preloaded device I/O -> engine execution and synchronization; excludes H2D/D2H and preprocessing',
                         allocator_scope='PyTorch TRT I/O buffers only; excludes engine/context allocations')
    transfer = measure_calls(lambda: backend(first_x), warmup=a.warmup, runs=a.latency_runs,
                             device=a.device, torch_module=backend.torch,
                             scope=('preprocessed NumPy input -> H2D + inference + D2H NumPy outputs; no decode/pre/postprocess'
                                    if a.device.startswith('cuda') else
                                    'preprocessed NumPy input -> CPU inference -> NumPy outputs; no H2D/D2H or decode/pre/postprocess'),
                             allocator_scope='PyTorch TRT I/O/transfer buffers only; excludes engine/context allocations')
    end = latency_summary(end_to_end, warmup=a.warmup,
                          scope='validation accuracy pass: disk read/decode + preprocess + H2D + inference + D2H + COCO postprocess')
    end.update(images=len(images), memory=accuracy_memory.result,
               note='Different validation images; accuracy-pass timing, not repeated one-image steady-state timing')
    phase_memory = [item['memory']['nvml_process']['peak_mib'] for item in [pure, transfer, end]]
    phase_memory = [item for item in phase_memory if item is not None]
    latency = {'backend': a.backend, 'precision': a.precision, 'engine_tag': engine_tag, 'preprocess': a.preprocess,
               'split': a.split, 'image_domain': image_domain,
               'device': a.device,
               'engine': str(engine_path), 'engine_sha256': common.sha256(engine_path),
               'engine_mb': Path(engine_path).stat().st_size / 2 ** 20,
               'providers': getattr(backend, 'providers', None), 'fp32_verification': verification,
               'execute_only_ms': pure, 'transfer_inclusive_ms': transfer, 'end_to_end_ms': end,
               'loading_memory': loading.result,
               'gpu_memory_mb': max(phase_memory) if phase_memory else None,
               'gpu_memory_mb_definition': 'compatibility alias: maximum sampled NVML memory of this PID during inference phases; MiB, not engine-load delta',
               'memory_note': 'NVML peaks are sampled lower bounds; allocator metrics exclude non-PyTorch allocations; CPU memory fields are null',
               'environment': common.environment_record()}
    common.save_json(qdir / f'{tag}_latency.json', latency)
    print('BACKEND_DONE', metric_path, json.dumps({'execute_fps': pure['fps'],
                                                'transfer_fps': transfer['fps'],
                                                'gpu_memory_mb': latency['gpu_memory_mb']}))


if __name__ == '__main__':
    main()
