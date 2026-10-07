#!/usr/bin/env python
"""Benchmark a trained six-class checkpoint in an isolated, otherwise idle GPU process.

Run with the experiment family's existing Python environment, e.g.:
  python rtdetr_vs_yolo26/benchmark_run.py --exp A1 --seed 42
  python rtdetr_vs_yolo26/benchmark_run.py --run /path/to/A3_s42 --precision fp16

FP32 is the required comparison. Optional fp16 uses CUDA autocast with FP32 weights;
it is a performance supplement, not an accuracy result or a claim of FP16 AP equivalence.
Pure forward excludes postprocessing and transfers for both families. The pipeline starts
from a decoded original image in RAM and includes CPU resize/tensor preparation, H2D,
model forward, D2H and original-coordinate COCO postprocessing. File I/O/decode is excluded.
The model stays unfused and undeployed, exactly as loaded from the checkpoint.
"""
import argparse
import contextlib
import csv
import json
import os
import threading
from pathlib import Path

import common
from performance_metrics import GpuMemoryMonitor, measure_calls


def checkpoint_path(run, family, selection):
    if family not in ('rtdetr', 'yolo'):
        raise ValueError(f'Unsupported model family {family}')
    paths = ({'last': 'checkpoint.pth', 'best': 'best.pth'} if family == 'rtdetr'
             else {'last': 'weights/last.pt', 'best': 'weights/best.pt'})
    return Path(run) / paths[selection] if selection in paths else Path(selection).resolve()


def sample_indices(total, count):
    """Deterministically spread RAM-cached originals across the validation split."""
    if total < 1 or count < 1:
        raise ValueError('Validation images and requested samples must be positive')
    count = min(total, count)
    if count == 1:
        return [0]
    return [round(i * (total - 1) / (count - 1)) for i in range(count)]


def validate_identity(meta, fingerprint, exp_id=None, seed=None):
    exp = meta['experiment']
    if exp['family'] not in ('rtdetr', 'yolo'):
        raise ValueError('Only RT-DETR and YOLO comparison checkpoints are supported')
    if exp_id is not None and exp_id != exp['id']:
        raise ValueError('Requested experiment differs from run metadata')
    if seed is not None and seed != meta['seed']:
        raise ValueError('Requested seed differs from run metadata')
    if meta.get('split_fingerprint') != fingerprint:
        raise ValueError('Run data fingerprint differs from the verified six-class weld split')
    return exp


def validate_completion(report, family):
    expected = 'success' if family == 'rtdetr' else 'completed'
    if report.get('status') != expected or report.get('training_completed') is not True:
        raise ValueError('Formal benchmark requires a successfully completed training report')


def validate_rtdetr_checkpoint_config(checkpoint_config, run_config, meta):
    for key in ['seed', 'model', 'classes', 'num_classes', 'dataset_root', 'annotations_sha256',
                'native_config_sha256', 'size', 'comparison']:
        if key not in checkpoint_config or checkpoint_config[key] != run_config.get(key):
            raise ValueError(f'RT-DETR checkpoint configuration differs from run: {key}')
    if checkpoint_config['seed'] != meta['seed'] or checkpoint_config['classes'] != common.CLASSES:
        raise ValueError('RT-DETR checkpoint identity differs from the six-class run')
    if checkpoint_config['dataset_root'] != str(common.DATA_ROOT):
        raise ValueError('RT-DETR checkpoint was trained on another dataset root')


def validate_yolo_checkpoint_args(train_args, meta, actual_scale, allow_incomplete):
    if train_args.get('seed') != meta['seed']:
        raise ValueError('YOLO checkpoint seed differs from the run identity')
    if actual_scale != meta['experiment']['scale']:
        raise ValueError('YOLO checkpoint architecture scale differs from the experiment')
    if int(train_args.get('imgsz', 0)) != common.INPUT_SIZE:
        raise ValueError('YOLO checkpoint input size differs from 1280')
    if not allow_incomplete:
        if Path(train_args.get('data', '')).resolve() != (common.DATA_ROOT / 'data.yaml').resolve():
            raise ValueError('YOLO checkpoint was trained on another dataset')
        if int(train_args.get('epochs', 0)) != int(meta['epochs']):
            raise ValueError('YOLO checkpoint planned epochs differ from the experiment')


def to_cpu(value, torch):
    """Transfer all prediction tensors, with no retained GPU result across timed calls."""
    if torch.is_tensor(value):
        result = value.detach().cpu()
        return result.float() if result.is_floating_point() else result
    if isinstance(value, dict):
        return {key: to_cpu(item, torch) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(to_cpu(item, torch) for item in value)
    if isinstance(value, list):
        return [to_cpu(item, torch) for item in value]
    return value


def yolo_detections(raw):
    """The YOLO26 end-to-end eval head returns detections or (detections, auxiliaries)."""
    detections = raw[0] if isinstance(raw, (tuple, list)) else raw
    if not hasattr(detections, 'ndim') or detections.ndim != 3 or detections.shape[-1] != 6:
        raise ValueError('Expected YOLO26 end-to-end [batch, detections, 6] xyxy/conf/class output')
    return detections


class IdleGpuGuard:
    """Reject other compute processes, including those appearing during measurements.

    All physical GPUs are checked to avoid guessing CUDA_VISIBLE_DEVICES mappings.
    Display/graphics-only processes are recorded separately by the memory helper but
    are not called competing training jobs. No process is signalled or changed.
    """
    def __init__(self, cuda, interval=0.1):
        self.cuda, self.interval = cuda, interval
        self.stop = threading.Event()
        self.other_pids = set()
        self.error = None
        self.thread = None
        self.checks = 0

    def check(self):
        if not self.cuda:
            return
        try:
            for handle in self.handles:
                for process in self.nvml.nvmlDeviceGetComputeRunningProcesses(handle):
                    if process.pid != os.getpid():
                        self.other_pids.add(int(process.pid))
            self.checks += 1
        except Exception as error:
            self.error = str(error)

    def poll(self):
        while not self.stop.wait(self.interval):
            self.check()

    def __enter__(self):
        if self.cuda:
            import pynvml
            self.nvml = pynvml
            pynvml.nvmlInit()
            self.handles = [pynvml.nvmlDeviceGetHandleByIndex(i)
                            for i in range(pynvml.nvmlDeviceGetCount())]
            self.check()
            self.require_idle()
            self.thread = threading.Thread(target=self.poll, daemon=True)
            self.thread.start()
        return self

    def require_idle(self):
        if self.error:
            raise RuntimeError(f'Cannot verify GPU compute isolation: {self.error}')
        if self.other_pids:
            raise RuntimeError(f'GPU benchmark contaminated by other compute PIDs: {sorted(self.other_pids)}')

    def __exit__(self, *_):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=2)
        self.check()

    def record(self):
        return {'policy': 'no other compute PID across all physical GPUs, polled every 100 ms',
                'valid': not self.error and not self.other_pids, 'checks': self.checks,
                'other_compute_pids': sorted(self.other_pids), 'error': self.error,
                'limit': 'brief activity between polls and graphics-only GPU work are not excluded'}


def load_model(run, meta, weights, allow_incomplete):
    import torch
    exp = meta['experiment']
    if exp['family'] == 'rtdetr':
        import rtdetr_lib
        model, post, args, cfg, actual_exp = rtdetr_lib.build_from_run(run)
        if actual_exp['id'] != exp['id'] or cfg['seed'] != meta['seed']:
            raise ValueError('RT-DETR config and run identity differ')
        if int(cfg['size']) != common.INPUT_SIZE:
            raise ValueError('Comparison benchmark requires 1280 input')
        ck = torch.load(weights, map_location='cpu')
        validate_rtdetr_checkpoint_config(ck.get('config', {}), cfg, meta)
        if common.sha256(run / 'experiment_config/configs/rtdetr_native.yml') != cfg['native_config_sha256']:
            raise ValueError('Run native config differs from the checkpoint architecture hash')
        for split in ['train', 'val']:
            name = f'instances_{split}.json'
            if cfg['annotations_sha256'].get(name) != common.sha256(common.annotation_path(split)):
                raise ValueError('Checkpoint annotations differ from the current frozen weld dataset')
        epoch = int(ck['epoch']) + 1
        if not allow_incomplete and (ck.get('evaluation_pending') or
                (weights.name == 'checkpoint.pth' and epoch != int(cfg['epochs']))):
            raise ValueError('Checkpoint is incomplete or has pending validation')
        model.load_state_dict(ck['ema'], strict=True)
        del ck
        return model.float().eval(), post['bbox'].float().cpu().eval(), epoch
    from ultralytics import YOLO
    yolo = YOLO(str(weights))
    validate_yolo_checkpoint_args(yolo.ckpt.get('train_args', {}), meta,
                                  yolo.model.yaml.get('scale'), allow_incomplete)
    names = [yolo.names[k] for k in sorted(yolo.names)]
    if names != common.CLASSES:
        raise ValueError(f'Checkpoint classes {names} differ from the six weld classes')
    if not bool(getattr(yolo.model.model[-1], 'end2end', False)):
        raise ValueError('Benchmark requires the YOLO26 end-to-end head')
    results = run / 'results.csv'
    with results.open(newline='') as handle:
        epochs = len(list(csv.DictReader(handle)))
    if not allow_incomplete and epochs != int(meta['epochs']):
        raise ValueError('YOLO run has not completed the planned epochs')
    return yolo.model.float().eval(), None, None


def make_adapter(exp, model, post, infos, device, precision):
    import torch
    originals, records = [], []
    if exp['family'] == 'rtdetr':
        from PIL import Image
        from torchvision.transforms import functional as TF
        import rtdetr_lib
        for info in infos:
            path = common.DATA_ROOT / 'images/val' / info['file_name']
            with Image.open(path) as image:
                original = image.convert('RGB')
            if original.size != (info['width'], info['height']):
                raise ValueError(f'Image size differs from COCO: {path}')
            originals.append(original)

        def prepare(index):
            original = originals[index]
            w, h = original.size
            if exp['resize'] == 'letterbox':
                nw, nh, px, py = rtdetr_lib.letterbox_geometry(w, h, common.INPUT_SIZE)
                image = Image.new('RGB', (common.INPUT_SIZE, common.INPUT_SIZE), (114,) * 3)
                image.paste(original.resize((nw, nh), Image.Resampling.BILINEAR), (px, py))
                geometry = torch.tensor([nw / w, nh / h, px, py], dtype=torch.float32)
            else:
                image = original.resize((common.INPUT_SIZE, common.INPUT_SIZE), Image.Resampling.BILINEAR)
                geometry = None
            tensor = TF.to_tensor(image).unsqueeze(0)
            target = {'image_id': torch.tensor(infos[index]['id']), 'orig_size': torch.tensor([h, w])}
            if geometry is not None:
                target['letterbox'] = geometry
            return tensor, target

        def finish(output, target, index):
            return rtdetr_lib.postprocess_batch(post, output, [target], common.INPUT_SIZE, len(common.CLASSES))
    else:
        import cv2
        import numpy as np
        from ultralytics.data.augment import LetterBox
        from ultralytics.utils import nms, ops
        transform = LetterBox(new_shape=(common.INPUT_SIZE, common.INPUT_SIZE), auto=False)
        for info in infos:
            path = common.DATA_ROOT / 'images/val' / info['file_name']
            original = cv2.imread(str(path))
            if original is None or original.shape[:2] != (info['height'], info['width']):
                raise ValueError(f'Decoded image size differs from COCO: {path}')
            originals.append(original)

        def prepare(index):
            image = transform(image=originals[index])
            tensor = torch.from_numpy(np.ascontiguousarray(image[..., ::-1].transpose(2, 0, 1)))
            return tensor.unsqueeze(0), None

        def finish(output, target, index):
            # D2H has already occurred. The end-to-end head needs confidence filtering,
            # top-300 limiting and original-coordinate scaling, with no NMS.
            predictions = yolo_detections(output)
            detections = nms.non_max_suppression(predictions, conf_thres=0.001, iou_thres=0.7,
                                                  max_det=300, nc=len(common.CLASSES), end2end=True)[0]
            if len(detections):
                detections[:, :4] = ops.scale_boxes((common.INPUT_SIZE, common.INPUT_SIZE),
                                                   detections[:, :4], originals[index].shape[:2])
            return [{'image_id': int(infos[index]['id']), 'category_id': int(row[5]),
                     'bbox': [float(row[0]), float(row[1]), max(0.0, float(row[2] - row[0])),
                              max(0.0, float(row[3] - row[1]))], 'score': float(row[4])}
                    for row in detections]

    for info in infos:
        records.append({'image_id': info['id'], 'file_name': info['file_name'],
                        'height': info['height'], 'width': info['width']})
    def forward(tensor):
        with (torch.autocast(device_type='cuda', dtype=torch.float16) if precision == 'fp16'
              else contextlib.nullcontext()):
            output = model(tensor)
            # Ultralytics' AutoBackend also selects the actual detections from the
            # (detections, auxiliary training outputs) tuple before returning them.
            return yolo_detections(output) if exp['family'] == 'yolo' else output

    def upload(tensor):
        tensor = tensor.to(device)
        # Native Ultralytics preprocess uploads uint8, then casts/normalizes on GPU.
        return tensor.float().div_(255.0) if exp['family'] == 'yolo' else tensor

    cursor = 0
    def pipeline():
        nonlocal cursor
        index = cursor % len(originals)
        cursor += 1
        tensor, target = prepare(index)
        output = forward(upload(tensor))
        return finish(to_cpu(output, torch), target, index)
    return prepare, upload, forward, pipeline, records


def benchmark(a):
    import torch
    import flops
    torch.set_num_threads(a.cpu_threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    fingerprint = common.verify_split()
    run = common.resolve(a.run) if a.run else common.run_dir(a.exp, a.seed)
    meta = json.loads((run / 'comparison_run.json').read_text())
    exp = validate_identity(meta, fingerprint, a.exp, a.seed)
    if meta.get('smoke') and not a.allow_incomplete:
        raise ValueError('Smoke runs cannot be formal performance results')
    training_report = json.loads((run / 'run_report.json').read_text())
    if not a.allow_incomplete:
        validate_completion(training_report, exp['family'])
    weights = checkpoint_path(run, exp['family'], a.weights)
    checkpoint_sha = common.sha256(weights)
    target = torch.device(a.device)
    if target.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable')
    if a.precision == 'fp16' and target.type != 'cuda':
        raise ValueError('Optional fp16 autocast benchmark requires CUDA')
    images = sorted(json.loads(common.annotation_path('val').read_text())['images'], key=lambda x: x['id'])
    infos = [images[i] for i in sample_indices(len(images), a.samples)]
    report = {'schema': 'trained_checkpoint_benchmark_v1', 'run': str(run),
              'experiment': exp['id'], 'family': exp['family'], 'seed': meta['seed'],
              'checkpoint': str(weights), 'checkpoint_sha256': checkpoint_sha,
              'weights_selection': a.weights, 'weights': 'EMA', 'classes': common.CLASSES,
              'split_fingerprint': fingerprint, 'split_manifest_sha256': common.split_manifest_sha256(),
              'input': [1, 3, common.INPUT_SIZE, common.INPUT_SIZE], 'precision': a.precision,
              'execution_precision': ('FP32 model/input; CUDA FP16 autocast' if a.precision == 'fp16' else 'FP32'),
              'accuracy_verification': ('not performed; FP16 performance is supplementary' if a.precision == 'fp16'
                                        else 'accuracy is evaluated separately by the full FP32 COCO evaluator'),
              'model_mode': 'eval, checkpoint parameters, unfused, undeployed',
              'formal': not a.allow_incomplete and not meta.get('smoke', False),
              'device': str(target), 'pipeline_excludes': ['file I/O', 'image decode'],
              'runtime_settings': {'cpu_threads': a.cpu_threads, 'cuda_matmul_allow_tf32': False,
                                   'cudnn_allow_tf32': False, 'cudnn_benchmark': False},
              'run_artifacts_sha256': {str(path.relative_to(run)): common.sha256(path)
                                      for path in [run / 'comparison_run.json', run / 'run_report.json',
                                                   run / 'config.json', run / 'experiment_config/yolo_config.yaml',
                                                   run / 'experiment_config/configs/rtdetr_native.yml']
                                      if path.is_file()},
              'partial_gflops': None, 'total_gflops': None}
    with IdleGpuGuard(target.type == 'cuda') as isolation:
        model, post, epoch = load_model(run, meta, weights, a.allow_incomplete)
        report.update(checkpoint_epoch=epoch, params=sum(p.numel() for p in model.parameters()),
                      checkpoint_size_mib=weights.stat().st_size / 2 ** 20)
        report['params_m'] = report['params'] / 1e6
        if not a.skip_flops:
            flags = [p.requires_grad for p in model.parameters()]
            for p in model.parameters():
                p.requires_grad_(True)
            counted, by_op = flops.count(model, torch.zeros(1, 3, common.INPUT_SIZE, common.INPUT_SIZE))
            for p, flag in zip(model.parameters(), flags):
                p.requires_grad_(flag)
            report.update(partial_gflops=counted / 1e9, partial_gmacs=counted / 2e9,
                          flops_by_op=by_op, flops_scope=flops.FLOP_SCOPE)
        sync = (lambda: torch.cuda.synchronize(target)) if target.type == 'cuda' else None
        with GpuMemoryMonitor(str(target), torch_module=torch if sync else None,
                              allocator_scope='checkpoint model and first preloaded input') as loading:
            model.to(target)
            prepare, upload, forward, pipeline, records = make_adapter(exp, model, post, infos, target, a.precision)
            tensor = upload(prepare(0)[0])
            if sync:
                sync()
        report.update(loading_memory=loading.result, validation_samples=records)
        with torch.inference_mode():
            report['pure_forward'] = measure_calls(lambda: forward(tensor), warmup=a.warmup, runs=a.runs,
                synchronize=sync, device=str(target), torch_module=torch if sync else None,
                scope='batch-1 preloaded GPU/CPU input -> unfused model forward; excludes postprocessing/H2D/D2H',
                allocator_scope='loaded checkpoint model, resident input and forward intermediates')
            report['pipeline'] = measure_calls(pipeline, warmup=a.warmup, runs=a.runs,
                synchronize=sync, device=str(target), torch_module=torch if sync else None,
                scope='RAM-decoded original -> CPU resize/tensor preparation -> H2D/native normalization -> model -> D2H -> original-coordinate COCO detections',
                allocator_scope='loaded checkpoint model, resident benchmark input and pipeline intermediates')
        if common.sha256(weights) != checkpoint_sha:
            raise RuntimeError('Checkpoint changed during benchmark')
    report['isolation'] = isolation.record()
    report['environment'] = common.environment_record()
    out = common.resolve(a.output) if a.output else run / 'performance' / f'{a.weights}_{a.precision}.json'
    common.save_json(out, report)
    isolation.require_idle()
    print('BENCHMARK_WRITTEN', out, flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exp')
    p.add_argument('--seed', type=int)
    p.add_argument('--run')
    p.add_argument('--weights', choices=['last', 'best'], default='last')
    p.add_argument('--precision', choices=['fp32', 'fp16'], default='fp32')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--runs', type=int, default=100)
    p.add_argument('--samples', type=int, default=8)
    p.add_argument('--cpu-threads', type=int, default=4)
    p.add_argument('--output')
    p.add_argument('--skip-flops', action='store_true')
    p.add_argument('--allow-incomplete', action='store_true', help='diagnostic/smoke only; marks report non-formal')
    a = p.parse_args()
    if not a.run and (a.exp is None or a.seed is None):
        p.error('Provide --run or both --exp and --seed')
    if a.runs < 1 or a.warmup < 0 or a.samples < 1 or a.cpu_threads < 1:
        p.error('Runs/samples/CPU threads must be positive and warmup nonnegative')
    benchmark(a)


if __name__ == '__main__':
    main()
