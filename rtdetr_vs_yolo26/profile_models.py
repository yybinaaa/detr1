#!/usr/bin/env python
"""Parameters, FLOPs, weight size and optional GPU latency on one common footing (doc 3.5, 5.2).

    python profile_models.py --exp A1 A2 A3 A4 A5 --output <dir>/profile.json
    python profile_models.py --exp A1 A4 --latency --device cuda

* Params: sum(p.numel()) of the six-class model that is actually trained.
* Partial FLOPs: flops.py, one aten-level counter used for both families, on one 1x3x1280x1280 image in
  eval mode. It reports FLOPs (= 2 x MACs) of matmul/conv/attention; element-wise ops and
  grid_sample (RT-DETR deformable attention) are left out for both. The Ultralytics/thop figure is
  recorded for YOLO only as a cross-check.
* Weight size: bytes of the FP32 state_dict serialised with torch.save.
* Latency (--latency): PyTorch FP32, batch 1, 50 warm-up + 300 timed runs, mean/P95/FPS of the
  model forward (RT-DETR: backbone..decoder + post-processor; YOLO26: end-to-end head). Reference only.

Each model is profiled in its own process (RT-DETR's config registry is global): RT-DETR with
--python-rtdetr (DETR environment), YOLO26 with --python-yolo (YOLO environment).
"""
import argparse
import io
import json
import subprocess
import sys
import types
from pathlib import Path

import common
from performance_metrics import GpuMemoryMonitor, measure_calls


def build_rtdetr(exp):
    sys.path.insert(0, str(common.ROOT / 'rtdetr_pytorch'))
    try:
        import transformers  # noqa: F401  (only the unused RegNet backbone imports it)
    except ImportError:
        stub = types.ModuleType('src.nn.backbone.regnet')
        stub.__all__ = []
        sys.modules['src.nn.backbone.regnet'] = stub
    from src.core import YAMLConfig
    cfg = YAMLConfig(str(common.repo_path(exp['native_config'])))
    model, post = cfg.model, cfg.postprocessor
    assert model.decoder.num_classes == len(common.CLASSES)
    return model, post


def build_yolo(exp):
    import copy
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel
    source = YOLO(str(common.resolve(exp['weights'])))
    model = DetectionModel(cfg=copy.deepcopy(source.model.yaml), nc=len(common.CLASSES), ch=3, verbose=False)
    model.load(source.model.float(), verbose=False)
    thop_gflops = None
    try:
        from ultralytics.utils.torch_utils import get_flops
        thop_gflops = get_flops(model, imgsz=common.INPUT_SIZE)
    except Exception as error:  # cross-check only
        thop_gflops = repr(error)
    return model, thop_gflops


def profile_one(exp_id, latency, device):
    import torch
    import flops as flop_counter
    exp = common.experiment(exp_id)
    torch.manual_seed(0)
    extra = {}
    if exp['family'] == 'rtdetr':
        model, post = build_rtdetr(exp)
        model.eval()
        post.eval()

        def run(x):
            out = model(x)
            return post(out, torch.tensor([[common.INPUT_SIZE] * 2], device=x.device))
    else:
        model, extra['ultralytics_thop_gflops_reported'] = build_yolo(exp)
        model.eval()

        def run(x):
            return model(x)
    params = sum(p.numel() for p in model.parameters())
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    x = torch.rand(1, 3, common.INPUT_SIZE, common.INPUT_SIZE)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    flops, by_op = flop_counter.count(run, x)
    report = {'experiment': exp_id, 'title': exp['title'], 'params': params, 'params_m': params / 1e6,
              'gflops': flops / 1e9, 'gmacs': flops / 2e9, 'partial_gflops': flops / 1e9,
              'total_gflops': None, 'flops_by_op': by_op, 'flops_scope': flop_counter.FLOP_SCOPE,
              'gflops_compatibility_note': 'gflops is a legacy alias of partial_gflops; not verified total GFLOPs',
              'flop_tool': 'rtdetr_vs_yolo26/flops.py (partial aten mm/bmm/conv/sdpa, FLOPs = 2 x MACs)',
              'input': [1, 3, common.INPUT_SIZE, common.INPUT_SIZE],
              'fp32_state_dict_mb': buffer.getbuffer().nbytes / 2 ** 20, **extra}
    if latency:
        target = torch.device(device)
        is_cuda = target.type == 'cuda'
        if is_cuda and not torch.cuda.is_available():
            raise RuntimeError('CUDA latency requested but CUDA is unavailable')
        synchronize = (lambda: torch.cuda.synchronize(target)) if is_cuda else None
        # Loading is measured separately and is never called an inference peak.
        with GpuMemoryMonitor(device, torch_module=torch if is_cuda else None,
                              allocator_scope='PyTorch model, input and postprocessor allocator') as loading:
            model.to(target)
            if exp['family'] == 'rtdetr':
                post.to(target)
            x = x.to(target)
            if synchronize:
                synchronize()
        with torch.inference_mode():
            measured = measure_calls(lambda: run(x), device=device, torch_module=torch if is_cuda else None,
                                     synchronize=synchronize, warmup=50, runs=300,
                                     scope=('preloaded GPU/CPU input -> RT-DETR model plus native postprocessor'
                                            if exp['family'] == 'rtdetr' else
                                            'preloaded GPU/CPU input -> YOLO end-to-end head output; no CPU postprocess'),
                                     allocator_scope='PyTorch allocator for loaded model, input and inference intermediates')
        measured.update(device=device, gpu=torch.cuda.get_device_name(target) if is_cuda else None,
                        precision='fp32', excludes=['image decode', 'CPU preprocessing', 'H2D', 'D2H'])
        report['latency_ms'] = measured
        report['fps'] = measured['fps']
        report['gpu_memory'] = measured['memory']
        report['loading_memory'] = loading.result
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exp', nargs='+', default=['A2', 'A1', 'A3', 'A4', 'A5'])
    p.add_argument('--output', default=str(common.resolve(common.matrix()['output_root']) / 'profile.json'))
    p.add_argument('--latency', action='store_true')
    p.add_argument('--device', default='cuda')
    p.add_argument('--python-rtdetr', default=sys.executable)
    p.add_argument('--python-yolo', default=sys.executable)
    p.add_argument('--merge', action='store_true', help='update the models in an existing --output file')
    p.add_argument('--single', action='store_true', help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.single:
        print('PROFILE_JSON', json.dumps(profile_one(a.exp[0], a.latency, a.device)), flush=True)
        return
    reports = []
    for exp_id in a.exp:
        python = a.python_rtdetr if common.experiment(exp_id)['family'] == 'rtdetr' else a.python_yolo
        cmd = [python, __file__, '--single', '--exp', exp_id, '--device', a.device] + (['--latency'] if a.latency else [])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        line = next((x for x in proc.stdout.splitlines() if x.startswith('PROFILE_JSON ')), None)
        if proc.returncode or not line:
            raise SystemExit(f'{exp_id} failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}')
        report = json.loads(line.split(' ', 1)[1])
        reports.append(report)
        print(f"{exp_id:5s} {report['title']:28s} params {report['params_m']:7.2f}M  partial GFLOPs {report['gflops']:8.1f}"
              + (f"  latency {report['latency_ms']['mean']:.2f} ms (P95 {report['latency_ms']['p95']:.2f}), {report['fps']:.2f} FPS" if a.latency else ''),
              flush=True)
    environments = {}
    if a.merge and Path(a.output).exists():
        previous = json.loads(Path(a.output).read_text())
        new_ids = {r['experiment'] for r in reports}
        reports = [r for r in previous.get('models', []) if r['experiment'] not in new_ids] + reports
        environments = previous.get('environments', {})
    environments[','.join(a.exp)] = common.environment_record()
    common.save_json(a.output, {'models': reports, 'environments': environments})
    r50 = next((r for r in reports if r['experiment'] == 'A1'), None)
    yolo = {r['experiment']: r for r in reports if r['experiment'] in ('A4', 'A5')}
    if r50 and len(yolo) == 2:
        for key in ['params_m', 'gflops']:
            lo, hi = yolo['A4'][key], yolo['A5'][key]
            # Doc 4.1 / checklist: params AND GFLOPs of YOLO26-l/x must bracket R50. Both families
            # are counted by the same flops.py (doc 3.5: one tool, one convention), so the
            # partial counts are comparable for this check even though they are not totals.
            verdict = 'brackets R50' if lo < r50[key] < hi else 'does NOT bracket R50: adjust YOLO scales (doc 4.1)'
            scope = 'partial GFLOPs, same counter for both families' if key == 'gflops' else 'parameter count'
            print(f'YOLO26-l/x {key} ({scope}): {lo:.2f} / {hi:.2f} vs R50 {r50[key]:.2f} -> {verdict}')
    print('PROFILE_WRITTEN', a.output)


if __name__ == '__main__':
    main()
