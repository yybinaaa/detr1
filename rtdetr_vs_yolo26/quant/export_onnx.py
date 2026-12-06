#!/usr/bin/env python
"""Export the last-epoch EMA weights of a run to ONNX, 1x3x1280x1280, opset 16 (doc 7.2).

    # RT-DETR (DETR environment)
    python quant/export_onnx.py --exp A1 --seed 42
    # YOLO26 (YOLO environment)
    python quant/export_onnx.py --exp A5 --seed 42

RT-DETR follows rtdetr_pytorch/tools/export_onnx.py: model.deploy() + postprocessor.deploy() in one
graph with outputs (labels, boxes, scores). Differences: the run's own checkpoint format
(checkpoint.pth["ema"]), a static 1280 input, and orig_target_sizes fixed to the 1280 canvas inside
the graph; quant/pipeline.py maps canvas boxes back to the original image for every backend alike.
Attention is traced through nn.MultiheadAttention's need_weights=True path, because torch 2.0 cannot
export its fused scaled_dot_product_attention kernel to ONNX.
YOLO26 uses Ultralytics' ONNX export (end-to-end head, output [1, 300, 6]).
Writes <run>/quant/model.onnx and <run>/quant/export.json.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402


def export_rtdetr(run, weights, out, opset):
    import torch
    import torch.nn as nn
    import rtdetr_lib
    model, post, args, cfg, exp = rtdetr_lib.build_from_run(run)
    post = post['bbox']
    ck_path = {'last': run / 'checkpoint.pth', 'best': run / 'best.pth'}.get(weights, Path(weights))
    ck = torch.load(ck_path, map_location='cpu')
    common.load_run_ema(model, ck, exp)
    if common.explicit_qat(exp):  # Q/DQ scales as build-time constants (TensorRT explicit INT8)
        import qat
        qat.prepare_export(model)
    size = int(cfg['size'])
    if exp['resize'] != 'stretch':
        raise SystemExit('Section 7 exports the stretch models (A1/A6/A2)')

    class Model(nn.Module):  # same structure as the official export wrapper
        def __init__(self):
            super().__init__()
            self.model = model.deploy()
            self.postprocessor = post.deploy()
            self.register_buffer('orig_target_sizes', torch.tensor([[size, size]]), persistent=False)

        def forward(self, images):
            return self.postprocessor(self.model(images), self.orig_target_sizes)

    # torch 2.0 routes nn.MultiheadAttention(need_weights=False) to scaled_dot_product_attention,
    # which has no ONNX symbolic there; the need_weights=True path is the same maths (bmm + softmax).
    mha_forward = nn.MultiheadAttention.forward

    def exportable_mha(self, *a, **kw):
        kw['need_weights'] = True
        return mha_forward(self, *a, **kw)[0], None
    nn.MultiheadAttention.forward = exportable_mha
    wrapper = Model().eval()
    data = torch.rand(1, 3, size, size)
    with torch.no_grad():
        torch.onnx.export(wrapper, (data,), str(out), input_names=['images'],
                          output_names=['labels', 'boxes', 'scores'], opset_version=opset, verbose=False)
    nn.MultiheadAttention.forward = mha_forward
    return {'checkpoint': str(ck_path), 'checkpoint_epoch': int(ck['epoch']) + 1, 'weights': 'EMA',
            'quantization': 'qat_qdq' if common.explicit_qat(exp) else None,
            'inputs': {'images': [1, 3, size, size]}, 'outputs': ['labels', 'boxes', 'scores'],
            'preprocess': 'rtdetr', 'exporter': 'official-style wrapper (rtdetr_pytorch/tools/export_onnx.py)'}


def export_yolo(run, weights, out, opset):
    # Ultralytics would pip-install onnxslim/onnxruntime into the training environment on the fly
    # (issue #7: it upgraded NumPy 1.24.1 -> 2.4.6). Never install; skip onnxslim, TensorRT and
    # ONNX Runtime do their own graph optimisation.
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    from ultralytics import YOLO
    path = {'last': run / 'weights/last.pt', 'best': run / 'weights/best.pt'}.get(weights, Path(weights))
    model = YOLO(str(path))
    if [model.names[k] for k in sorted(model.names)] != common.CLASSES:
        raise SystemExit(f'{path} is not a six-class weld model')
    exported = model.export(format='onnx', imgsz=common.INPUT_SIZE, opset=opset, batch=1, dynamic=False,
                            half=False, int8=False, nms=False, simplify=False, device='cpu')
    shutil.move(exported, out)
    return {'checkpoint': str(path), 'weights': 'EMA (Ultralytics checkpoint)', 'preprocess': 'yolo',
            'inputs': {'images': [1, 3, common.INPUT_SIZE, common.INPUT_SIZE]},
            'end2end_head': bool(getattr(model.model.model[-1], 'end2end', False)),
            'exporter': 'ultralytics export(format=onnx, simplify=False)'}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exp')
    p.add_argument('--seed', type=int)
    p.add_argument('--run')
    p.add_argument('--weights', default='last')
    p.add_argument('--opset', type=int, default=common.matrix()['quant']['onnx_opset'])
    p.add_argument('--check', action='store_true', help='onnx.checker on the result')
    a = p.parse_args()
    fingerprint = common.verify_split()
    run = common.resolve(a.run) if a.run else common.run_dir(a.exp, a.seed)
    meta = json.loads((run / 'comparison_run.json').read_text())
    family = meta['experiment']['family']
    qdir = run / 'quant'
    qdir.mkdir(parents=True, exist_ok=True)
    out = qdir / 'model.onnx'
    info = (export_rtdetr if family == 'rtdetr' else export_yolo)(run, a.weights, out, a.opset)
    if a.check:
        import onnx
        onnx.checker.check_model(onnx.load(str(out)))
    info.update(family=family, experiment=meta['experiment']['id'], seed=meta['seed'], onnx=str(out),
                onnx_sha256=common.sha256(out), onnx_mb=out.stat().st_size / 2 ** 20, opset=a.opset,
                weights_selection=a.weights, checkpoint_sha256=common.sha256(info['checkpoint']),
                split_fingerprint=fingerprint,
                environment=common.environment_record())
    common.save_json(qdir / 'export.json', info)
    print('ONNX_EXPORTED', out, json.dumps({k: info[k] for k in ['family', 'experiment', 'opset', 'onnx_mb']}))


if __name__ == '__main__':
    main()
