#!/usr/bin/env python
"""Is the contrast dependence of INT8 a property of detectors, not of defect data? COCO test-time contrast (#195).

Official COCO checkpoints, no training: RT-DETR-R18 (the init of every R18 run, entry R18A) and YOLO26-n / -l
(entries A3 / A4). COCO val2017 is cut once (seed 0) into 500 calibration images and the remaining evaluation
images. TensorRT FP16 and INT8 engines (IInt8EntropyCalibrator2 on the calibration images at their own contrast,
batch 1, 640 input) are evaluated on the evaluation images after a per-image contrast change applied in memory
(public_data.contrast_image): scale 1.0 / 0.75 / 0.5 / 0.3 about the image mean, and haze 0.5 (atmospheric
veil). For RT-DETR also the three stem fixes, each its own INT8 engine: the stem in FP16 (scales of the stem tensors
dropped from the plain cache), the static bias correction (biascorr-stem, #193) and the per-image normalized stem
with bias correction (stemnorm-iib, #194; only if its floating-point equivalence check passes).

    bash rtdetr_vs_yolo26/run.sh coco-contrast split
    bash rtdetr_vs_yolo26/run.sh coco-contrast export --model rtdetr-r18      # DETR env; yolo26n / yolo26l: YOLO env
    bash rtdetr_vs_yolo26/run.sh coco-contrast variants --model rtdetr-r18    # biascorr-stem, stemnorm-iib graphs
    bash rtdetr_vs_yolo26/run.sh coco-contrast build --model rtdetr-r18 --precision fp16
    bash rtdetr_vs_yolo26/run.sh coco-contrast build --model rtdetr-r18 --precision int8 [--variant TAG | --fp16-stem]
    bash rtdetr_vs_yolo26/run.sh coco-contrast evaluate --model rtdetr-r18 --tag int8 [--levels c100 c050]
    bash rtdetr_vs_yolo26/run.sh coco-contrast report

Data: <ROOT>/data/public/coco/val2017/*.jpg and <ROOT>/data/public/coco/annotations/instances_val2017.json.
Output: <ROOT>/outputs/rtdetr_vs_yolo26/COCO-contrast/: split.json, <model>/ (ONNX, engines, caches, records,
*_predictions.json), report/ (summary.json, summary.md and every small record; the folder that is archived).
The 640 canvas comes from pipeline.py, so run.sh sets DETR_DATASET=neu_det (no NEU-DET file is read).
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402

COCO = common.ROOT / 'data/public/coco'
ANNOTATIONS = COCO / 'annotations/instances_val2017.json'
IMAGES = COCO / 'val2017'
OUT = common.ROOT / 'outputs/rtdetr_vs_yolo26/COCO-contrast'
SIZE = 640
CALIBRATION_IMAGES = 500
SEED = 0
MODELS = {'rtdetr-r18': ('rtdetr', 'R18A'), 'yolo26n': ('yolo', 'A3'), 'yolo26l': ('yolo', 'A4')}
RTDETR_CONFIG = common.REPO / 'rtdetr_pytorch/configs/rtdetr/rtdetr_r18vd_6x_coco.yml'
LEVELS = {'c100': ('scale', 1.0), 'c075': ('scale', 0.75), 'c050': ('scale', 0.5), 'c030': ('scale', 0.3),
          'haze050': ('haze', 0.5)}
VARIANTS = ('biascorr-stem', 'stemnorm-iib')  # RT-DETR INT8 graphs written by `variants`


def model_dir(model):
    return OUT / model


def load_split():
    path = OUT / 'split.json'
    if not path.exists():
        raise SystemExit(f'{path} is missing: run `coco-contrast split` first')
    split = json.loads(path.read_text())
    if split['annotations_sha256'] != common.sha256(ANNOTATIONS):
        raise SystemExit('instances_val2017.json changed since the split was written')
    return split


def make_split(_a):
    if not ANNOTATIONS.is_file() or not IMAGES.is_dir():
        raise SystemExit(f'COCO val2017 not found: need {IMAGES}/ and {ANNOTATIONS}')
    gt = json.loads(ANNOTATIONS.read_text())
    images = sorted(gt['images'], key=lambda x: x['id'])
    missing = [im['file_name'] for im in images if not (IMAGES / im['file_name']).is_file()]
    if missing:
        raise SystemExit(f'{len(missing)} val2017 images are missing, e.g. {missing[:3]}')
    order = np.random.default_rng(SEED).permutation(len(images))
    calib = sorted(images[i]['file_name'] for i in order[:CALIBRATION_IMAGES])
    evaluation = sorted(images[i]['id'] for i in order[CALIBRATION_IMAGES:])
    record = {'seed': SEED, 'annotations': str(ANNOTATIONS), 'annotations_sha256': common.sha256(ANNOTATIONS),
              'images': len(images), 'calibration': calib, 'evaluation': evaluation,
              'category_ids': sorted(c['id'] for c in gt['categories'])}
    common.save_json(OUT / 'split.json', record)
    print('COCO_SPLIT', json.dumps({'calibration': len(calib), 'evaluation': len(evaluation)}), flush=True)


def calibration_paths(split):
    return [IMAGES / name for name in split['calibration']]


def check_canvas():
    from quant import pipeline
    if pipeline.SIZE != SIZE:
        raise SystemExit(f'pipeline.py canvas is {pipeline.SIZE}; run through run.sh (DETR_DATASET=neu_det, 640)')
    return pipeline


def export(a):
    family, entry = MODELS[a.model]
    weights, digest = common.checked_weights(common.entries()[entry])
    out_dir = model_dir(a.model)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / 'model.onnx'
    opset = common.matrix()['quant']['onnx_opset']
    if family == 'rtdetr':
        import torch
        import torch.nn as nn
        sys.path.insert(0, str(common.REPO / 'rtdetr_pytorch'))
        from src.core import YAMLConfig
        cfg = YAMLConfig(str(RTDETR_CONFIG), PResNet={'pretrained': False})
        ck = torch.load(weights, map_location='cpu')
        ema = ck.get('ema') if isinstance(ck, dict) else None
        state = ema['module'] if isinstance(ema, dict) and 'module' in ema else ck.get('model', ck)
        state = {k.removeprefix('module.'): v for k, v in state.items()}
        model = cfg.model
        model.load_state_dict(state, strict=True)
        post = cfg.postprocessor

        class Model(nn.Module):  # the official export wrapper (rtdetr_pytorch/tools/export_onnx.py), static 640
            def __init__(self):
                super().__init__()
                self.model = model.deploy()
                self.postprocessor = post.deploy()
                self.register_buffer('orig_target_sizes', torch.tensor([[SIZE, SIZE]]), persistent=False)

            def forward(self, images):
                return self.postprocessor(self.model(images), self.orig_target_sizes)

        mha_forward = nn.MultiheadAttention.forward  # same need_weights path as quant/export_onnx.py

        def exportable_mha(self, *args, **kw):
            kw['need_weights'] = True
            return mha_forward(self, *args, **kw)[0], None
        nn.MultiheadAttention.forward = exportable_mha
        try:
            with torch.no_grad():
                torch.onnx.export(Model().eval(), (torch.rand(1, 3, SIZE, SIZE),), str(out), input_names=['images'],
                                  output_names=['labels', 'boxes', 'scores'], opset_version=opset)
        finally:
            nn.MultiheadAttention.forward = mha_forward
        info = {'config': str(RTDETR_CONFIG), 'exporter': 'official-style wrapper, labels 0..79 (no category remap)'}
    else:
        os.environ['YOLO_AUTOINSTALL'] = 'false'
        from ultralytics import YOLO
        model = YOLO(str(weights))
        if len(model.names) != 80:
            raise SystemExit(f'{weights} is not an 80-class COCO model')
        exported = model.export(format='onnx', imgsz=SIZE, opset=opset, batch=1, dynamic=False, half=False,
                                int8=False, nms=False, simplify=False, device='cpu')
        shutil.move(exported, out)
        info = {'exporter': 'ultralytics export(format=onnx, simplify=False)'}
    import onnx
    onnx.checker.check_model(onnx.load(str(out)))
    record = {'model': a.model, 'family': family, 'entry': entry, 'weights': str(weights), 'weights_sha256': digest,
              'onnx': str(out), 'onnx_sha256': common.sha256(out), 'opset': opset, 'input_size': SIZE, **info,
              'environment': common.environment_record()}
    common.save_json(out_dir / 'export.json', record)
    print('COCO_EXPORT', json.dumps({k: record[k] for k in ('model', 'onnx_sha256', 'opset')}), flush=True)


def load_export(model):
    path = model_dir(model) / 'export.json'
    if not path.exists():
        raise SystemExit(f'{path} is missing: run `coco-contrast export --model {model}` first')
    record = json.loads(path.read_text())
    if common.sha256(record['onnx']) != record['onnx_sha256']:
        raise SystemExit(f'{record["onnx"]} changed since its export record')
    return record


def variants(a):
    import onnx
    from quant import bias_correction, stem_normalize
    if MODELS[a.model][0] != 'rtdetr':
        raise SystemExit('the stem variants are defined for RT-DETR (PResNet stem)')
    check_canvas()
    split = load_split()
    record = load_export(a.model)
    base = onnx.load(record['onnx'])
    providers = (['CUDAExecutionProvider', 'CPUExecutionProvider'] if a.device.startswith('cuda')
                 else ['CPUExecutionProvider'])
    images = calibration_paths(split)
    out_dir = model_dir(a.model)
    written = {}
    # biascorr-stem: the static bias correction of #193 on the COCO export.
    convs = bias_correction.scope_convs(base, 'stem')
    means, _ = bias_correction.input_means(base, convs, images[:a.images], providers)
    fixes = bias_correction.corrections(base, convs, means)
    model = bias_correction.apply_deltas(onnx.load(record['onnx']), {c.name: d for c, _, d, _ in fixes})
    written['biascorr-stem'] = (model, {'bias_deltas': {c.name: [float(x) for x in d] for c, _, d, _ in fixes}})
    # stemnorm-iib: the per-image normalized stem with bias correction (#194), only if it is exact in FP32.
    model, placeholders = stem_normalize.rewrite(base, 'image', 'image', None)
    worst = stem_normalize.equivalence(base, model, images[:a.check_images], providers)
    if worst['max_rel'] <= a.tolerance:
        deltas = stem_normalize.apply_bias_correction(model, placeholders, images[:a.images], providers)
        written['stemnorm-iib'] = (model, {'equivalence': worst, 'bias_deltas': deltas})
    else:
        common.save_json(out_dir / 'stemnorm-iib_refused.json', {'equivalence': worst, 'tolerance': a.tolerance})
        print('COCO_VARIANT_REFUSED stemnorm-iib', json.dumps(worst), flush=True)
    for tag, (model, extra) in written.items():
        onnx.checker.check_model(model)
        path = out_dir / f'{tag}.onnx'
        onnx.save(model, str(path))
        common.save_json(out_dir / f'{tag}.json', {'tag': tag, 'onnx': str(path), 'onnx_variant_sha256': common.sha256(path),
                                                   'base_onnx_sha256': record['onnx_sha256'], 'mean_images': a.images,
                                                   'tolerance': a.tolerance, **extra,
                                                   'environment': common.environment_record()})
        print('COCO_VARIANT', tag, flush=True)


def build(a):
    import tensorrt as trt
    from quant import precision_segments
    from quant.build_engine import layer_precisions, make_calibrator
    check_canvas()
    split = load_split()
    record = load_export(a.model)
    family = record['family']
    out_dir = model_dir(a.model)
    if (a.variant or a.fp16_stem) and (a.precision != 'int8' or family != 'rtdetr'):
        raise SystemExit('--variant / --fp16-stem are RT-DETR INT8 options')
    if a.variant and a.fp16_stem:
        raise SystemExit('choose --variant or --fp16-stem')
    onnx_path, variant = Path(record['onnx']), None
    if a.variant:
        onnx_path = out_dir / f'{a.variant}.onnx'
        vrec = json.loads((out_dir / f'{a.variant}.json').read_text())
        if vrec['base_onnx_sha256'] != record['onnx_sha256'] or vrec['onnx_variant_sha256'] != common.sha256(onnx_path):
            raise SystemExit(f'{onnx_path} is not the variant its record describes; run `variants` again')
        variant = {'tag': a.variant, 'sha256': vrec['onnx_variant_sha256']}
    tag = (f'int8_{a.variant}' if a.variant else 'int8_fp16-stem' if a.fp16_stem else a.precision)
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    flags = 0 if int(trt.__version__.split('.')[0]) >= 10 else 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        raise SystemExit('ONNX parse failed:\n' + '\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(a.workspace_gb * 2 ** 30))
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.set_flag(trt.BuilderFlag.FP16)
    calib, scales = None, None
    if a.precision == 'int8':
        config.set_flag(trt.BuilderFlag.INT8)
        list_sha = hashlib.sha256('\n'.join(split['calibration']).encode()).hexdigest()
        key = f"{(variant or {}).get('sha256', record['onnx_sha256'])[:16]}_{list_sha[:16]}"
        base_cache = out_dir / f"int8_calibration_{record['onnx_sha256'][:16]}_{list_sha[:16]}.cache"
        cache = out_dir / f'{tag}_calibration_{key}.cache' if variant else base_cache
        if a.fp16_stem:
            if not base_cache.exists():
                raise SystemExit(f'{base_cache} is missing: build the plain INT8 engine first')
            stem = set()
            for i in range(network.num_layers):
                layer = network.get_layer(i)
                if precision_segments.stage_of(layer.name) == 'stem':
                    stem.update(layer.get_output(j).name for j in range(layer.num_outputs))
            text, kept, dropped = precision_segments.filter_calibration_cache(base_cache.read_text(), stem)
            if not dropped:
                raise SystemExit('no stem tensor scale found in the plain cache')
            cache = out_dir / f'{tag}_calibration_{key}.cache'
            cache.write_text(text)
            scales = {'base_cache_sha256': common.sha256(base_cache), 'kept': len(kept), 'dropped': len(dropped)}
        calib = make_calibrator('entropy2', family, calibration_paths(split), cache)
        config.int8_calibrator = calib
    started = time.time()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise SystemExit('TensorRT build failed')
    if a.fp16_stem and calib.index:
        raise SystemExit('TensorRT recalibrated instead of reading the filtered cache')
    engine_path = out_dir / f'{tag}.engine'
    engine_path.write_bytes(bytes(serialized))
    engine = trt.Runtime(logger).deserialize_cuda_engine(engine_path.read_bytes())
    layers, _ = layer_precisions(engine)
    stem_layers = [l for l in layers if precision_segments.engine_layer_stage(l['name'] or '') == 'stem']
    report = {'model': a.model, 'family': family, 'tag': tag, 'precision': a.precision, 'onnx': str(onnx_path),
              'onnx_variant': variant, 'engine': str(engine_path), 'engine_sha256': common.sha256(engine_path),
              'engine_mb': engine_path.stat().st_size / 2 ** 20, 'build_seconds': time.time() - started,
              'calibration_cache': str(calib.cache) if calib else None, 'calibration_scales': scales,
              'calibration_images': len(calib.images) if calib else None,
              'layers_total': len(layers), 'layers_int8': sum(bool(l['int8']) for l in layers),
              'stem_layers': len(stem_layers), 'stem_layers_int8': sum(bool(l['int8']) for l in stem_layers),
              'tensorrt': trt.__version__, 'environment': common.environment_record()}
    common.save_json(out_dir / f'{tag}_build.json', report)
    print('COCO_ENGINE', json.dumps({k: report[k] for k in ('model', 'tag', 'engine_mb', 'layers_int8',
                                                            'stem_layers_int8')}), flush=True)


def contrast_fn(level):
    from public_data import contrast_image
    mode, param = LEVELS[level]
    if mode == 'scale' and param == 1.0:
        return lambda arr: arr
    return lambda arr: contrast_image(arr, mode, param)


def evaluate(a):
    from PIL import Image
    from quant.evaluate_backend import TensorRTBackend
    pipeline = check_canvas()
    split = load_split()
    record = load_export(a.model)
    family = record['family']
    out_dir = model_dir(a.model)
    engine_path = out_dir / f'{a.tag}.engine'
    build_record = json.loads((out_dir / f'{a.tag}_build.json').read_text())
    if build_record['engine_sha256'] != common.sha256(engine_path):
        raise SystemExit(f'{engine_path} differs from its build record')
    gt = json.loads(ANNOTATIONS.read_text())
    by_id = {im['id']: im for im in gt['images']}
    cat_ids = split['category_ids']
    ids = split['evaluation'][:a.limit] if a.limit else split['evaluation']
    backend = TensorRTBackend(engine_path, a.device)
    for level in a.levels:
        change = contrast_fn(level)
        results, started = [], time.time()
        for n, image_id in enumerate(ids, 1):
            info = by_id[image_id]
            data = (IMAGES / info['file_name']).read_bytes()
            if family == 'rtdetr':
                arr = np.asarray(pipeline.decode_rtdetr(data))
                x, meta, (w, h) = pipeline.transform_rtdetr(Image.fromarray(change(arr)), SIZE)
            else:
                x, meta, (w, h) = pipeline.transform_yolo(change(pipeline.decode_yolo(data)), SIZE)
            dets = pipeline.postprocess(family, backend(x), meta, w, h, image_id)
            for d in dets:
                d['category_id'] = cat_ids[d['category_id']]
            results.extend(dets)
            if n % 500 == 0:
                print('COCO_EVAL', a.model, a.tag, level, n, len(ids), flush=True)
        pred = out_dir / 'pred' / f'{a.tag}_{level}_predictions.json'
        common.save_json(pred, {'model': a.model, 'tag': a.tag, 'level': level, 'contrast': LEVELS[level],
                                'ids': ids, 'results': results, 'engine_sha256': build_record['engine_sha256']})
        metric = out_dir / 'metrics' / f'{a.tag}_{level}.json'
        subprocess.run([a.eval_python, str(Path(__file__).resolve()), 'score', '--predictions', str(pred),
                        '--output', str(metric)], check=True)
        m = json.loads(metric.read_text())
        m.update(seconds=time.time() - started, limit=a.limit or None)
        common.save_json(metric, m)
        print('COCO_METRIC', a.model, a.tag, level, round(m['ap'], 2), flush=True)


def score(a):
    """Evaluator environment (pycocotools): COCO AP of one prediction file on its evaluation images."""
    import contextlib
    import io
    from pycocotools.coco import COCO
    import unified_eval
    pred = json.loads(Path(a.predictions).read_text())
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(ANNOTATIONS))
    ev = unified_eval.run_eval(gt, pred['results'], img_ids=pred['ids'])
    s = [100.0 * float(v) for v in ev.stats]
    common.save_json(a.output, {'model': pred['model'], 'tag': pred['tag'], 'level': pred['level'],
                                'contrast': pred['contrast'], 'images': len(pred['ids']),
                                'ap': s[0], 'ap50': s[1], 'ap75': s[2], 'ap_small': s[3], 'ap_medium': s[4],
                                'ap_large': s[5], 'engine_sha256': pred['engine_sha256'],
                                'predictions_sha256': common.sha256(a.predictions)})


def report(_a):
    rows = {}
    for model in MODELS:
        for path in sorted((model_dir(model) / 'metrics').glob('*.json')) if (model_dir(model) / 'metrics').is_dir() else []:
            m = json.loads(path.read_text())
            if m.get('limit'):
                continue
            rows.setdefault(model, {}).setdefault(m['tag'], {})[m['level']] = m['ap']
    summary = {}
    lines = ['# COCO 测试时对比度与 INT8（#195）', '', 'AP50:95（点），评估图像为 split.json 的 evaluation 部分。', '']
    for model, tags in rows.items():
        fp16, int8 = tags.get('fp16', {}), tags.get('int8', {})
        levels = [lv for lv in LEVELS if lv in fp16 and lv in int8]
        entry = {'ap': tags, 'loss': {lv: fp16[lv] - int8[lv] for lv in levels}, 'recovery': {}}
        for tag, aps in tags.items():
            if tag in ('fp16', 'int8'):
                continue
            entry['recovery'][tag] = {lv: ((aps[lv] - int8[lv]) / (fp16[lv] - int8[lv])
                                           if lv in aps and fp16[lv] != int8[lv] else None) for lv in levels}
        summary[model] = entry
        lines += [f'## {model}', '', '| 引擎 | ' + ' | '.join(levels) + ' |', '|---' * (len(levels) + 1) + '|']
        for tag, aps in tags.items():
            lines.append(f'| {tag} | ' + ' | '.join(f'{aps[lv]:.2f}' if lv in aps else '—' for lv in levels) + ' |')
        lines.append('| L = FP16 − INT8 | ' + ' | '.join(f'{entry["loss"][lv]:.2f}' for lv in levels) + ' |')
        lines.append('')
    dest = OUT / 'report'
    dest.mkdir(parents=True, exist_ok=True)
    common.save_json(dest / 'summary.json', summary)
    (dest / 'summary.md').write_text('\n'.join(lines) + '\n')
    shutil.copy2(OUT / 'split.json', dest / 'split.json')
    for model in rows:
        for path in model_dir(model).glob('*.json'):
            shutil.copy2(path, dest / f'{model}_{path.name}')
        for path in (model_dir(model) / 'metrics').glob('*.json'):
            shutil.copy2(path, dest / f'{model}_metrics_{path.name}')
    print('COCO_REPORT', dest / 'summary.md', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['split', 'export', 'variants', 'build', 'evaluate', 'score', 'report'])
    p.add_argument('--model', choices=sorted(MODELS))
    p.add_argument('--precision', choices=['fp16', 'int8'])
    p.add_argument('--variant', choices=VARIANTS)
    p.add_argument('--fp16-stem', action='store_true')
    p.add_argument('--tag', help='evaluate: engine tag (fp16, int8, int8_fp16-stem, int8_biascorr-stem, ...)')
    p.add_argument('--levels', nargs='+', choices=list(LEVELS), default=list(LEVELS))
    p.add_argument('--limit', type=int, default=0, help='evaluate: first N evaluation images (smoke test)')
    p.add_argument('--images', type=int, default=200, help='variants: calibration images for E[.]')
    p.add_argument('--check-images', type=int, default=20)
    p.add_argument('--tolerance', type=float, default=1e-4)
    p.add_argument('--workspace-gb', type=float, default=8)
    p.add_argument('--device', default='cuda')
    p.add_argument('--eval-python', default=str(common.ROOT / 'benchmarks/.venv/bin/python'))
    p.add_argument('--predictions')
    p.add_argument('--output')
    a = p.parse_args()
    if a.command in ('export', 'variants', 'build', 'evaluate') and not a.model:
        p.error(f'{a.command} needs --model')
    if a.command == 'build' and not a.precision:
        p.error('build needs --precision')
    if a.command == 'evaluate' and not a.tag:
        p.error('evaluate needs --tag')
    if a.command == 'score' and not (a.predictions and a.output):
        p.error('score needs --predictions and --output')
    if a.device == 'cuda':
        a.device = 'cuda:0'
    {'split': make_split, 'export': export, 'variants': variants, 'build': build, 'evaluate': evaluate,
     'score': score, 'report': report}[a.command](a)


if __name__ == '__main__':
    main()
