#!/usr/bin/env python
"""Check whether BatchNorm statistics or FP16 explain the YOLO26 anomalies of the 2026-10-06 runs.

    bash rtdetr_vs_yolo26/run.sh diagnose-bn                    # default checkpoint set, ~30 min on a 4090
    bash rtdetr_vs_yolo26/run.sh diagnose-bn --stats-only       # step 1 only, seconds
    bash rtdetr_vs_yolo26/run.sh diagnose-bn --checkpoints B1_l_s42:epoch120 A4_s42:last

Anomaly 4.2: the light-augmentation runs B1_l / B1_x collapse (validation cls loss -> inf) while
their training loss stays normal. Anomaly 4.1: YOLO26-l/x (physical batch 3) score below
YOLO26-n (batch 6). Both are consistent with bad BatchNorm running statistics, which only
eval-mode forwards use. Ultralytics also validates during training in FP16 and stores the EMA
in FP16, so an overflow is the other candidate. No retraining is needed to tell them apart:

  step 1  stats     every EMA tensor of each checkpoint: inf/NaN, values near the FP16 limit,
                    largest BN running_var / |running_mean| and the class-logit conv of the head;
  step 2  fp32/fp16 the same EMA weights scored on the full validation set in FP32 and FP16;
  step 3  bn_recal  BN running statistics reset and re-estimated (cumulative average, no gradient,
                    train-mode BN) from N training images letterboxed like inference, then FP32.

Reading: bn_recal >> fp32 -> the running statistics are broken (BN cause); fp32 >> fp16 ->
FP16 overflow at inference; non-finite values stored in the checkpoint show which tensors broke.
Recalibration uses clean training images rather than the training augmentation, so on a healthy
checkpoint it may move AP slightly either way; only large changes count.

Checkpoint spec RUN:TAG. RUN is a directory under output_root (e.g. B1_l_s42) or a path; TAG is
last | best | epochN. Ultralytics numbers epochN.pt from 0: epoch110.pt is the 111th epoch, which
is row 111 of results.csv. Missing checkpoints are skipped and listed.
Writes <output>/diagnosis.json, diagnosis.md and per-variant predictions/metrics.
"""
import argparse
import csv
import json
import math
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import common

DEFAULT_CHECKPOINTS = [
    # 4.2: before the val cls loss starts rising, while it rises, after the collapse, final
    'B1_l_s42:epoch100', 'B1_l_s42:epoch110', 'B1_l_s42:epoch120', 'B1_l_s42:last',
    'B1_x_s42:epoch110', 'B1_x_s42:epoch130', 'B1_x_s42:last',
    # same model, heavy augmentation, same epochs: the healthy reference
    'A4_s42:epoch110', 'A4_s42:epoch120', 'A4_s42:last',
    # 4.1: l/x (batch 3) against n (batch 6)
    'A5_s42:epoch120', 'A5_s42:last', 'A3_s42:last',
]
VARIANTS = ('fp32', 'fp16', 'bn_recal')
FP16_MAX = 65504.0
NEAR_FP16 = 1e4
CLS_LOGIT = re.compile(r'\.(?:one2one_)?cv3\.\d+\.2\.(weight|bias)$')


def resolve_checkpoint(spec):
    run, _, tag = spec.partition(':')
    tag = tag or 'last'
    root = Path(run) if '/' in run else common.resolve(common.matrix()['output_root']) / run
    name = f'{tag}.pt' if tag in ('last', 'best') or tag.startswith('epoch') else None
    path = root / 'weights' / name if name else Path(tag)
    return root, tag, path


def results_row(run_dir, tag):
    """Native Ultralytics numbers logged for the epoch this checkpoint was saved at."""
    path = run_dir / 'results.csv'
    if not path.exists():
        return {}
    rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(path.open())]
    if not rows:
        return {}
    if tag.startswith('epoch'):
        index = int(tag[5:])  # 0-based epoch index -> row index
        row = rows[index] if index < len(rows) else None
    else:
        row = rows[-1]
    if row is None:
        return {}
    pick = {'epoch': 'epoch', 'native_map50_95': 'metrics/mAP50-95(B)', 'native_map50': 'metrics/mAP50(B)',
            'val_cls_loss': 'val/cls_loss', 'train_cls_loss': 'train/cls_loss'}
    out = {}
    for key, column in pick.items():
        try:
            out[key] = float(row[column])
        except (KeyError, ValueError):
            out[key] = None
    return out


def load_ema(path):
    import torch
    ck = torch.load(path, map_location='cpu', weights_only=False)
    model = ck.get('ema') or ck.get('model')
    if model is None:
        raise ValueError(f'{path} holds neither an EMA nor a model')
    return model


def tensor_stats(path):
    """Step 1: where (if anywhere) the stored EMA weights are non-finite or extreme."""
    import torch
    from torch import nn
    model = load_ema(path)
    state = model.state_dict()
    nonfinite, near_limit, dtypes = {}, {}, set()
    for name, value in state.items():
        if not value.dtype.is_floating_point:
            continue
        dtypes.add(str(value.dtype).replace('torch.', ''))
        bad = int((~torch.isfinite(value)).sum())
        if bad:
            nonfinite[name] = bad
        big = int((value.float().abs() > NEAR_FP16).sum())
        if big:
            near_limit[name] = big
    bns = []
    for name, module in model.named_modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm) and module.running_var is not None:
            var = module.running_var.float()
            mean = module.running_mean.float()
            finite_var = var[torch.isfinite(var)]
            bns.append({'layer': name,
                        'max_var': float(finite_var.max()) if finite_var.numel() else math.inf,
                        'min_var': float(finite_var.min()) if finite_var.numel() else math.inf,
                        'max_abs_mean': float(mean[torch.isfinite(mean)].abs().max()) if torch.isfinite(mean).any() else math.inf,
                        'nonfinite': int((~torch.isfinite(var)).sum() + (~torch.isfinite(mean)).sum())})
    logits = {}
    for name, value in state.items():
        if CLS_LOGIT.search(name):
            v = value.float()
            logits[name] = {'max_abs': float(v[torch.isfinite(v)].abs().max()) if torch.isfinite(v).any() else math.inf,
                            'nonfinite': int((~torch.isfinite(v)).sum())}
    top = sorted(bns, key=lambda b: (b['nonfinite'], b['max_var']), reverse=True)[:10]
    return {
        'stored_dtypes': sorted(dtypes),
        'nonfinite_tensors': len(nonfinite), 'nonfinite_values': sum(nonfinite.values()),
        'nonfinite_examples': sorted(nonfinite, key=nonfinite.get, reverse=True)[:20],
        'tensors_above_1e4': len(near_limit), 'tensors_above_1e4_examples': sorted(near_limit)[:20],
        'bn_layers': len(bns),
        'bn_layers_nonfinite': sum(1 for b in bns if b['nonfinite']),
        'bn_max_running_var': max((b['max_var'] for b in bns), default=None),
        'bn_max_abs_running_mean': max((b['max_abs_mean'] for b in bns), default=None),
        'bn_layers_var_above_1e4': sum(1 for b in bns if b['max_var'] > NEAR_FP16),
        'bn_top_layers': top,
        'cls_logit_conv_max_abs': max((v['max_abs'] for v in logits.values()), default=None),
        'cls_logit_conv_nonfinite': sum(v['nonfinite'] for v in logits.values()),
    }


def letterboxed(path):
    import cv2
    import numpy as np
    from ultralytics.data.augment import LetterBox
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    image = LetterBox(new_shape=(common.INPUT_SIZE, common.INPUT_SIZE), auto=False, stride=32)(image=image)
    return np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)).astype('float32') / 255.0


def calibration_images(count, seed):
    train = json.loads(common.annotation_path('train').read_text())
    names = sorted(im['file_name'] for im in train['images'])
    chosen = sorted(random.Random(seed).sample(names, min(count, len(names))))
    return [common.DATA_ROOT / 'images/train' / n for n in chosen]


def recalibrate_bn(model, images, device, batch):
    """Step 3: re-estimate every BN running mean/var as a cumulative average over `images`."""
    import numpy as np
    import torch
    from torch import nn
    model.float().to(device)
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    momenta = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # cumulative moving average over all calibration batches
    model.train()
    with torch.no_grad():
        for start in range(0, len(images), batch):
            x = torch.from_numpy(np.stack([letterboxed(p) for p in images[start:start + batch]])).to(device)
            model(x)
    for m, momentum in zip(bns, momenta):
        m.momentum = momentum
    model.eval()
    return len(bns)


def predict(yolo, half, images, device):
    """Same inference as predict_yolo.py: imgsz 1280 letterbox, conf 0.001, max_det 300, batch 1."""
    gt = json.loads(common.annotation_path('val').read_text())
    cat_by_name = {c['name']: c['id'] for c in gt['categories']}
    names = [yolo.names[k] for k in sorted(yolo.names)]
    if names != common.CLASSES:
        raise SystemExit(f'Checkpoint classes {names} != {common.CLASSES}')
    results, ids = [], []
    for info in images:
        result = next(iter(yolo.predict(source=str(common.DATA_ROOT / 'images/val' / info['file_name']),
                                        imgsz=common.INPUT_SIZE, rect=False, half=half, batch=1, device=device,
                                        conf=0.001, max_det=300, verbose=False, save=False, stream=True)))
        ids.append(info['id'])
        if result.boxes is not None:
            for (x1, y1, x2, y2), cls, score in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.cls.cpu().tolist(),
                                                    result.boxes.conf.cpu().tolist()):
                if not all(math.isfinite(v) for v in (x1, y1, x2, y2, score)):
                    continue
                results.append({'image_id': info['id'], 'category_id': cat_by_name[yolo.names[int(cls)]],
                                'bbox': [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)], 'score': float(score)})
    return ids, results


def score(prediction_path, metric_path, eval_python, subset):
    cmd = [eval_python, str(common.HERE / 'unified_eval.py'), '--predictions', str(prediction_path),
           '--output', str(metric_path)] + (['--fast'] if subset else [])
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    m = json.loads(Path(metric_path).read_text())
    if 'ap50_95' not in m:  # --fast reports only the COCO summary list
        return {'ap50_95': m['metrics'][0], 'ap50': m['metrics'][1], 'ar100': m['metrics'][8]}
    return {'ap50_95': m['ap50_95'], 'ap50': m['ap50'], 'ar100': m.get('ar100'),
            'per_class_ap50_95': {c: v.get('ap50_95') for c, v in m['per_class'].items()}}


def pts(x):
    return '—' if x is None else f'{100 * x:.2f}'


def fmt(x, digits=3):
    if x is None:
        return '—'
    if isinstance(x, float) and not math.isfinite(x):
        return 'inf'
    return f'{x:.{digits}g}'


def verdict(row):
    notes = []
    s = row.get('stats') or {}
    if s.get('nonfinite_values'):
        notes.append(f"checkpoint stores {s['nonfinite_values']} inf/NaN values in {s['nonfinite_tensors']} tensors")
    v = row.get('variants', {})
    ap = {k: (v.get(k) or {}).get('ap50_95') for k in VARIANTS}
    if ap['fp32'] is not None and ap['bn_recal'] is not None and ap['bn_recal'] - ap['fp32'] > 0.02:
        notes.append(f"BN re-estimation recovers {100 * (ap['bn_recal'] - ap['fp32']):+.2f} pts -> running statistics are broken")
    if ap['fp32'] is not None and ap['fp16'] is not None and ap['fp32'] - ap['fp16'] > 0.02:
        notes.append(f"FP16 loses {100 * (ap['fp32'] - ap['fp16']):.2f} pts against FP32 -> FP16 overflow at inference")
    return '; '.join(notes) or 'no BN/FP16 effect above 2 pts'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoints', nargs='+', default=DEFAULT_CHECKPOINTS, help='RUN:TAG, see above')
    p.add_argument('--variants', nargs='+', choices=VARIANTS, default=list(VARIANTS))
    p.add_argument('--stats-only', action='store_true', help='step 1 only (no GPU, no evaluation)')
    p.add_argument('--calib-images', type=int, default=200)
    p.add_argument('--calib-batch', type=int, default=6, help='images per BN re-estimation forward')
    p.add_argument('--calib-seed', type=int, default=0)
    p.add_argument('--device', default='0')
    p.add_argument('--limit', type=int, default=0, help='first N validation images (smoke test only)')
    p.add_argument('--output', default=str(common.resolve(common.matrix()['output_root']) / 'diagnostics/yolo_bn'))
    p.add_argument('--eval-python', default=str(common.ROOT / 'benchmarks/.venv/bin/python'))
    p.add_argument('--allow-unfrozen-split', action='store_true', help='smoke test only')
    a = p.parse_args()
    fingerprint = common.verify_split(allow_unfrozen=a.allow_unfrozen_split)
    out = common.resolve(a.output)
    out.mkdir(parents=True, exist_ok=True)
    variants = [] if a.stats_only else list(a.variants)
    if 'fp16' in variants and a.device == 'cpu':
        print('SKIP fp16: FP16 inference needs a CUDA device', flush=True)
        variants.remove('fp16')
    val = sorted(json.loads(common.annotation_path('val').read_text())['images'], key=lambda x: x['id'])
    if a.limit:
        val = val[:a.limit]
    calib = calibration_images(a.calib_images, a.calib_seed) if 'bn_recal' in variants else []
    report = {'created_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'split_fingerprint': fingerprint,
              'validation_images': len(val), 'full_validation': not a.limit, 'variants': variants,
              'calibration': {'images': len(calib), 'batch': a.calib_batch, 'seed': a.calib_seed,
                              'source': 'training split, letterbox 1280, no augmentation'} if calib else None,
              'environment': common.environment_record(), 'checkpoints': [], 'missing': []}
    for spec in a.checkpoints:
        run_dir, tag, path = resolve_checkpoint(spec)
        if not path.is_file():
            print('MISSING', spec, path, flush=True)
            report['missing'].append({'spec': spec, 'path': str(path)})
            continue
        row = {'spec': spec, 'path': str(path), 'sha256': common.sha256(path), 'native': results_row(run_dir, tag)}
        row['stats'] = tensor_stats(path)
        print('STATS', spec, json.dumps({k: row['stats'][k] for k in [
            'nonfinite_values', 'tensors_above_1e4', 'bn_max_running_var', 'bn_max_abs_running_mean',
            'cls_logit_conv_max_abs']}), flush=True)
        row['variants'] = {}
        for variant in variants:
            from ultralytics import YOLO
            started = time.time()
            yolo = YOLO(str(path))
            extra = {}
            if variant == 'bn_recal':
                device = 'cpu' if a.device == 'cpu' else f'cuda:{a.device}' if a.device.isdigit() else a.device
                extra['bn_layers_recalibrated'] = recalibrate_bn(yolo.model, calib, device, a.calib_batch)
            ids, results = predict(yolo, variant == 'fp16', val, a.device)
            tag_name = re.sub(r'[^A-Za-z0-9_.-]+', '_', spec)
            pred_path = out / f'{tag_name}_{variant}_predictions.json'
            common.save_json(pred_path, {'ids': ids, 'results': results, 'checkpoint': str(path),
                                         'checkpoint_sha256': row['sha256'], 'variant': variant, **extra})
            metrics = score(pred_path, out / f'{tag_name}_{variant}_metrics.json', a.eval_python, bool(a.limit))
            row['variants'][variant] = {**metrics, **extra, 'detections': len(results),
                                        'seconds': round(time.time() - started, 1)}
            print('EVAL', spec, variant, json.dumps({k: metrics[k] for k in ('ap50_95', 'ap50')}), flush=True)
        row['verdict'] = verdict(row)
        report['checkpoints'].append(row)
        common.save_json(out / 'diagnosis.json', report)  # keep partial results if a later checkpoint fails

    md = ['# YOLO26 BN / FP16 诊断', '',
          f"验证集 {len(val)} 张{'（子集，仅冒烟）' if a.limit else ''}；mAP50-95 单位 %。"
          '原生列取自 results.csv 中该断点所在轮（Ultralytics 训练时的 FP16 验证）。', '',
          '| 断点 | 轮 | 原生 mAP50-95 | 原生 val cls loss | 存储 inf/NaN 数 | BN 最大 running_var | 分类卷积最大 |w| | '
          + ' | '.join(f'{v} mAP50-95' for v in variants) + ' | 判读 |',
          '|---|---|---|---|---|---|---|' + '---|' * len(variants) + '---|']
    for row in report['checkpoints']:
        n, s = row['native'], row['stats']
        cells = [row['spec'], fmt(n.get('epoch'), 4), pts(n.get('native_map50_95')), fmt(n.get('val_cls_loss')),
                 str(s['nonfinite_values']), fmt(s['bn_max_running_var']), fmt(s['cls_logit_conv_max_abs'])]
        cells += [pts(row['variants'].get(v, {}).get('ap50_95')) for v in variants]
        md.append('| ' + ' | '.join(cells + [row['verdict']]) + ' |')
    if report['missing']:
        md += ['', '缺少的断点：' + '、'.join(m['spec'] for m in report['missing'])]
    md += ['', 'bn_recal：BN 统计量清零后用训练集干净图片（letterbox 1280，无增强）重估，再以 FP32 推理。'
           '健康断点上它可能小幅升降；只有大幅回升才说明运行统计量损坏。']
    (out / 'diagnosis.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    common.save_json(out / 'diagnosis.json', report)
    print('\n'.join(md))
    print('DIAGNOSIS_WRITTEN', out / 'diagnosis.md', flush=True)


if __name__ == '__main__':
    main()
