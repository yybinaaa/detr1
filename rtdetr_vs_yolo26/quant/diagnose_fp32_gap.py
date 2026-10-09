#!/usr/bin/env python
"""Diagnose an ONNX Runtime FP32 vs PyTorch gap (e.g. A6 seed 43 just over the 0.1-point gate).

Re-runs the full validation set through the same exported ONNX under several ORT settings and
compares each with the PyTorch reference (eval/<selection>_metrics.json and predictions):
  * recorded     - the existing quant/onnxruntime_fp32_* files (no inference);
  * cuda_default - CUDA EP with default options (repeatability of the recorded run);
  * cuda_no_tf32 - CUDA EP with use_tf32=0 (separates TF32 convolutions/GEMMs from the export);
  * cpu          - CPU EP, strict FP32.
Metric deltas use the verification gate's own comparison. Box-level comparison pairs, per image
and class, each candidate box with the unmatched reference box of highest IoU (>= --pair-iou),
in score order, and reports score differences and unpaired boxes. Results go to quant/fp32_gap/
only; quant/fp32_verification.json and the TensorRT gate are never touched.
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
from quant.evaluate_backend import OnnxRuntimeBackend  # noqa: E402
from quant.fp32_verification import compare_metrics  # noqa: E402

VARIANTS = {
    'recorded': None,
    'cuda_default': ('cuda', {}),
    'cuda_no_tf32': ('cuda', {'use_tf32': 0}),
    'cpu': ('cpu', None),
}


def infer(onnx_path, device, cuda_options, family, images):
    backend = OnnxRuntimeBackend(onnx_path, device, cuda_options=cuda_options)
    options = backend.session.get_provider_options()
    results, ids = [], []
    started = time.time()
    for n, info in enumerate(images, 1):
        x, meta, (w, h) = pipeline.PREPROCESS[family](common.DATA_ROOT / 'images/val' / info['file_name'])
        results.extend(pipeline.postprocess(family, backend(x), meta, w, h, info['id']))
        ids.append(info['id'])
        if n % 100 == 0:
            print('FP32_GAP_INFER', n, len(images), flush=True)
    return {'ids': ids, 'results': results, 'providers': backend.providers, 'provider_options': options,
            'seconds': time.time() - started}


def iou_matrix(a, b):
    """a: [N,4], b: [M,4] COCO xywh -> [N,M] IoU."""
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def group(results, min_score):
    out = {}
    for r in results:
        if r['score'] >= min_score:
            out.setdefault((r['image_id'], r['category_id']), []).append(r)
    return out


def compare_boxes(reference, candidate, pair_iou, min_score):
    ref, cand = group(reference, min_score), group(candidate, min_score)
    score_diff, ious, unpaired_ref, unpaired_cand = [], [], [], []
    for key in sorted(set(ref) | set(cand)):
        r = sorted(ref.get(key, []), key=lambda d: -d['score'])
        c = sorted(cand.get(key, []), key=lambda d: -d['score'])
        if not r or not c:
            unpaired_ref += [d['score'] for d in r]
            unpaired_cand += [d['score'] for d in c]
            continue
        m = iou_matrix(np.array([d['bbox'] for d in c], float), np.array([d['bbox'] for d in r], float))
        used = np.zeros(len(r), bool)
        for i in range(len(c)):
            row = np.where(used, -1.0, m[i])
            j = int(row.argmax())
            if row[j] >= pair_iou:
                used[j] = True
                score_diff.append(c[i]['score'] - r[j]['score'])
                ious.append(row[j])
            else:
                unpaired_cand.append(c[i]['score'])
        unpaired_ref += [r[j]['score'] for j in np.flatnonzero(~used)]
    diff = np.abs(np.asarray(score_diff)) if score_diff else np.zeros(0)
    return {
        'min_score': min_score, 'pair_iou': pair_iou,
        'reference_boxes': sum(len(v) for v in ref.values()), 'candidate_boxes': sum(len(v) for v in cand.values()),
        'paired': len(score_diff),
        'abs_score_diff': ({'mean': float(diff.mean()), 'p95': float(np.quantile(diff, 0.95)), 'max': float(diff.max())}
                           if diff.size else None),
        'mean_signed_score_diff': float(np.mean(score_diff)) if score_diff else None,
        'pair_iou_mean': float(np.mean(ious)) if ious else None,
        'pair_iou_min': float(np.min(ious)) if ious else None,
        'unpaired_reference': len(unpaired_ref), 'unpaired_candidate': len(unpaired_cand),
        'max_unpaired_reference_score': max(unpaired_ref, default=None),
        'max_unpaired_candidate_score': max(unpaired_cand, default=None),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exp')
    p.add_argument('--seed', type=int)
    p.add_argument('--run')
    p.add_argument('--variants', nargs='+', choices=list(VARIANTS), default=list(VARIANTS))
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--pair-iou', type=float, default=0.9)
    p.add_argument('--eval-python', default=str(common.ROOT / 'benchmarks/.venv/bin/python'))
    a = p.parse_args()
    if a.device == 'cuda':
        a.device = 'cuda:0'
    common.verify_split()
    run = common.resolve(a.run) if a.run else common.run_dir(a.exp, a.seed)
    qdir = run / 'quant'
    out_dir = qdir / 'fp32_gap'
    out_dir.mkdir(parents=True, exist_ok=True)
    export = json.loads((qdir / 'export.json').read_text())
    family, onnx = export['family'], Path(export['onnx'])
    if common.sha256(onnx) != export['onnx_sha256']:
        raise SystemExit('ONNX file differs from export.json')
    selection = export.get('weights_selection', 'last')
    selection = selection if selection in ('last', 'best') else 'custom'
    reference_metrics = json.loads((run / f'eval/{selection}_metrics.json').read_text())
    reference_predictions = json.loads(Path(reference_metrics['predictions']).read_text())
    if reference_predictions.get('checkpoint_sha256') != export.get('checkpoint_sha256'):
        raise SystemExit('PyTorch reference used a different checkpoint than the export')
    gt = json.loads(common.annotation_path('val').read_text())
    images = sorted(gt['images'], key=lambda x: x['id'])
    report = {'run': str(run), 'experiment': export.get('experiment'), 'seed': export.get('seed'),
              'family': family, 'onnx': str(onnx), 'onnx_sha256': export['onnx_sha256'],
              'reference_metrics': str(run / f'eval/{selection}_metrics.json'), 'variants': {}}
    for name in a.variants:
        entry = {}
        if name == 'recorded':
            metric_path = qdir / 'onnxruntime_fp32_metrics.json'
            if not metric_path.exists():
                print('FP32_GAP_SKIP recorded: no', metric_path, flush=True)
                continue
            pred_path = Path(json.loads(metric_path.read_text())['predictions'])
        else:
            kind, options = VARIANTS[name]
            device = a.device if kind == 'cuda' else 'cpu'
            try:
                data = infer(onnx, device, options, family, images)
            except Exception as error:  # e.g. use_tf32 unknown to this ORT build
                entry['error'] = f'{type(error).__name__}: {error}'
                report['variants'][name] = entry
                print('FP32_GAP_ERROR', name, entry['error'], flush=True)
                continue
            pred_path = out_dir / f'{name}_predictions.json'
            common.save_json(pred_path, {**data, 'backend': 'onnxruntime', 'precision': 'fp32', 'variant': name,
                                         'engine': str(onnx), 'engine_sha256': export['onnx_sha256']})
            metric_path = out_dir / f'{name}_metrics.json'
            subprocess.run([a.eval_python, str(common.HERE / 'unified_eval.py'), '--predictions', str(pred_path),
                            '--output', str(metric_path)], check=True)
            entry.update(providers=data['providers'], provider_options=data['provider_options'],
                         inference_seconds=data['seconds'])
        candidate = json.loads(metric_path.read_text())
        differences, failures = compare_metrics(reference_metrics, candidate)
        cand_results = json.loads(pred_path.read_text())['results']
        entry.update(
            predictions=str(pred_path), metrics=str(metric_path),
            ap50_95=candidate['ap50_95'], ap50=candidate['ap50'], ar100=candidate['ar100'],
            delta_vs_pytorch={k: v['delta'] for k, v in differences.items() if k.startswith('overall.')},
            gate_failures=failures,
            boxes_vs_pytorch=[compare_boxes(reference_predictions['results'], cand_results, a.pair_iou, s)
                              for s in (0.001, 0.05, 0.3)])
        report['variants'][name] = entry
        print('FP32_GAP', name, json.dumps({'ap50_95': entry['ap50_95'], **entry['delta_vs_pytorch'],
                                           'failures': len(failures)}), flush=True)
    report['pytorch'] = {'ap50_95': reference_metrics['ap50_95'], 'ap50': reference_metrics['ap50'],
                         'ar100': reference_metrics['ar100']}
    report['note'] = ('PyTorch eval keeps the framework default (cuDNN TF32 allowed for convolutions on Ampere+); '
                      'agreement of cpu and cuda_no_tf32 with each other but not with PyTorch points to the reference side.')
    report['environment'] = common.environment_record()
    common.save_json(out_dir / 'fp32_gap_report.json', report)
    lines = ['| variant | AP50:95 | ΔAP50:95 | ΔAP50 | ΔAR100 | gate failures | unpaired ref/cand (score≥0.05) | max |Δscore| (≥0.05) |',
             '|---|---|---|---|---|---|---|---|']
    lines.append(f"| PyTorch reference | {reference_metrics['ap50_95'] * 100:.2f} | | | | | | |")
    for name, e in report['variants'].items():
        if 'error' in e:
            lines.append(f'| {name} | error: {e["error"]} | | | | | | |')
            continue
        d, b = e['delta_vs_pytorch'], e['boxes_vs_pytorch'][1]
        lines.append(f"| {name} | {e['ap50_95'] * 100:.2f} | {d.get('overall.ap50_95', 0) * 100:+.3f} | "
                     f"{d.get('overall.ap50', 0) * 100:+.3f} | {d.get('overall.ar100', 0) * 100:+.3f} | "
                     f"{len(e['gate_failures'])} | {b['unpaired_reference']}/{b['unpaired_candidate']} | "
                     f"{(b['abs_score_diff'] or {}).get('max', float('nan')):.4f} |")
    (out_dir / 'fp32_gap_report.md').write_text(
        f"# FP32 差距诊断：{export.get('experiment')} seed {export.get('seed')}\n\n" + '\n'.join(lines) + '\n\n'
        + 'Δ 单位为百分点，相对 PyTorch 参考；框对比按同图同类 IoU≥' + f'{a.pair_iou} 贪心配对。\n')
    print('FP32_GAP_DONE', out_dir / 'fp32_gap_report.json')


if __name__ == '__main__':
    main()
