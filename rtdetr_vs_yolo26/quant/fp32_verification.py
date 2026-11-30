"""Bind a full ONNX FP32 evaluation to its PyTorch checkpoint and frozen validation split.

Tolerances are absolute metric proportions: 1e-3 means 0.1 percentage points.
The PyTorch reference runs on GPU with batch 4 (TF32 on), ONNX Runtime with batch 1, so
scores differ slightly and boxes near the score/top-300 cut-off can change. That moves
per-class AP of rare classes more than the overall mean, hence a looser per-class bound.
Recall is a count: one ground-truth box gained or lost in a class of ~150 boxes moves the
six-class mean AR by ~0.0011, above 1e-3, so overall AR100/AR50@100 get 2e-3 (A2 seed 42 failed
on +0.00112 while every AP and per-class value passed).
Per class the same holds with fewer boxes: a recall bound tighter than one ground-truth box of that class
cannot be met by a correct backend. Each class's AR100/AR50@100 bound is therefore the class tolerance or one box
(1/n for n boxes of the class in the verification split), whichever is larger. The weld classes have ~150 boxes,
so their bound stays 1 point; NEU-DET's 180-image val has 43-113 boxes per class (#179: NEU-KDG18 seed 44 failed
on rolled-in_scale AR100 -1.017 points = 6 of 590 box-threshold matches, 59 boxes, with AP -0.001 points).
Per-class AP keeps the class tolerance.
A preprocessing or post-processing bug moves AP by whole points and is still caught.
Every difference is recorded. TensorRT construction requires a successful, still-current
verification record.
"""
import json
import math
from pathlib import Path

import common

METRICS = ('ap50_95', 'ap50', 'ar100', 'ar50_100')
DEFAULT_TOLERANCE = 1e-3        # overall metrics: 0.1 percentage points
DEFAULT_RECALL_TOLERANCE = 2e-3  # overall AR100/AR50@100: 0.2 percentage points (about two boxes)
DEFAULT_CLASS_TOLERANCE = 1e-2  # per-class metrics: 1 percentage point
RECALL_METRICS = ('ar100', 'ar50_100')
MAX_TOLERANCE = 2e-2            # beyond 2 points the check no longer separates bugs from noise


def class_box_counts(annotation):
    """Ground-truth boxes per class name in a COCO annotation dict (crowd boxes excluded)."""
    names = {c['id']: c['name'] for c in annotation.get('categories', [])}
    counts = dict.fromkeys(common.CLASSES, 0)
    for box in annotation.get('annotations', []):
        name = names.get(box.get('category_id'))
        if name in counts and not box.get('iscrowd'):
            counts[name] += 1
    return counts


def class_recall_limits(class_boxes, class_tolerance=DEFAULT_CLASS_TOLERANCE):
    """Per-class recall bound: the class tolerance, or one ground-truth box of that class if larger."""
    return {name: max(class_tolerance, 1 / n) if n else class_tolerance for name, n in (class_boxes or {}).items()}


def compare_metrics(reference, candidate, tolerance=DEFAULT_TOLERANCE, class_tolerance=DEFAULT_CLASS_TOLERANCE,
                    recall_tolerance=DEFAULT_RECALL_TOLERANCE, class_boxes=None):
    for value in (tolerance, class_tolerance, recall_tolerance):
        if not math.isfinite(value) or not 0 <= value <= MAX_TOLERANCE:
            raise ValueError(f'FP32 tolerances must be between 0 and {MAX_TOLERANCE:g} ({MAX_TOLERANCE * 100:g} percentage points)')
    recall_limits = class_recall_limits(class_boxes, class_tolerance)
    differences = {}
    failures = []
    if set(reference.get('per_class', {})) != set(common.CLASSES) or set(candidate.get('per_class', {})) != set(common.CLASSES):
        raise ValueError('FP32 verification requires all six per-class metric records')
    scopes = [('overall', reference, candidate)]
    scopes += [(name, reference['per_class'][name], candidate['per_class'][name]) for name in common.CLASSES]
    for scope, old, new in scopes:
        for key in METRICS:
            a, b = old.get(key), new.get(key)
            if a is None or b is None or not all(isinstance(x, (int, float)) and math.isfinite(x) and 0 <= x <= 1 for x in (a, b)):
                raise ValueError(f'FP32 verification needs valid {scope}.{key}; regenerate both full evaluations')
            delta = float(b) - float(a)
            differences[f'{scope}.{key}'] = {'pytorch': float(a), 'onnx_fp32': float(b), 'delta': delta,
                                          'delta_percentage_points': delta * 100}
            if scope == 'overall':
                limit = recall_tolerance if key in RECALL_METRICS else tolerance
            else:
                limit = recall_limits.get(scope, class_tolerance) if key in RECALL_METRICS else class_tolerance
            if abs(delta) > limit + 1e-12:
                failures.append(f'{scope}.{key}: delta {delta:+.8g} > tolerance {limit:g}')
    return differences, failures


def _read(path):
    return json.loads(Path(path).read_text())


def _binding(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': common.sha256(path)}


def verify_fp32(run, candidate_metrics_path, onnx_path=None, *, full_validation=True, tolerance=DEFAULT_TOLERANCE,
                class_tolerance=DEFAULT_CLASS_TOLERANCE, recall_tolerance=DEFAULT_RECALL_TOLERANCE):
    run = Path(run)
    destination = run / 'quant/fp32_verification.json'
    if not full_validation:
        report = {'status': 'not_verified', 'reason': 'A validation subset cannot authorize TensorRT construction',
                  'candidate_metrics': str(candidate_metrics_path), 'full_validation': False}
        common.save_json(run / 'quant/fp32_verification_smoke.json', report)
        return report
    report = {'status': 'failed', 'full_validation': True, 'tolerance': tolerance,
              'tolerance_percentage_points': tolerance * 100, 'recall_tolerance': recall_tolerance,
              'recall_tolerance_percentage_points': recall_tolerance * 100, 'class_tolerance': class_tolerance,
              'class_tolerance_percentage_points': class_tolerance * 100, 'metric_definition': 'COCO maxDets=100'}
    try:
        fingerprint = common.verify_split()
        export = _read(run / 'quant/export.json')
        onnx = Path(onnx_path or export['onnx'])
        checkpoint = Path(export['checkpoint'])
        if common.sha256(onnx) != export['onnx_sha256']:
            raise ValueError('ONNX file differs from export.json')
        checkpoint_hash = common.sha256(checkpoint)
        if checkpoint_hash != export.get('checkpoint_sha256'):
            raise ValueError('Exported checkpoint differs from export.json; re-export the model')
        if export.get('split_fingerprint') != fingerprint:
            raise ValueError('Export did not use the current frozen split; re-export the model')
        selection = export.get('weights_selection', 'last')
        selection = selection if selection in ('last', 'best') else 'custom'
        reference_path = run / f'eval/{selection}_metrics.json'
        reference, candidate = _read(reference_path), _read(candidate_metrics_path)
        annotation = common.annotation_path('val')
        annotation_data = _read(annotation)
        expected_images = len(annotation_data['images'])
        class_boxes = class_box_counts(annotation_data)
        report.update(class_boxes=class_boxes, class_recall_tolerance=class_recall_limits(class_boxes, class_tolerance))
        for label, metric in [('PyTorch', reference), ('ONNX', candidate)]:
            if metric.get('images') != expected_images:
                raise ValueError(f'{label} evaluated {metric.get("images")} images; expected {expected_images}')
            if metric.get('annotations_sha256') != common.sha256(annotation):
                raise ValueError(f'{label} validation annotation hash differs')
        reference_predictions_path = Path(reference['predictions'])
        reference_predictions = _read(reference_predictions_path)
        if reference_predictions.get('checkpoint_sha256') != checkpoint_hash:
            raise ValueError('PyTorch reference used a different checkpoint; regenerate its predictions/evaluation')
        if reference_predictions.get('split_fingerprint') != fingerprint:
            raise ValueError('PyTorch reference used a different frozen split')
        if reference_predictions.get('experiment') != export['experiment'] or reference_predictions.get('seed') != export['seed']:
            raise ValueError('PyTorch reference experiment/seed differs from exported model')
        candidate_predictions_path = Path(candidate['predictions'])
        candidate_predictions = _read(candidate_predictions_path)
        if candidate_predictions.get('backend') != 'onnxruntime' or candidate_predictions.get('precision') != 'fp32':
            raise ValueError('Candidate must come from ONNX Runtime FP32')
        if common.sha256(candidate_predictions['engine']) != common.sha256(onnx):
            raise ValueError('Candidate predictions used another ONNX file')
        differences, failures = compare_metrics(reference, candidate, tolerance, class_tolerance, recall_tolerance,
                                                class_boxes)
        report.update(experiment=export['experiment'], seed=export['seed'], weights_selection=selection,
                      images=expected_images, split_fingerprint=fingerprint, differences=differences,
                      max_abs_delta_overall=max(abs(v['delta']) for k, v in differences.items() if k.startswith('overall.')),
                      max_abs_delta_class=max(abs(v['delta']) for k, v in differences.items() if not k.startswith('overall.')),
                      bindings={
                          'onnx': _binding(onnx), 'checkpoint': _binding(checkpoint),
                          'export': _binding(run / 'quant/export.json'), 'annotations': _binding(annotation),
                          'reference_metrics': _binding(reference_path), 'candidate_metrics': _binding(candidate_metrics_path),
                          'reference_predictions': _binding(reference_predictions_path),
                          'candidate_predictions': _binding(candidate_predictions_path),
                      })
        if failures:
            raise ValueError('FP32 metric mismatch: ' + '; '.join(failures))
        report['status'] = 'passed'
    except (KeyError, OSError, TypeError, ValueError, SystemExit) as error:
        report['error'] = str(error)
        common.save_json(destination, report)
        raise ValueError(f'ONNX FP32 verification failed: {error}') from error
    common.save_json(destination, report)
    return report


def require_verified_fp32(run, onnx_path=None):
    path = Path(run) / 'quant/fp32_verification.json'
    if not path.exists():
        raise ValueError('Run a full quant-eval --backend onnxruntime --precision fp32 before building TensorRT')
    record = _read(path)
    if record.get('status') != 'passed' or not record.get('full_validation'):
        raise ValueError('ONNX FP32 verification has not passed for the full validation split')
    if record.get('split_fingerprint') != common.verify_split():
        raise ValueError('Frozen dataset differs from the verified FP32 reference')
    for name, binding in record['bindings'].items():
        if common.sha256(binding['path']) != binding['sha256']:
            raise ValueError(f'FP32 verification is stale: {name} changed; repeat full verification')
    if onnx_path is not None and common.sha256(onnx_path) != record['bindings']['onnx']['sha256']:
        raise ValueError('TensorRT would use another ONNX file')
    return record


QAT_SKIP_REASON = ('QAT exports carry Q/DQ nodes: quantization turns the tiny numeric differences between PyTorch '
                   'and ONNX Runtime into flipped INT8 steps (TF32 alone moves the fake-quantized AP by 0.11 pp, '
                   '#165), so the FP32 tolerances cannot hold. The ONNX Runtime check is skipped for them (user '
                   'decision 2026-11-28, #165); the reported number is the TensorRT INT8 engine itself.')


def qat_export_binding(run):
    """What stands in for the FP32 verification of a QAT (Q/DQ) export: the export must be unchanged since
    export.json, and nothing was compared."""
    run = Path(run)
    export = _read(run / 'quant/export.json')
    onnx = Path(export['onnx'])
    if not onnx.is_file() or common.sha256(onnx) != export.get('onnx_sha256'):
        raise ValueError('QAT export changed since quant/export.json; export again')
    return {'status': 'skipped', 'reason': QAT_SKIP_REASON, 'full_validation': False,
            'bindings': {'onnx': _binding(onnx)}}


def require_qat_engine(run, precision):
    """A QAT run's TensorRT engine: explicit Q/DQ, built from the run's current export, unchanged since."""
    record = qat_export_binding(run)
    run = Path(run)
    build = _read(run / f'quant/{precision}_build.json')
    if (build.get('precision'), build.get('quantization')) != (precision, 'explicit_qdq') or \
            build.get('onnx_sha256') != record['bindings']['onnx']['sha256']:
        raise ValueError('TensorRT engine was not built from this QAT export as explicit Q/DQ; rebuild the engine')
    path = run / f'quant/{precision}.engine'
    if common.sha256(path) != build.get('engine_sha256'):
        raise ValueError('TensorRT engine hash differs from its build record; rebuild the engine')
    return record


def require_verified_engine(run, precision, tag=None):
    """tag: the engine's file stem when it is not the precision itself (mixed-precision variants, e.g.
    'int8_fp16-backbone', quant/precision_segments.py)."""
    record = require_verified_fp32(run)
    run = Path(run)
    tag = tag or precision
    build = _read(run / f'quant/{tag}_build.json')
    if build.get('precision') != precision or build.get('onnx_sha256') != record['bindings']['onnx']['sha256']:
        raise ValueError('TensorRT engine was built from another export; rebuild the engine')
    if build.get('artifact_tag', precision) != tag:
        raise ValueError(f'{tag}_build.json describes engine {build.get("artifact_tag")}; rebuild the engine')
    path = run / f'quant/{tag}.engine'
    if common.sha256(path) != build.get('engine_sha256'):
        raise ValueError('TensorRT engine hash differs from its build record; rebuild the engine')
    return record
