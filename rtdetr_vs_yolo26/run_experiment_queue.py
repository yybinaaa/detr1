#!/usr/bin/env python
"""Serial, resumable weld-only comparison queue; no automatic schedule extension.

Run with the existing DETR Python environment, from the server's detr directory:
  python rtdetr_vs_yolo26/run_experiment_queue.py --batch-plan reports/batch_plan.json --check
  python rtdetr_vs_yolo26/run_experiment_queue.py --batch-plan reports/batch_plan.json
  python rtdetr_vs_yolo26/run_experiment_queue.py --batch-plan reports/batch_plan.json --resume

Stage 1 runs the nine seed-42 recipes. Stage 2 adds seeds 43 and 44 for the
selected RT-DETR-R50/R18 and YOLO26-l/x recipes (17 runs total). YOLO26-n is
the scale reference only. Any failure stops the queue for human review.
"""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import common
import resume_guard

STAGE1 = ('A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'B1_l', 'B1_x', 'B2')
STAGE2_SCALES = ('RT-DETR-R50', 'RT-DETR-R18', 'YOLO26-l', 'YOLO26-x')
METRICS = ('ap50_95', 'ap50', 'ar100', 'ar50_100')
PROTOCOL = {'version': 1, 'data': 'data/weld_only', 'classes': common.CLASSES,
            'input_size': 1280, 'effective_batch': 6, 'rtdetr_epochs': 120,
            'yolo_epochs': 200, 'early_stop_patience': 0, 'primary': 'last_epoch_EMA',
            'stage1_seed': 42, 'stage2_seeds': [43, 44], 'stage2_scales': STAGE2_SCALES,
            'metric_keys': METRICS, 'formal_validation': 'all_frozen_val_images'}


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise ValueError(f'Missing or invalid JSON: {path}') from error


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def require_equal(actual, expected, label):
    if canonical(actual) != canonical(expected):
        raise ValueError(f'{label} differs from the current comparison protocol')


def require_subset(actual, expected, label, ignored=()):
    for key, value in expected.items():
        if key not in ignored:
            require_equal(actual.get(key), value, f'{label} {key}')


def batch_plan(path, mx):
    plan = {key: 6 for key in STAGE1}
    if path:
        data = read_json(path)
        supplied = data.get('physical_batch', data)
        if not isinstance(supplied, dict) or set(supplied) - set(mx['experiments']):
            raise ValueError('Batch plan must map experiment IDs to physical batch sizes')
        plan.update(supplied)
    for key, value in plan.items():
        if type(value) is not int or value not in (1, 2, 3, 6):
            raise ValueError(f'{key}: physical batch must be 1, 2, 3 or 6 (effective batch 6)')
    return plan


def expected_config(exp, seed, out, physical_batch):
    """Pure configuration construction: no model import or CUDA allocation."""
    if exp['family'] == 'rtdetr':
        cfg = read_json(common.repo_path(exp['train_config']))
        cfg.update(seed=seed, epochs=exp['epochs'], lr_drop=exp['lr_drop'],
                   early_stop_patience=0, dataset_root=str(common.DATA_ROOT),
                   batch_size=physical_batch, native_config=str(common.repo_path(exp['native_config'])),
                   comparison={'experiment': exp['id'], 'title': exp['title'],
                               'resize': exp['resize'], 'augment': exp['augment'],
                               'weights': str(common.resolve(exp['weights'])),
                               'weights_rule': 'last-epoch EMA (checkpoint.pth["ema"]) is the reported number'})
        return cfg
    base = common.load_yaml(common.REPO / 'benchmarks/weld_only/yolo_config.yaml')
    recipe = common.load_yaml(common.repo_path(exp['train_config']))
    cfg = {'experiment': copy.deepcopy(base['experiment']), 'train': copy.deepcopy(recipe['train'])}
    cfg['experiment'].update(model=exp['model'], checkpoint=str(common.resolve(exp['weights'])),
                             checkpoint_sha256=exp['weights_sha256'], output=str(out),
                             comparison_experiment=exp['id'])
    cfg['train'].update(seed=seed, epochs=exp['epochs'], data=str(common.DATA_ROOT / 'data.yaml'),
                        batch=physical_batch, nbs=6)
    return cfg


def dataset_context(mx):
    expected_root = (common.ROOT / 'data/weld_only').resolve()
    require_equal(str(common.DATA_ROOT.resolve()), str(expected_root), 'Dataset root')
    require_equal(common.CLASSES, ['overlap', 'porosity', 'slag', 'spatter', 'undercut', 'weld'], 'Classes')
    require_equal(mx['input_size'], 1280, 'Input size')
    require_equal(mx['output_root'], 'outputs/rtdetr_vs_yolo26', 'Isolated comparison output root')
    require_equal(list(mx['stages'][1]['experiments']), list(STAGE1), 'Stage-1 recipes')
    require_equal(mx['stages'][1]['seeds'], [42], 'Stage-1 seed')
    require_equal(mx['stages'][2]['seeds'], [43, 44], 'Stage-2 seeds')
    ids = {}
    for split in ('train', 'val'):
        gt = read_json(common.annotation_path(split))
        cats = sorted(gt['categories'], key=lambda item: item['id'])
        require_equal([cat['name'] for cat in cats], common.CLASSES, f'{split} categories')
        require_equal([cat['id'] for cat in cats], list(range(6)), f'{split} class IDs')
        category_ids = {cat['id'] for cat in cats}
        if any(ann['category_id'] not in category_ids for ann in gt['annotations']):
            raise ValueError(f'{split} contains annotations outside the six weld categories')
        images_root = (common.DATA_ROOT / 'images' / split).resolve()
        ids[split] = sorted(im['id'] for im in gt['images'])
        if not ids[split] or len(ids[split]) != len(set(ids[split])):
            raise ValueError(f'{split} must contain unique image IDs')
        for im in gt['images']:
            path = (images_root / im['file_name']).resolve()
            if not path.is_relative_to(images_root) or not path.is_file():
                raise ValueError(f'{split} image is missing or outside its weld directory: {path}')
    data = common.load_yaml(common.DATA_ROOT / 'data.yaml')
    names = data['names']
    if isinstance(names, dict):
        names = [names[key] for key in sorted(names)]
    require_equal(names, common.CLASSES, 'YOLO dataset classes')
    yolo_root = Path(data.get('path', common.DATA_ROOT))
    if not yolo_root.is_absolute():
        yolo_root = common.DATA_ROOT / yolo_root
    require_equal(str(yolo_root.resolve()), str(expected_root), 'YOLO dataset path')
    for split in ('train', 'val'):
        value = data[split]
        if not isinstance(value, str):
            raise ValueError(f'YOLO {split} must reference its weld images directory')
        path = Path(value)
        path = path if path.is_absolute() else yolo_root / path
        require_equal(str(path.resolve()), str((common.DATA_ROOT / 'images' / split).resolve()), f'YOLO {split}')
    return {'fingerprint': common.verify_split(), 'image_ids': ids,
            'manifest_sha256': common.split_manifest_sha256()}


def queue_identity(mx, batches, context):
    files = {}
    for key in STAGE1:
        exp = common.experiment(key)
        expected_epochs = 120 if exp['family'] == 'rtdetr' else 200
        require_equal(exp['epochs'], expected_epochs, f'{key} epoch schedule')
        cfg = expected_config(exp, 42, common.run_dir(key, 42), batches[key])
        if exp['family'] == 'rtdetr':
            require_equal(cfg['size'], 1280, f'{key} size')
            require_equal(cfg['classes'], common.CLASSES, f'{key} classes')
            require_equal(cfg['num_classes'], 6, f'{key} class count')
            require_equal(cfg['effective_batch_size'], 6, f'{key} effective batch')
            require_equal(cfg['lr_drop'], 100, f'{key} LR drop')
        else:
            require_equal(cfg['train']['imgsz'], 1280, f'{key} size')
            require_equal(cfg['train']['patience'], 0, f'{key} early stopping')
            require_equal(cfg['experiment']['classes'], common.CLASSES, f'{key} classes')
            require_equal(cfg['train']['nbs'], 6, f'{key} effective batch')
        for name in ('train_config', 'native_config'):
            if exp.get(name):
                files[exp[name]] = common.sha256(common.repo_path(exp[name]))
        common.checked_weights(exp)
    files['benchmarks/weld_only/yolo_config.yaml'] = common.sha256(common.REPO / 'benchmarks/weld_only/yolo_config.yaml')
    for name in ('yolo_training_adapter.py', 'train_yolo.py', 'train_rtdetr.py', 'rtdetr_lib.py',
                 'common.py', 'benchmark_run.py', 'run_experiment_queue.py'):
        path = common.HERE / name
        if path.is_file():
            files[f'rtdetr_vs_yolo26/{name}'] = common.sha256(path)
    return {'protocol': PROTOCOL, 'experiments': mx['experiments'], 'main_table': mx['main_table'],
            'output_root': mx['output_root'],
            'physical_batch': batches, 'config_sha256': files, 'dataset_root': str(common.DATA_ROOT.resolve()),
            'split_fingerprint': context['fingerprint'], 'manifest_sha256': context['manifest_sha256']}


def checkpoints(run, family):
    if family == 'rtdetr':
        return {'last': run / 'checkpoint.pth', 'best': run / 'best.pth'}
    return {'last': run / 'weights/last.pt', 'best': run / 'weights/best.pt'}


def inspect_run(exp, seed, batches, context):
    """Read-only identity/configuration check before reusing any existing result."""
    run = common.run_dir(exp['id'], seed)
    if not run.exists() or not any(not p.name.startswith('.aborted_') for p in run.iterdir()):
        return {'run': str(run), 'training_complete': False, 'resume_checkpoint': None}
    record = read_json(run / 'comparison_run.json')
    resume_guard._check_record(record, exp, seed, context['fingerprint'], False)
    require_equal(record['epochs'], exp['epochs'], f'{run.name} epochs')
    require_equal(record.get('physical_batch'), batches[exp['id']], f'{run.name} physical batch')
    cfg = expected_config(exp, seed, run, batches[exp['id']])
    cfg_path = run / ('experiment_config/configs/rtdetr.json' if exp['family'] == 'rtdetr'
                      else 'experiment_config/yolo_config.yaml')
    previous = read_json(cfg_path) if exp['family'] == 'rtdetr' else common.load_yaml(cfg_path)
    require_equal(previous, cfg, f'{run.name} generated training configuration')
    if exp['family'] == 'rtdetr':
        native = run / 'experiment_config/configs/rtdetr_native.yml'
        require_equal(common.sha256(native), common.sha256(common.repo_path(exp['native_config'])), f'{run.name} native config')
    report_path = run / 'run_report.json'
    report = read_json(report_path) if report_path.is_file() else {}
    status = 'success' if exp['family'] == 'rtdetr' else 'completed'
    done = report.get('training_completed') is True and report.get('status') == status
    history = run / ('metrics.jsonl' if exp['family'] == 'rtdetr' else 'results.csv')
    rows = []
    if history.is_file():
        if exp['family'] == 'rtdetr':
            rows = [json.loads(line) for line in history.read_text().splitlines() if line.strip()]
        else:
            with history.open() as handle:
                rows = list(csv.DictReader(handle))
    if rows:
        epochs = [int(float(row['epoch'])) for row in rows]
        if epochs != list(range(1, len(rows) + 1)) or len(rows) > exp['epochs']:
            raise ValueError(f'{run.name} has inconsistent or overlong epoch history')
    if done:
        require_equal(len(rows), exp['epochs'], f'{run.name} completed epoch count')
        require_equal(report.get('epochs_completed'), exp['epochs'], f'{run.name} report epoch count')
        if report.get('early_stopped'):
            raise ValueError(f'{run.name} used early stopping')
        if int(report.get('optimizer_updates', 0)) <= 0:
            raise ValueError(f'{run.name} completed without optimizer updates')
        if exp['family'] == 'rtdetr':
            # train.py augments cfg and renames its generic experiment field;
            # the comparison identity remains in cfg['comparison'].
            require_subset(report.get('config', {}), cfg, f'{run.name} trainer configuration', ignored=('experiment',))
            require_equal(report['config'].get('max_train_batches'), 0, f'{run.name} full training batches')
            require_equal(report['config'].get('max_val_images'), 0, f'{run.name} full validation')
        else:
            require_subset(report.get('train_settings', {}), cfg['train'], f'{run.name} actual training settings')
            require_equal(report.get('classes'), common.CLASSES, f'{run.name} trainer classes')
            require_equal(report.get('initial_checkpoint_sha256'), exp['weights_sha256'], f'{run.name} COCO initialization')
            require_equal(report.get('annotation_sha256'),
                          {split: context['fingerprint'][f'instances_{split}.json'] for split in ('train', 'val')},
                          f'{run.name} trainer annotations')
            resource_path = run / 'epoch_resources.jsonl'
            resources = [json.loads(line) for line in resource_path.read_text().splitlines() if line.strip()]
            resource_epochs = [row['epoch'] for row in resources]
            planned = int(exp['epochs'])
            # Ultralytics final_eval invokes on_fit_epoch_end again after the
            # training loop. Retain and validate its extra final-epoch samples;
            # intermediate duplicates, missing epochs and reordered history fail.
            require_equal(resource_epochs[:planned], list(range(1, planned + 1)), f'{run.name} batch history')
            if any(epoch != planned for epoch in resource_epochs[planned:]):
                raise ValueError(f'{run.name} batch history has invalid samples after the final epoch')
            for row in resources:
                require_equal(row.get('physical_batch_size'), batches[exp['id']], f'{run.name} epoch {row["epoch"]} actual batch')
                require_equal(row.get('gradient_accumulation'), 6 // batches[exp['id']], f'{run.name} epoch {row["epoch"]} accumulation')
                require_equal(row.get('effective_batch_size'), 6, f'{run.name} epoch {row["epoch"]} nominal effective batch')
        for path in checkpoints(run, exp['family']).values():
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(f'{run.name} completed without a valid checkpoint file: {path}')
    resume = None
    candidates = ([run / 'training_pending.pth', run / 'checkpoint.pth'] if exp['family'] == 'rtdetr'
                  else [run / 'weights/last.pt'])
    if not done:
        resume = next((path for path in candidates if path.is_file() and path.stat().st_size), None)
        if resume is None:
            # The launcher will archive these metadata-only remnants after its own check.
            resume_guard._check_unstarted_attempt(run, exp, seed, False)
    return {'run': str(run), 'training_complete': done, 'resume_checkpoint': str(resume) if resume else None,
            'epochs_completed': len(rows)}


def validate_metrics(report, context):
    require_equal(report.get('images'), len(context['image_ids']['val']), 'Full validation image count')
    require_equal(report.get('annotations_sha256'), context['fingerprint']['instances_val.json'], 'Validation annotations')
    require_equal(report.get('split_fingerprint'), context['fingerprint'], 'Evaluation split fingerprint')
    settings = report.get('settings', {})
    require_equal(settings.get('area'), 'all', 'COCO area')
    require_equal(settings.get('coco_summary_max_dets'), 100, 'COCO maxDets')
    require_equal(sorted(report.get('per_class', {})), sorted(common.CLASSES), 'Evaluation classes')
    for scope, values in [('overall', report), *report['per_class'].items()]:
        for key in METRICS:
            value = values.get(key)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f'{scope}: invalid or missing full-report metric {key}')


def evaluate_identity(run, exp, seed, tag, context):
    pred_path, metrics_path = run / f'eval/{tag}_predictions.json', run / f'eval/{tag}_metrics.json'
    pred, metrics = read_json(pred_path), read_json(metrics_path)
    ck = checkpoints(run, exp['family'])[tag]
    require_equal(pred.get('experiment'), exp['id'], 'Prediction experiment')
    require_equal(pred.get('seed'), seed, 'Prediction seed')
    require_equal(pred.get('checkpoint_sha256'), common.sha256(ck), 'Prediction checkpoint')
    require_equal(pred.get('split_fingerprint'), context['fingerprint'], 'Prediction split')
    ids = pred.get('ids', [])
    require_equal(sorted(ids), context['image_ids']['val'], 'Prediction image IDs')
    validate_metrics(metrics, context)
    return {'experiment': exp['id'], 'seed': seed, 'weights_selection': tag,
            'checkpoint_sha256': pred['checkpoint_sha256'], 'predictions_sha256': common.sha256(pred_path),
            'metrics_sha256': common.sha256(metrics_path), 'split_fingerprint': context['fingerprint'],
            'metric_protocol': list(METRICS)}


def cached_evaluation(run, exp, seed, tag, context):
    receipt = run / f'eval/{tag}_queue_receipt.json'
    if not receipt.is_file():
        return False
    require_equal(read_json(receipt), evaluate_identity(run, exp, seed, tag, context), 'Cached evaluation receipt')
    return True


def archive_evaluation(run, tag):
    """Retain prior/manual/partial reports before recomputing, never overwrite them."""
    paths = [run / f'eval/{tag}_{suffix}.json' for suffix in ('predictions', 'metrics', 'queue_receipt')]
    present = [path for path in paths if path.exists()]
    if present:
        folder = run / 'eval' / f'.queue_archived_{tag}_{time.time_ns()}'
        folder.mkdir()
        for path in present:
            path.rename(folder / path.name)


def select_stage2(mx, context):
    selected = {}
    for scale in STAGE2_SCALES:
        candidates = mx['main_table'][scale]
        scores = []
        for key in candidates:
            exp, run = common.experiment(key), common.run_dir(key, 42)
            if not cached_evaluation(run, exp, 42, 'last', context):
                raise ValueError(f'{key} seed 42 lacks a verified complete last-EMA evaluation')
            scores.append((read_json(run / 'eval/last_metrics.json')['ap50_95'], key))
        # Ties retain the matrix's declared candidate order.
        selected[scale] = max(scores, key=lambda item: item[0])[1]
    return selected


def performance_identity(run, exp, seed, context):
    path = run / 'performance/last_fp32.json'
    report = read_json(path)
    require_equal(report.get('schema'), 'trained_checkpoint_benchmark_v1', 'Performance schema')
    for key, expected in {'experiment': exp['id'], 'family': exp['family'], 'seed': seed,
                          'weights_selection': 'last', 'precision': 'fp32', 'formal': True,
                          'classes': common.CLASSES, 'input': [1, 3, 1280, 1280],
                          'split_fingerprint': context['fingerprint']}.items():
        require_equal(report.get(key), expected, f'Performance {key}')
    require_equal(report.get('isolation', {}).get('valid'), True, 'GPU isolation')
    if report.get('isolation', {}).get('checks', 0) < 1:
        raise ValueError('Performance has no actual GPU isolation observations')
    require_equal(report.get('checkpoint_sha256'), common.sha256(checkpoints(run, exp['family'])['last']), 'Performance checkpoint')
    if not str(report.get('device', '')).startswith('cuda'):
        raise ValueError('Formal performance requires the CUDA device')
    for key in ('params_m', 'partial_gflops'):
        value = report.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'Invalid measured performance {key}')
    for phase in ('pure_forward', 'pipeline'):
        measured = report.get(phase, {})
        require_equal(measured.get('runs'), 100, f'{phase} measured calls')
        require_equal(measured.get('warmup'), 20, f'{phase} warmup')
        require_equal(measured.get('batch'), 1, f'{phase} inference batch')
        for key in ('mean', 'p95', 'fps'):
            value = measured.get(key)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{phase} lacks a valid measured {key}')
        for subsystem in ('nvml_process', 'pytorch_allocator'):
            memory = measured.get('memory', {}).get(subsystem, {})
            require_equal(memory.get('status'), 'measured', f'{phase} {subsystem} memory')
            fields = ('peak_mib',) if subsystem == 'nvml_process' else ('allocated_peak_mib', 'reserved_peak_mib')
            for field in fields:
                value = memory.get(field)
                if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                    raise ValueError(f'{phase} {subsystem} has no valid {field}')
    return {'experiment': exp['id'], 'seed': seed, 'weights_selection': 'last', 'precision': 'fp32',
            'checkpoint_sha256': report['checkpoint_sha256'], 'report_sha256': common.sha256(path),
            'split_fingerprint': context['fingerprint'], 'runs': 100, 'warmup': 20}


def cached_performance(run, exp, seed, context):
    receipt = run / 'performance/last_fp32_queue_receipt.json'
    if not receipt.is_file():
        return False
    require_equal(read_json(receipt), performance_identity(run, exp, seed, context), 'Cached performance receipt')
    return True


def performance_command(exp, seed):
    env_script = common.REPO / 'benchmarks/weld_only' / ('env.sh' if exp['family'] == 'rtdetr' else 'yolo_env.sh')
    python = (Path(sys.executable) if exp['family'] == 'rtdetr'
              else common.REPO / 'benchmarks/weld_only/.venv_yolo/bin/python')
    return ['bash', '-c', 'source "$1"; exec "$2" -u "$3" "${@:4}"', 'comparison-benchmark',
            str(env_script), str(python), str(common.HERE / 'benchmark_run.py'),
            '--exp', exp['id'], '--seed', str(seed), '--weights', 'last', '--precision', 'fp32',
            '--warmup', '20', '--runs', '100']


def checkpoint_verification_command(exp, seed):
    command = performance_command(exp, seed)
    command[6] = str(common.HERE / 'run_experiment_queue.py')
    return command[:7] + ['--verify-checkpoints', '--exp', exp['id'], '--seed', str(seed)]


def verify_checkpoint_contents(exp, seed, run, cfg, context):
    """Load actual checkpoint identities in the matching family's Python environment.

    Generated metadata alone does not prove a weight belongs to that seed. In
    particular, identical architecture weights from a different seed load strictly.
    """
    import torch
    for tag, path in checkpoints(run, exp['family']).items():
        ck = torch.load(path, map_location='cpu', weights_only=False)
        if not isinstance(ck, dict):
            raise ValueError(f'{path} does not contain checkpoint metadata')
        if exp['family'] == 'rtdetr':
            actual = ck.get('config', {})
            require_subset(actual, cfg, f'{tag} actual RT checkpoint', ignored=('experiment',))
            require_equal(actual.get('annotations_sha256'),
                          {name: digest for name, digest in context['fingerprint'].items() if name.startswith('instances_')},
                          f'{tag} checkpoint annotations')
            require_equal(actual.get('native_config_sha256'), common.sha256(common.repo_path(exp['native_config'])),
                          f'{tag} checkpoint native model')
            require_equal(actual.get('max_train_batches'), 0, f'{tag} full training checkpoint')
            require_equal(actual.get('max_val_images'), 0, f'{tag} full validation checkpoint')
            if ck.get('evaluation_pending') or not ck.get('ema'):
                raise ValueError(f'{path} is pending evaluation or missing EMA weights')
            epoch = int(ck.get('epoch', -1)) + 1
            if not 1 <= epoch <= exp['epochs'] or (tag == 'last' and epoch != exp['epochs']):
                raise ValueError(f'{path} has the wrong checkpoint epoch')
        else:
            train_args = ck.get('train_args', {})
            # Ultralytics normalises device syntax. This does not change the
            # dataset, model, optimizer, augmentation or schedule identity.
            require_subset(train_args, cfg['train'], f'{tag} actual YOLO checkpoint', ignored=('device',))
            model = ck.get('ema')
            if model is None:
                model = ck.get('model')
            names = getattr(model, 'names', None)
            if isinstance(names, dict):
                names = [names[key] for key in sorted(names)]
            require_equal(names, common.CLASSES, f'{tag} checkpoint classes')
            if exp.get('scale'):
                require_equal(getattr(model, 'yaml', {}).get('scale'), exp['scale'], f'{tag} YOLO checkpoint scale')
        del ck


def performance_table(completed, context):
    """Separate performance table uses the trained checkpoint of each finished run."""
    rows = []
    for entry_key, entry in sorted(completed.items()):
        key, seed_text = entry_key.rsplit('_s', 1)
        seed, exp, run = int(seed_text), common.experiment(key), Path(entry['run'])
        if not cached_performance(run, exp, seed, context):
            raise ValueError(f'{entry_key} has no validated performance receipt')
        report = read_json(run / 'performance/last_fp32.json')
        training = read_json(run / 'run_report.json')
        row = {'run': entry_key, 'experiment': key, 'family': exp['family'], 'seed': seed,
               'stage': entry['stage'], 'weights_selection': 'last', 'precision': 'fp32',
               'params_m': report['params_m'], 'partial_gflops': report['partial_gflops'],
               'total_gflops': None, 'checkpoint_sha256': report['checkpoint_sha256'],
               'annotations_sha256': context['fingerprint']['instances_val.json'],
               'split_fingerprint': context['fingerprint'], 'formal': True,
               'train_physical_batch': entry['physical_batch'], 'train_effective_batch_target': 6,
               'train_allocator_allocated_peak_mib': training.get('peak_allocated_mib', training.get('peak_torch_allocated_mib')),
               'train_allocator_reserved_peak_mib': training.get('peak_reserved_mib', training.get('peak_torch_reserved_mib')),
               'train_allocator_scope': 'training process PyTorch allocator only',
               'performance_report': str(run / 'performance/last_fp32.json')}
        resources = training.get('resources') or training.get('resource_monitor_summary') or {}
        row.update(train_sampled_device_used_peak_mib=resources.get('max_gpu_used_mb'),
                   train_sampled_device_used_scope='whole-device used memory sampled during training; includes other GPU processes')
        for phase in ('pure_forward', 'pipeline'):
            measured = report[phase]
            for metric in ('mean', 'p95', 'fps', 'runs', 'warmup', 'scope'):
                row[f'{phase}_{metric}' + ('_ms' if metric in ('mean', 'p95') else '')] = measured[metric]
            memory = measured['memory']
            allocator, nvml = memory['pytorch_allocator'], memory['nvml_process']
            row.update({f'{phase}_allocated_peak_mib': allocator['allocated_peak_mib'],
                        f'{phase}_reserved_peak_mib': allocator['reserved_peak_mib'],
                        f'{phase}_nvml_process_peak_mib': nvml['peak_mib'],
                        f'{phase}_nvml_scope': nvml['scope'],
                        f'{phase}_allocator_scope': allocator['scope']})
        rows.append(row)
    out = common.resolve(common.matrix()['output_root']) / 'summary'
    out.mkdir(parents=True, exist_ok=True)
    common.save_json(out / 'performance_summary.json', {
        'schema': 'trained_comparison_performance_summary_v1', 'updated_at': now(),
        'protocol': {'weights': 'last EMA', 'precision': 'fp32', 'input': [1, 3, 1280, 1280],
                     'warmup': 20, 'runs': 100, 'total_gflops': None,
                     'nvml_peak': 'current inference PID sampled peak; lower bound',
                     'pipeline_excludes': ['file I/O', 'image decode']}, 'runs': rows})
    path = out / 'performance_summary.csv'
    tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as handle:
        if rows:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            for row in rows:
                writer.writerow({key: canonical(value) if isinstance(value, dict) else value for key, value in row.items()})
    os.replace(tmp, path)


@contextmanager
def queue_lock(path):
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('Another comparison queue is active') from error
        yield


class Queue:
    def __init__(self, identity, batches, context, resume=False):
        self.identity, self.batches, self.context = identity, batches, context
        self.resume = resume
        self.status_path = common.ROOT / 'reports/rtdetr_vs_yolo26/queue_status.json'
        self.log_root = common.ROOT / 'logs/rtdetr_vs_yolo26'
        self.child = None
        self.state = {'created_at': now(), 'identity': identity, 'completed': {}, 'selected_stage2': {},
                      'protocol': PROTOCOL, 'total_runs': 17, 'queue_pid': os.getpid()}
        if self.status_path.exists():
            if not resume:
                raise ValueError(f'Queue state already exists; inspect it and use --resume: {self.status_path}')
            self.state = read_json(self.status_path)
            require_equal(self.state.get('identity'), identity, 'Saved queue identity')
            self.state.update(queue_pid=os.getpid(), resumed_at=now())

    def save(self, **values):
        self.state.update(values, updated_at=now())
        common.save_json(self.status_path, self.state)

    def execute(self, args, log, *, phase, exp=None, seed=None, stage=None):
        self.log_root.mkdir(parents=True, exist_ok=True)
        log.parent.mkdir(parents=True, exist_ok=True)
        # Preserve logs across recovery attempts; the marker separates launches.
        with log.open('a', buffering=1) as handle:
            handle.write(f'\nQUEUE_LAUNCH {now()} {canonical(args)}\n')
            self.child = subprocess.Popen(args, cwd=common.REPO, stdout=handle, stderr=subprocess.STDOUT,
                                          start_new_session=True)
            self.save(status='running', phase=phase, stage=stage, experiment=exp, seed=seed,
                      current_pid=self.child.pid, current_log=str(log), command=args)
            print(f'QUEUE {phase} {exp or "summary"} seed={seed} pid={self.child.pid}', flush=True)
            code = self.child.wait()
            self.child = None
            self.save(current_pid=None, last_exit_code=code)
            if code:
                raise RuntimeError(f'{phase} failed ({code}); review {log}')

    def terminate_child(self):
        child = self.child
        if child is None:
            return
        # Process groups include training workers and evaluation subprocesses.
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
        finally:
            self.child = None

    def summary(self):
        self.execute(['bash', str(common.HERE / 'run.sh'), 'summarize'], self.log_root / 'summary.log', phase='summarize')
        performance_table(self.state['completed'], self.context)

    def run_one(self, key, seed, stage):
        exp, run = common.experiment(key), common.run_dir(key, seed)
        info = inspect_run(exp, seed, self.batches, self.context)
        if run.exists() and any(run.iterdir()) and not self.resume:
            raise ValueError(f'Existing experiment requires --resume: {run}')
        entry_key = f'{key}_s{seed}'
        if not info['training_complete']:
            args = ['bash', str(common.HERE / 'run.sh'), 'train', key, '--seed', str(seed),
                    '--batch-size', str(self.batches[key])]
            if info['resume_checkpoint']:
                args += ['--resume', info['resume_checkpoint']] if exp['family'] == 'rtdetr' else ['--resume']
            self.execute(args, self.log_root / f'{entry_key}_training.log', phase='train', exp=key, seed=seed, stage=stage)
            info = inspect_run(exp, seed, self.batches, self.context)
            if not info['training_complete']:
                raise RuntimeError(f'{entry_key} exited without completing all scheduled epochs')
        self.execute(checkpoint_verification_command(exp, seed), self.log_root / f'{entry_key}_checkpoint_verification.log',
                     phase='verify_checkpoints', exp=key, seed=seed, stage=stage)
        for tag in ('last', 'best'):
            if not cached_evaluation(run, exp, seed, tag, self.context):
                archive_evaluation(run, tag)
                args = ['bash', str(common.HERE / 'run.sh'), 'evaluate', key, '--seed', str(seed), '--weights', tag]
                self.execute(args, self.log_root / f'{entry_key}_{tag}_evaluation.log',
                             phase=f'evaluate_{tag}', exp=key, seed=seed, stage=stage)
                receipt = evaluate_identity(run, exp, seed, tag, self.context)
                common.save_json(run / f'eval/{tag}_queue_receipt.json', receipt)
        if not cached_performance(run, exp, seed, self.context):
            present = [run / f'performance/{name}' for name in ('last_fp32.json', 'last_fp32_queue_receipt.json')
                       if (run / f'performance/{name}').exists()]
            if present:
                folder = run / 'performance' / f'.queue_archived_{time.time_ns()}'
                folder.mkdir()
                for path in present:
                    path.rename(folder / path.name)
            self.execute(performance_command(exp, seed), self.log_root / f'{entry_key}_performance.log',
                         phase='performance_last_fp32', exp=key, seed=seed, stage=stage)
            receipt = performance_identity(run, exp, seed, self.context)
            common.save_json(run / 'performance/last_fp32_queue_receipt.json', receipt)
        self.state['completed'][entry_key] = {'completed_at': now(), 'stage': stage,
                                              'run': str(run), 'epochs': exp['epochs'],
                                              'physical_batch': self.batches[key],
                                              'last_ap50_95': read_json(run / 'eval/last_metrics.json')['ap50_95']}
        self.save(phase='experiment_completed', experiment=key, seed=seed, stage=stage)
        self.summary()

    def run(self):
        self.save(status='running', phase='starting', current_pid=None)
        for key in STAGE1:
            self.run_one(key, 42, 1)
        selected = select_stage2(common.matrix(), self.context)
        if self.state.get('selected_stage2'):
            require_equal(self.state['selected_stage2'], selected, 'Frozen stage-2 recipe selection')
        self.save(selected_stage2=selected)
        for scale in STAGE2_SCALES:
            for seed in (43, 44):
                self.run_one(selected[scale], seed, 2)
        self.summary()
        self.save(status='completed', phase='completed', current_pid=None, finished_at=now(),
                  completed_runs=len(self.state['completed']))
        print('QUEUE_COMPLETED 17 experiments', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--batch-plan', help='JSON mapping experiment ID to physical batch (1/2/3/6)')
    parser.add_argument('--check', action='store_true', help='read-only protocol/data/weights/recovery checks')
    parser.add_argument('--resume', action='store_true', help='reuse only validated matching runs and saved queue state')
    parser.add_argument('--verify-checkpoints', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--exp', help=argparse.SUPPRESS)
    parser.add_argument('--seed', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.verify_checkpoints:
        if args.exp is None or args.seed is None:
            parser.error('Internal checkpoint verification needs --exp and --seed')
        exp, run = common.experiment(args.exp), common.run_dir(args.exp, args.seed)
        meta = read_json(run / 'comparison_run.json')
        cfg = expected_config(exp, args.seed, run, meta['physical_batch'])
        context = {'fingerprint': {f'instances_{split}.json': common.sha256(common.annotation_path(split))
                                  for split in ('train', 'val')}}
        verify_checkpoint_contents(exp, args.seed, run, cfg, context)
        print(f'CHECKPOINT_IDENTITY_PASSED {args.exp} seed={args.seed}', flush=True)
        return
    mx = common.matrix()
    batches = batch_plan(args.batch_plan, mx)
    context = dataset_context(mx)
    identity = queue_identity(mx, batches, context)
    if args.check:
        runs = {f'{key}_s{seed}': inspect_run(common.experiment(key), seed, batches, context)
                for key in STAGE1 for seed in (42, 43, 44)}
        for entry, info in runs.items():
            if info['training_complete']:
                key, seed_text = entry.rsplit('_s', 1)
                seed, exp, run = int(seed_text), common.experiment(key), Path(info['run'])
                checked = subprocess.run(checkpoint_verification_command(exp, seed), cwd=common.REPO,
                                         capture_output=True, text=True)
                if checked.returncode:
                    raise ValueError(f'{entry} checkpoint verification failed: {(checked.stdout + checked.stderr)[-4000:]}')
                for tag in ('last', 'best'):
                    info[f'{tag}_evaluated'] = cached_evaluation(run, exp, seed, tag, context)
                info['performance_measured'] = cached_performance(run, exp, seed, context)
        status_path = common.ROOT / 'reports/rtdetr_vs_yolo26/queue_status.json'
        if status_path.exists():
            require_equal(read_json(status_path).get('identity'), identity, 'Saved queue identity')
        print(canonical({'status': 'CHECK_PASSED', 'planned_runs': 17, 'protocol': PROTOCOL,
                         'physical_batch': batches, 'train_images': len(context['image_ids']['train']),
                         'val_images': len(context['image_ids']['val']), 'existing_runs': runs}), flush=True)
        return
    lock_path = common.ROOT / 'reports/rtdetr_vs_yolo26/queue.lock'
    with queue_lock(lock_path):
        queue = Queue(identity, batches, context, args.resume)
        def interrupted(signum, frame):
            raise KeyboardInterrupt(f'Signal {signum}')
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        try:
            queue.run()
        except BaseException as error:
            # Avoid a second signal interrupting child cleanup/status persistence.
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            queue.terminate_child()
            queue.save(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                       error=repr(error), current_pid=None, failed_at=now())
            print(f'QUEUE_STOPPED {error}', file=sys.stderr, flush=True)
            raise


if __name__ == '__main__':
    main()
