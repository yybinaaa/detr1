#!/usr/bin/env python
"""Train one YOLO26 experiment (A3, A4, A5, B1_l, B1_x) with the existing YOLO trainer.

    python train_yolo.py --exp A4 --seed 42
    python train_yolo.py --exp A4 --seed 42 --resume
    python train_yolo.py --exp A4 --seed 42 --batch-size 6 --epochs 300 \
        --output outputs/rtdetr_vs_yolo26/diagnostics/A4_b6_e300_s42      # longer diagnostic schedule

Writes <run>/experiment_config/yolo_config.yaml from configs/yolo26_{heavy,light}.yaml and the
experiment's COCO checkpoint, then runs benchmarks/weld_only/yolo_train.py with it. That trainer
already checks the checkpoint hash, the 80-class COCO head and that only the class branches (cv3)
are re-initialised. Its built-in best.pt evaluation is skipped: the reported number is the
last-epoch EMA (weights/last.pt) scored by evaluate.py (doc 3.4).
"""
import argparse
import copy
import importlib.util
import json
import signal
import sys

import yaml

import common
import resume_guard

YOLO_TRAIN = common.REPO / 'benchmarks/weld_only/yolo_train.py'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exp', required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--batch-size', type=int,
                   help='physical batch; fixed gradient accumulation keeps nominal effective batch 6')
    p.add_argument('--epochs', type=int,
                   help='schedule length other than the matrix value (doc 3.3 extension, e.g. 300); '
                        'needs a separate --output so formal run directories keep the matrix schedule')
    p.add_argument('--output')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--smoke', action='store_true', help='1 epoch on 24/16 images, needs --output')
    p.add_argument('--smoke-epochs', type=int, default=1,
                   help='diagnostic only: extend the small smoke run to verify AMP optimizer updates')
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--allow-unfrozen-split', action='store_true', help='smoke test only')
    a = p.parse_args()
    exp = common.experiment(a.exp)
    if exp['family'] != 'yolo':
        raise SystemExit(f'{a.exp} is an RT-DETR experiment; use train_rtdetr.py')
    if a.smoke and not a.output:
        raise SystemExit('--smoke needs a separate --output')
    if a.smoke_epochs < 1 or (a.smoke_epochs != 1 and not a.smoke):
        raise SystemExit('--smoke-epochs must be positive and requires --smoke')
    if a.resume and a.smoke_epochs != 1:
        raise SystemExit('Extended smoke runs need a fresh diagnostic output')
    if a.epochs is not None:
        if a.epochs < 1:
            raise SystemExit('--epochs must be positive')
        if a.smoke:
            raise SystemExit('--epochs is for full runs; smoke runs use --smoke-epochs')
        if a.epochs != exp['epochs'] and not a.output:
            raise SystemExit(f'--epochs {a.epochs} differs from the matrix ({exp["epochs"]}); give a separate --output')
    fingerprint = common.verify_split(allow_unfrozen=a.allow_unfrozen_split or a.smoke or a.prepare_only)
    out = common.resolve(a.output) if a.output else common.run_dir(a.exp, a.seed)
    with resume_guard.launcher_lock(out, common.ROOT / 'reports/rtdetr_vs_yolo26/locks'):
        launch(a, exp, fingerprint, out)


def launch(a, exp, fingerprint, out):
    weights, weights_sha = common.checked_weights(exp)

    base = yaml.safe_load((common.REPO / 'benchmarks/weld_only/yolo_config.yaml').read_text())
    recipe = yaml.safe_load(common.repo_path(exp['train_config']).read_text())
    cfg = {'experiment': copy.deepcopy(base['experiment']), 'train': recipe['train']}
    cfg['experiment'].update(model=exp['model'], checkpoint=str(weights), checkpoint_sha256=weights_sha,
                             output=str(out), comparison_experiment=exp['id'])
    public = exp.get('dataset', 'weld') != 'weld'
    if public:
        # PUBLIC.md: the dataset's classes and input size; yolo_train.py checks data.yaml against these classes
        cfg['experiment'].update(classes=list(common.CLASSES), num_classes=len(common.CLASSES))
        if int(cfg['train']['imgsz']) != common.INPUT_SIZE:
            raise SystemExit(f"{exp['id']}: recipe imgsz {cfg['train']['imgsz']} != {common.DATASET} input size "
                             f"{common.INPUT_SIZE}")
    epochs = int(exp['epochs'] if a.epochs is None else a.epochs)
    # Ultralytics stretches the cosine LR schedule over `epochs`; close_mosaic stays the last 20.
    cfg['train'].update(seed=int(a.seed), epochs=epochs, data=str(common.DATA_ROOT / 'data.yaml'))
    if a.batch_size is not None:
        if a.batch_size <= 0 or 6 % a.batch_size:
            raise ValueError('Physical batch must be a positive divisor of effective batch 6')
        cfg['train']['batch'] = int(a.batch_size)
        cfg['train']['nbs'] = 6
    resume_guard.preflight(
        out, exp, a.seed, cfg, fingerprint,
        resume=out / 'weights/last.pt' if a.resume else None, smoke=a.smoke)
    archived = None if a.resume else resume_guard.archive_unstarted_attempt(out)
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / 'experiment_config/yolo_config.yaml'
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    common.save_json(out / 'comparison_run.json', {
        'experiment': exp, 'seed': a.seed, 'epochs': cfg['train']['epochs'],
        'matrix_epochs': int(exp['epochs']), 'epochs_override': a.epochs is not None and epochs != int(exp['epochs']),
        'physical_batch': cfg['train']['batch'], 'nbs': cfg['train']['nbs'],
        'gradient_accumulation': 6 // cfg['train']['batch'],
        'batch_policy': 'fixed accumulation from first batch; OOM stops the run',
        'note': 'run_report.json "model" (yolo26n) and "num_classes" (6) are hard-coded by yolo_train.py; this file '
                'names the real model, and classes below the real classes',
        'dataset': common.DATASET, 'classes': list(common.CLASSES),
        'split_fingerprint': fingerprint, 'split_manifest_sha256': common.split_manifest_sha256(),
        'smoke': a.smoke, 'environment': common.environment_record(),
        'smoke_epochs': a.smoke_epochs if a.smoke else None,
        'command': sys.argv, 'archived_unstarted_attempt': str(archived) if archived else None})
    argv = [sys.executable, str(YOLO_TRAIN), '--config', str(config_path), '--output', str(out), '--skip-coco-eval']
    if a.resume:
        argv.append('--resume')
    if a.smoke:
        argv.append('--smoke')
        if a.smoke_epochs != 1:
            argv += ['--epochs', str(a.smoke_epochs)]
    if a.prepare_only:
        argv.append('--prepare-only')
    print('RUN', json.dumps({'exp': a.exp, 'seed': a.seed, 'output': str(out), 'model': exp['model'],
                             'augment': exp['augment'], 'epochs': cfg['train']['epochs']}), flush=True)
    # Import the existing trainer so this comparison can fix its batch policy without
    # changing historical experiment code or the installed Ultralytics package.
    spec = importlib.util.spec_from_file_location('comparison_shared_yolo_train', YOLO_TRAIN)
    shared = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = shared
    spec.loader.exec_module(shared)
    import yolo_training_adapter
    yolo_training_adapter.install(shared, int(cfg['train']['batch']))
    if public:
        yolo_training_adapter.install_classes(shared, len(common.CLASSES))
    sys.argv = argv[1:]
    shared.main()


if __name__ == '__main__':
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    main()
