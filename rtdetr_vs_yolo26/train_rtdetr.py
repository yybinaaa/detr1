#!/usr/bin/env python
"""Train one RT-DETR experiment (A1, A2, A6, B2, or an improvement such as C1) with the existing weld trainer.

    python train_rtdetr.py --exp A1 --seed 42
    python train_rtdetr.py --exp A1 --seed 42 --resume outputs/rtdetr_vs_yolo26/A1_s42/checkpoint.pth

Differences from benchmarks/weld_only/run.sh rtdetr, all taken from the design document:
  * no early stopping in the selection study: every run trains the full schedule and the last-epoch EMA
    is reported (3.4). Improvements with `early_stop_patience` in experiments.yaml (20 for those added
    from 2026-10-28 on) stop after that many epochs without a new validation best and are compared by best;
  * --seed selects 42/43/44 (3.6);
  * per-experiment model config, COCO weights, resize and augmentation (table 3, table 4);
  * per-epoch validation uses the unified evaluator, giving the convergence curve (3.3).
"""
import argparse
import json
import signal
import sys

import common
import resume_guard


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exp', required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--epochs', type=int, help='convergence extension, e.g. 200 (doc 3.3)')
    p.add_argument('--lr-drop', type=int, help='learning-rate drop epoch, e.g. 170 with --epochs 200')
    p.add_argument('--batch-size', type=int, help='physical batch; effective batch stays 6 via accumulation')
    p.add_argument('--output', help='default: outputs/rtdetr_vs_yolo26/<exp>_s<seed>')
    p.add_argument('--resume')
    p.add_argument('--max-train-batches', type=int, default=0, help='smoke test only')
    p.add_argument('--max-val-images', type=int, default=0, help='smoke test only')
    p.add_argument('--allow-unfrozen-split', action='store_true', help='smoke test only')
    a = p.parse_args()
    exp = common.experiment(a.exp)
    if exp['family'] != 'rtdetr':
        raise SystemExit(f'{a.exp} is a YOLO experiment; use train_yolo.py')
    smoke = bool(a.max_train_batches or a.max_val_images)
    if smoke and not a.output:
        raise SystemExit('Smoke runs need a separate --output')
    fingerprint = common.verify_split(allow_unfrozen=a.allow_unfrozen_split or smoke)
    out = common.resolve(a.output) if a.output else common.run_dir(a.exp, a.seed)
    if a.epochs and a.epochs != exp['epochs'] and not a.lr_drop:
        raise SystemExit('Extending the schedule needs --lr-drop as well (doc 3.3: 120/100 -> 200/170)')
    with resume_guard.launcher_lock(out, common.ROOT / 'reports/rtdetr_vs_yolo26/locks'):
        launch(a, exp, smoke, fingerprint, out)


def launch(a, exp, smoke, fingerprint, out):
    if exp.get('qat'):  # INT8 quantization-aware fine-tuning from a finished run (qat_train.py)
        import qat_train
        return qat_train.launch(a, exp, smoke, fingerprint, out)
    common.checked_weights(exp)
    if exp.get('distill'):
        import distill
        spec = distill.check_spec(exp['distill'])
        if 'teacher' in spec:
            distill.verify_teacher(spec)
        if 'vfm' in spec:
            distill.verify_vfm(spec['vfm'])
    import rtdetr_lib
    cfg = rtdetr_lib.make_config(exp, a.seed, a.epochs, a.lr_drop, a.batch_size)
    resume = common.resolve(a.resume) if a.resume else None
    recovery = resume_guard.preflight(
        out, exp, a.seed, cfg, fingerprint, resume=resume, smoke=smoke,
        explicit_epochs=a.epochs is not None, explicit_lr_drop=a.lr_drop is not None)
    archived = None if resume else resume_guard.archive_unstarted_attempt(out)
    cfg_dir, cfg = rtdetr_lib.prepare_config_dir(exp, a.seed, out, config=cfg)
    hooks = rtdetr_lib.configure(exp, cfg_dir, resume_config=cfg if recovery else None)
    common.save_json(out / 'comparison_run.json', {
        'experiment': exp, 'seed': a.seed, 'epochs': cfg['epochs'], 'lr_drop': cfg['lr_drop'],
        'physical_batch': cfg['batch_size'], 'effective_batch': cfg['effective_batch_size'],
        'split_fingerprint': fingerprint, 'split_manifest_sha256': common.split_manifest_sha256(),
        'smoke': smoke, 'environment': common.environment_record(),
        'command': sys.argv, 'resumed_from': str(resume) if resume else None,
        'archived_unstarted_attempt': str(archived) if archived else None})
    print('RUN', json.dumps({'exp': a.exp, 'seed': a.seed, 'output': str(out), 'resize': exp['resize'],
                             'augment': exp['augment'], 'epochs': cfg['epochs'], 'lr_drop': cfg['lr_drop'],
                             'early_stop_patience': cfg['early_stop_patience']}), flush=True)
    argv = trainer_argv(cfg, out, resume, a.max_train_batches, a.max_val_images)
    rtdetr_lib.weld_train.main(argv, hooks=hooks)


def trainer_argv(cfg, out, resume=None, max_train_batches=0, max_val_images=0):
    """Command line for benchmarks/weld_only/train.py. It has no --seed option; it reads cfg['seed'] from the
    generated experiment_config/configs/rtdetr.json, and the patience is passed explicitly because the
    trainer's own default is 20."""
    argv = ['train.py', '--model', 'rtdetr', '--output', str(out), '--init',
            'pa18_ema' if 'pa18' in cfg else 'coco',
            '--early-stop-patience', str(int(cfg['early_stop_patience']))]
    if resume:
        argv += ['--resume', str(resume)]
    if max_train_batches:
        argv += ['--max-train-batches', str(max_train_batches)]
    if max_val_images:
        argv += ['--max-val-images', str(max_val_images)]
    return argv


if __name__ == '__main__':
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    main()
