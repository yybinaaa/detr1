#!/usr/bin/env python
"""Train one YOLO26 experiment (A3, A4, A5, B1_l, B1_x) with the existing YOLO trainer.

    python train_yolo.py --exp A4 --seed 42
    python train_yolo.py --exp A4 --seed 42 --resume

Writes <run>/experiment_config/yolo_config.yaml from configs/yolo26_{heavy,light}.yaml and the
experiment's COCO checkpoint, then runs benchmarks/weld_only/yolo_train.py with it. That trainer
already checks the checkpoint hash, the 80-class COCO head and that only the class branches (cv3)
are re-initialised. Its built-in best.pt evaluation is skipped: the reported number is the
last-epoch EMA (weights/last.pt) scored by evaluate.py (doc 3.4).
"""
import argparse
import copy
import json
import os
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
                   help='physical batch when 6 does not fit; nbs stays 6 so Ultralytics accumulates to 6 (doc 8)')
    p.add_argument('--output')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--smoke', action='store_true', help='1 epoch on 24/16 images, needs --output')
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--allow-unfrozen-split', action='store_true', help='smoke test only')
    a = p.parse_args()
    exp = common.experiment(a.exp)
    if exp['family'] != 'yolo':
        raise SystemExit(f'{a.exp} is an RT-DETR experiment; use train_rtdetr.py')
    if a.smoke and not a.output:
        raise SystemExit('--smoke needs a separate --output')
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
    cfg['train'].update(seed=int(a.seed), epochs=int(exp['epochs']), data=str(common.DATA_ROOT / 'data.yaml'))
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
        'physical_batch': cfg['train']['batch'], 'nbs': cfg['train']['nbs'],
        'note': 'run_report.json "model" is hard-coded to yolo26n by yolo_train.py; this file names the real model',
        'split_fingerprint': fingerprint, 'split_manifest_sha256': common.split_manifest_sha256(),
        'smoke': a.smoke, 'environment': common.environment_record(),
        'command': sys.argv, 'archived_unstarted_attempt': str(archived) if archived else None})
    argv = [sys.executable, str(YOLO_TRAIN), '--config', str(config_path), '--output', str(out), '--skip-coco-eval']
    if a.resume:
        argv.append('--resume')
    if a.smoke:
        argv.append('--smoke')
    if a.prepare_only:
        argv.append('--prepare-only')
    print('RUN', json.dumps({'exp': a.exp, 'seed': a.seed, 'output': str(out), 'model': exp['model'],
                             'augment': exp['augment'], 'epochs': cfg['train']['epochs']}), flush=True)
    os.execv(sys.executable, argv)


if __name__ == '__main__':
    main()
