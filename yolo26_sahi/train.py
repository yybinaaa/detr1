#!/usr/bin/env python
"""Train YOLO26 on the tile + whole-image set built by make_slice_dataset.py.

    python train.py --seed 42                     # model from config.yaml (yolo26n)
    python train.py --seed 42 --model yolo26l
    python train.py --seed 42 --resume
    python train.py --seed 42 --smoke --output outputs/yolo26_sahi/smoke

Recipe: rtdetr_vs_yolo26/configs/yolo26_heavy.yaml (A3) with imgsz 1024, 200 epochs and a checkpoint
every 10 epochs (weights/epoch170.pt is the historical choice). Batch 6, no accumulation, AdamW 1e-3.
Training runs through benchmarks/weld_only/yolo_train.py, which checks the COCO checkpoint hash and
that only the classification branches are re-initialised for the six weld classes.
"""
import argparse
import copy
import importlib.util
import signal
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'rtdetr_vs_yolo26'))
import common  # noqa: E402

YOLO_TRAIN = common.REPO / 'benchmarks/weld_only/yolo_train.py'


def checkpoint_for(model):
    """COCO checkpoint of a YOLO26 size, as pinned in rtdetr_vs_yolo26/experiments.yaml."""
    for exp_id, exp in common.matrix()['experiments'].items():
        if exp.get('family') == 'yolo' and exp.get('model') == model:
            return common.checked_weights({'id': exp_id, **exp})
    raise SystemExit(f'No pinned COCO checkpoint for {model} in rtdetr_vs_yolo26/experiments.yaml')


def run_dir(model, seed, output=None):
    return common.resolve(output) if output else common.ROOT / 'outputs/yolo26_sahi' / f'{model}_s{seed}'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default=str(HERE / 'config.yaml'))
    p.add_argument('--model')
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--data', default=str(common.ROOT / 'data/weld_only_sahi1024'))
    p.add_argument('--epochs', type=int, help='schedule other than config.yaml (needs --output)')
    p.add_argument('--output')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--smoke', action='store_true', help='1 epoch on 24/16 images, needs --output')
    p.add_argument('--prepare-only', action='store_true')
    a = p.parse_args()
    if (a.smoke or a.epochs) and not a.output:
        raise SystemExit('--smoke and --epochs need a separate --output')
    sahi_cfg = yaml.safe_load(Path(a.config).read_text())
    model = a.model or sahi_cfg['model']['name']
    data = Path(a.data)
    if not (data / 'manifest.json').exists():
        raise SystemExit(f'{data} has no manifest.json; run `bash yolo26_sahi/run.sh slice` first')
    weights, weights_sha = checkpoint_for(model)
    out = run_dir(model, a.seed, a.output)

    base = yaml.safe_load((common.REPO / 'benchmarks/weld_only/yolo_config.yaml').read_text())
    tc = sahi_cfg['train']
    recipe = yaml.safe_load(common.repo_path(tc['recipe']).read_text())
    cfg = {'experiment': copy.deepcopy(base['experiment']), 'train': recipe['train']}
    cfg['experiment'].update(model=model, checkpoint=str(weights), checkpoint_sha256=weights_sha, output=str(out),
                             comparison_experiment=f'SAHI_{model}')
    cfg['train'].update(seed=int(a.seed), data=str(data / 'data.yaml'), imgsz=int(tc['imgsz']),
                        epochs=int(a.epochs or tc['epochs']), save_period=int(tc['save_period']))
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / 'experiment_config/yolo_config.yaml'
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    common.save_json(out / 'sahi_run.json', {
        'model': model, 'seed': a.seed, 'epochs': cfg['train']['epochs'], 'imgsz': cfg['train']['imgsz'],
        'physical_batch': cfg['train']['batch'], 'nbs': cfg['train']['nbs'], 'recipe': tc['recipe'],
        'slice_dataset': str(data), 'slice_manifest_sha256': common.sha256(data / 'manifest.json'),
        'sahi_config_sha256': common.sha256(a.config), 'smoke': a.smoke,
        'environment': common.environment_record(), 'command': sys.argv})
    argv = [sys.executable, str(YOLO_TRAIN), '--config', str(config_path), '--output', str(out), '--skip-coco-eval']
    if a.resume:
        argv.append('--resume')
    if a.smoke:
        argv.append('--smoke')
    if a.prepare_only:
        argv.append('--prepare-only')
    print('RUN', {'model': model, 'seed': a.seed, 'output': str(out), 'data': str(data)}, flush=True)
    # Same import as rtdetr_vs_yolo26/train_yolo.py: reuse the weld trainer with a fixed batch policy.
    spec = importlib.util.spec_from_file_location('sahi_shared_yolo_train', YOLO_TRAIN)
    shared = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = shared
    spec.loader.exec_module(shared)
    import yolo_training_adapter
    yolo_training_adapter.install(shared, int(cfg['train']['batch']))
    sys.argv = argv[1:]
    shared.main()


if __name__ == '__main__':
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    main()
