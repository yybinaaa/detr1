#!/usr/bin/env python
"""Wrap an existing weights-only run so section 7 can be dry-run before the new weights exist (doc 7.1).

    python quant/adopt_legacy_run.py --exp A1 --source outputs/weld_only/rtdetr_r50_1280_120ep
    python quant/adopt_legacy_run.py --exp A3 --source outputs/weld_only/yolo26n_1280_120ep

Creates <output_root>/legacy_<exp>/ with symlinks to the old checkpoint and the metadata that
export_onnx.py / evaluate_backend.py / predict_*.py expect. The old runs used early stopping and
120 YOLO epochs, so their numbers only check the pipeline and never go into the result tables.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402


def link(target, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() or path.exists():
        path.unlink()
    path.symlink_to(target)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exp', required=True, choices=['A1', 'A3'])
    p.add_argument('--source', required=True)
    a = p.parse_args()
    exp = common.experiment(a.exp)
    source = common.resolve(a.source)
    run = common.resolve(common.matrix()['output_root']) / f'legacy_{a.exp}'
    run.mkdir(parents=True, exist_ok=True)
    if exp['family'] == 'rtdetr':
        import rtdetr_lib
        checkpoint = source / 'checkpoint.pth'
        if not checkpoint.exists():
            raise SystemExit(f'{checkpoint} not found')
        rtdetr_lib.prepare_config_dir(exp, 42, run)
        cfg = json.loads((source / 'config.json').read_text())
        cfg['comparison'] = {'experiment': a.exp, 'title': exp['title'], 'resize': exp['resize'],
                             'augment': exp['augment'], 'legacy_source': str(source)}
        (run / 'config.json').write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
        link(checkpoint, run / 'checkpoint.pth')
        if (source / 'best.pth').exists():
            link(source / 'best.pth', run / 'best.pth')
    else:
        for name in ['last.pt', 'best.pt']:
            if (source / 'weights' / name).exists():
                link(source / 'weights' / name, run / 'weights' / name)
        if not (run / 'weights/last.pt').exists():
            raise SystemExit(f'{source}/weights/last.pt not found')
    common.save_json(run / 'comparison_run.json', {
        'experiment': exp, 'seed': 42, 'legacy_source': str(source),
        'note': 'pipeline dry run with pre-protocol weights (doc 7.1); not a result'})
    print('LEGACY_RUN', run)
    print(f'next: run.sh export / quant-eval with --run {run} (RT-DETR predict needs --allow-incomplete)')


if __name__ == '__main__':
    main()
