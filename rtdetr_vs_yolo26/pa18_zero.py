"""Evaluate PA18-B0 immediately after its pinned EMA warm start, before any optimizer update."""
import argparse
import math
from pathlib import Path

import common


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True, help='new directory, separate from the formal B0 run')
    a = p.parse_args()
    import torch
    import rtdetr_lib as lib
    exp = common.experiment('PA18-B0')
    split = common.verify_split()
    common.checked_weights(exp)
    out = a.output.resolve()
    if out.is_relative_to(common.run_dir(exp['id'], 42).resolve()):
        p.error('zero-step verification needs an output outside the formal B0 run')
    out.mkdir(parents=True, exist_ok=False)
    cfg_dir, cfg = lib.prepare_config_dir(exp, 42, out)
    lib.configure(exp, cfg_dir)
    model, _, post, args = lib.weld_train.build('rtdetr')
    loaded = lib.weld_train.load_coco_weights('rtdetr', model)
    data = lib.ComparisonDataset('val', cfg['size'], training=False, normalize=False)
    loader = torch.utils.data.DataLoader(data, batch_size=cfg['val_batch_size'], shuffle=False,
                                         num_workers=cfg['val_workers'], collate_fn=lib.weld_train.collate)
    torch.backends.cuda.matmul.allow_tf32 = True
    metrics, images = lib.evaluate('rtdetr', model.cuda().eval(), {'bbox': post['bbox'].cuda()},
                                   loader, args, out, max_images=0)
    ap_pp = float(metrics[0]) * 100
    passed = images == 349 and math.isfinite(ap_pp) and abs(ap_pp - 50.971) <= .10
    common.save_json(out / 'zero_step.json', {'passed': passed, 'optimizer_updates': 0,
                     'experiment': exp['id'], 'seed': 42, 'split_fingerprint': split, 'load': loaded,
                     'images': images, 'ap50_95_percent': ap_pp, 'historical_percent': 50.971,
                     'delta_pp': ap_pp - 50.971})
    if not passed:
        raise SystemExit(f'B0 zero-step verification failed; see {out / "zero_step.json"}')
    print('PA18_ZERO_OK', out / 'zero_step.json')


if __name__ == '__main__':
    main()
