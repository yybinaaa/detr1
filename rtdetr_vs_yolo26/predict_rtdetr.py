#!/usr/bin/env python
"""Validation-set predictions of a finished RT-DETR run, in original-image COCO coordinates.

    python predict_rtdetr.py --exp A1 --seed 42                 # last-epoch EMA (main number)
    python predict_rtdetr.py --exp A1 --seed 42 --weights best  # best-validation EMA (reference column)

The image transform is the run's own (stretch or letterbox) and boxes are mapped back by
rtdetr_lib.postprocess_batch, the same code the per-epoch validation used.
"""
import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

import common


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exp')
    p.add_argument('--seed', type=int)
    p.add_argument('--run', help='run directory instead of --exp/--seed')
    p.add_argument('--weights', default='last', help='last | best | path to a checkpoint with an "ema" state')
    p.add_argument('--output', help='default: <run>/eval/<weights>_predictions.json')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--allow-incomplete', action='store_true', help='evaluate a run that has not finished')
    a = p.parse_args()
    fingerprint = common.verify_split()
    run = common.resolve(a.run) if a.run else common.run_dir(a.exp, a.seed)
    import rtdetr_lib
    model, post, args, cfg, exp = rtdetr_lib.build_from_run(run)
    if a.exp is not None and a.exp != exp['id']:
        raise SystemExit('Requested experiment differs from the run metadata')
    if a.seed is not None and a.seed != cfg['seed']:
        raise SystemExit('Requested seed differs from the run metadata')
    ck_path = {'last': run / 'checkpoint.pth', 'best': run / 'best.pth'}.get(a.weights, Path(a.weights))
    ck = torch.load(ck_path, map_location='cpu')
    epoch = int(ck['epoch']) + 1
    if a.weights == 'last' and epoch != int(cfg['epochs']) and not a.allow_incomplete:
        raise SystemExit(f'{ck_path} is epoch {epoch}, run planned {cfg["epochs"]} epochs')
    if ck.get('evaluation_pending') and not a.allow_incomplete:
        raise SystemExit(f'{ck_path} was saved before its epoch was validated; resume the run first')
    model.load_state_dict(ck['ema'], strict=True)
    model = model.to(a.device).eval()
    post = {'bbox': post['bbox'].to(a.device)}
    dataset = rtdetr_lib.ComparisonDataset('val', int(cfg['size']), training=False, normalize=False)
    loader = DataLoader(dataset, batch_size=a.batch_size, shuffle=False, num_workers=4,
                        collate_fn=rtdetr_lib.weld_train.collate)
    results, ids = [], []
    started = time.time()
    with torch.inference_mode():
        for step, (images, targets) in enumerate(loader):
            outputs = model(images.to(a.device))
            results.extend(rtdetr_lib.postprocess_batch(post['bbox'], outputs, targets, int(cfg['size']), args.num_classes))
            ids.extend(int(t['image_id']) for t in targets)
            if step % 25 == 0:
                print('PREDICT', len(ids), len(dataset), flush=True)
    out = common.resolve(a.output) if a.output else run / 'eval' / f'{a.weights if a.weights in ("last", "best") else "custom"}_predictions.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        'ids': ids, 'results': results, 'experiment': exp['id'], 'seed': cfg['seed'], 'checkpoint': str(ck_path),
        'checkpoint_epoch': epoch, 'weights': 'EMA', 'resize': exp['resize'], 'device': a.device,
        'checkpoint_sha256': common.sha256(ck_path), 'split_fingerprint': fingerprint,
        'split_manifest_sha256': common.split_manifest_sha256(),
        'precision': 'fp32', 'elapsed_seconds': time.time() - started}))
    print('PREDICTIONS', out, len(results), flush=True)


if __name__ == '__main__':
    main()
