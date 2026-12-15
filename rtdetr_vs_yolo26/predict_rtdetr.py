#!/usr/bin/env python
"""Validation-set predictions of a finished RT-DETR run, in original-image COCO coordinates.

    python predict_rtdetr.py --exp A1 --seed 42                 # last-epoch EMA (main number; the stopping
                                                                # epoch of a run that stopped early)
    python predict_rtdetr.py --exp A1 --seed 42 --weights best  # best-validation EMA (reference column)
    python predict_rtdetr.py --exp A6 --seed 42 --weights best --size 1600  # inference-size probe
    python predict_rtdetr.py --exp A6 --seed 42 --weights best --tiles 2    # sliced inference (sliced.py)

The image transform is the run's own (stretch or letterbox) and boxes are mapped back by
rtdetr_lib.postprocess_batch, the same code the per-epoch validation used.

--size runs the trained weights at another square input size without retraining. The encoder
position embedding and decoder anchors are then built for the actual feature-map size instead of
the cached training-size ones (identical values at the training size). With --size the default
output is <weights>_s<size>_predictions.json, so the reported predictions are never overwritten;
--size 1280 reproduces them and serves as a check of the dynamic path.

--tiles G adds a G x G grid of overlapping tiles cut from the original image, each stretched to the
training size, and merges their detections of --tile-classes with the full-image pass (sliced.py). The
default output is <weights>_tiles<G>_predictions.json.

--enc-score-fusion W rescores every query with p_dec^(1-W) * p_enc^W (score_fusion.py; boxes unchanged). The
default output is <weights>_esf<W>_predictions.json, with W written as given on the command line.

Training-free decoder truncation (deployment probe, no retraining): --decoder-layers N returns the N-th decoder
layer's prediction (RT-DETR's eval_idx; the layers after it are skipped), --num-queries K keeps the top K
encoder proposals instead of the trained 300. The default output adds _L<N> / _Q<K>, e.g.
best_L2_Q150_predictions.json. --time-runs R also times R batch-one forward passes of the model on the first
validation image (PyTorch, after 50 warm-up passes; FP32, and FP16 autocast with --time-half) and writes
<tag>_pytorch_latency.json beside the predictions; these are relative PyTorch numbers, not TensorRT ones.
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset

import common
import score_fusion
import sliced


def truncate(model, post, decoder_layers=None, num_queries=None):
    """Training-free truncation of an RT-DETR detector for inference: decoder_layers N uses the N-th layer's
    output (eval_idx = N - 1), num_queries K keeps the top K proposals. Returns the settings actually in use."""
    dec = model.decoder
    layers = dec.decoder.num_layers
    trained = dec.num_queries
    if decoder_layers is not None:
        if not 1 <= decoder_layers <= layers:
            raise SystemExit(f'--decoder-layers must be in 1..{layers}, got {decoder_layers}')
        dec.decoder.eval_idx = decoder_layers - 1
    if num_queries is not None:
        if getattr(dec, 'learnt_init_query', False):
            raise SystemExit('--num-queries needs selected (not learnt) initial queries')
        static = getattr(dec, 'static_query', None)
        if static is not None and num_queries > static.embed.weight.shape[0]:
            raise SystemExit(f'--num-queries {num_queries} exceeds the {static.embed.weight.shape[0]} static vectors')
        top = post.num_top_queries
        if not 1 <= num_queries <= trained or num_queries * post.num_classes < top:
            raise SystemExit(f'--num-queries must be in {-(-top // post.num_classes)}..{trained} '
                             f'(the post-processor keeps the top {top} of queries x classes), got {num_queries}')
        dec.num_queries = num_queries
    return {'decoder_layers': dec.decoder.eval_idx + 1, 'decoder_layers_trained': layers,
            'num_queries': dec.num_queries, 'num_queries_trained': trained}


def truncation_tag(decoder_layers=None, num_queries=None):
    return (f'_L{decoder_layers}' if decoder_layers else '') + (f'_Q{num_queries}' if num_queries else '')


def time_forward(model, image, device, runs, half=False):
    """Batch-one forward latency on one image (PyTorch; synchronised on CUDA)."""
    from performance_metrics import measure_calls
    x = image[None].to(device)
    cuda = str(device).startswith('cuda')
    sync = torch.cuda.synchronize if cuda else None

    def forward():
        with torch.autocast('cuda', dtype=torch.float16, enabled=half and cuda):
            return model(x)
    return measure_calls(forward, warmup=50, runs=runs, synchronize=sync, device=str(device),
                         torch_module=torch if cuda else None,
                         scope='preprocessed 1280 input on the device -> model forward (no post-processing); '
                               + ('FP16 autocast' if half else 'FP32'))


class TileDataset(Dataset):
    """Tiles of the validation originals, stretched to the canvas; image_id is the tile index."""

    def __init__(self, base, size, grid, overlap):
        self.root, self.size = base.root, size
        self.items = [(info, window) for info in base.images
                      for window in sliced.tile_windows(info['width'], info['height'], grid, overlap)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        info, (x0, y0, x1, y1) = self.items[index]
        with Image.open(self.root / info['file_name']) as src:
            im = src.convert('RGB').crop((x0, y0, x1, y1)).resize((self.size, self.size), Image.Resampling.BILINEAR)
        return TF.to_tensor(im), {'image_id': torch.tensor(index), 'orig_size': torch.tensor([y1 - y0, x1 - x0])}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exp')
    p.add_argument('--seed', type=int)
    p.add_argument('--run', help='run directory instead of --exp/--seed')
    p.add_argument('--weights', default='last', help='last | best | path to a checkpoint with an "ema" state')
    p.add_argument('--output', help='default: <run>/eval/<weights>_predictions.json')
    p.add_argument('--split', default='val', help='val (every model choice) or test (the public datasets\' held-out '
                   'split, PUBLIC.md; files get a test_ prefix)')
    p.add_argument('--preprocess', choices=('default', 'pil_draft'), default='default')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--strict-fp32', action='store_true', help='verify CUDA FP32 with batch one and TF32 disabled')
    p.add_argument('--size', type=int, help='square input size (multiple of 32); default: the run\'s training size')
    p.add_argument('--allow-incomplete', action='store_true', help='evaluate a run that has not finished')
    p.add_argument('--tiles', type=int, default=0, help='sliced inference with a G x G tile grid (0: off)')
    p.add_argument('--tile-overlap', type=float, default=0.2, help='share of a tile side neighbours overlap')
    p.add_argument('--tile-classes', nargs='+', default=['porosity', 'slag'], help='classes merged from tiles')
    p.add_argument('--merge-iou', type=float, default=0.5, help='per-class NMS IoU when merging')
    p.add_argument('--tile-edge', type=float, default=2.0, help='drop tile boxes this close (canvas px) to an inner tile side')
    p.add_argument('--enc-score-fusion', metavar='W',
                   help='rescore with decoder^(1-W) * encoder^W class scores, W in [0, 1] (score_fusion.py)')
    p.add_argument('--decoder-layers', type=int, help='use the N-th decoder layer\'s output (training-free truncation)')
    p.add_argument('--num-queries', type=int, help='keep the top K encoder proposals instead of the trained number')
    p.add_argument('--time-runs', type=int, default=0, help='also time R batch-one forward passes (PyTorch)')
    p.add_argument('--time-half', action='store_true', help='with --time-runs, also time FP16 autocast')
    a = p.parse_args()
    if a.strict_fp32:
        if a.batch_size != 1 or a.split != 'val' or not a.device.startswith('cuda') or a.time_runs:
            p.error('--strict-fp32 requires CUDA validation with --batch-size 1 and no timing probe')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if a.preprocess == 'pil_draft' and (not a.output or a.tiles or a.size or a.enc_score_fusion is not None
                                        or a.decoder_layers or a.num_queries or a.time_runs):
        p.error('pil_draft requires explicit --output and the standard full-image detector')
    if (a.decoder_layers or a.num_queries) and (a.tiles or a.size or a.enc_score_fusion is not None):
        raise SystemExit('--decoder-layers/--num-queries run the full image at the training size; '
                         'do not combine them with --tiles, --size or --enc-score-fusion')
    if a.time_runs < 0 or (a.time_half and not a.time_runs):
        raise SystemExit('--time-runs must be >= 0, and --time-half needs --time-runs')
    if a.tiles and a.size:
        raise SystemExit('--tiles runs at the training size; do not combine it with --size')
    fusion = None
    if a.enc_score_fusion is not None:
        if a.tiles or a.size:
            raise SystemExit('--enc-score-fusion runs the full image at the training size; '
                             'do not combine it with --tiles or --size')
        fusion = score_fusion.parse_weight(a.enc_score_fusion)
    unknown = set(a.tile_classes) - set(common.CLASSES)
    if a.tiles and unknown:
        raise SystemExit(f'Unknown --tile-classes {sorted(unknown)}; choose from {common.CLASSES}')
    if a.split not in common.SPLITS or a.split == 'train':
        raise SystemExit(f'--split must be one of {[s for s in common.SPLITS if s != "train"]} for {common.DATASET}')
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
    if (a.weights == 'last' and epoch != int(cfg['epochs']) and not common.stopped_early_at(run, epoch)
            and not a.allow_incomplete):
        raise SystemExit(f'{ck_path} is epoch {epoch}, run planned {cfg["epochs"]} epochs and did not stop early')
    if ck.get('evaluation_pending') and not a.allow_incomplete:
        raise SystemExit(f'{ck_path} was saved before its epoch was validated; resume the run first')
    common.load_run_ema(model, ck, exp)
    if a.tiles and exp['resize'] != 'stretch':
        raise SystemExit('--tiles is implemented for stretch runs')
    train_size = int(cfg['size'])
    size = a.size or train_size
    if size % 32:
        raise SystemExit(f'--size {size} is not a multiple of the largest feature stride 32')
    if a.size:
        # Cached position embedding / anchors only fit the training size; build them per input.
        model.encoder.eval_spatial_size = None
        model.decoder.eval_spatial_size = None
    model = model.to(a.device).eval()
    truncation = None
    if a.decoder_layers is not None or a.num_queries is not None:
        truncation = truncate(model, post['bbox'], a.decoder_layers, a.num_queries)
        print('TRUNCATION', json.dumps(truncation), flush=True)
    encoder_logits = score_fusion.EncoderLogits(model.decoder) if fusion is not None else None
    post = {'bbox': post['bbox'].to(a.device)}
    dataset = rtdetr_lib.ComparisonDataset(a.split, size, training=False, normalize=False, experiment=exp)
    if a.preprocess == 'pil_draft':
        if exp['resize'] != 'stretch':
            p.error('pil_draft requires a stretch run')
        from kdg161_views import DraftValidation
        dataset = DraftValidation(dataset)
    loader = DataLoader(dataset, batch_size=a.batch_size, shuffle=False, num_workers=4,
                        collate_fn=rtdetr_lib.weld_train.collate)
    results, ids = [], []
    started = time.time()
    with torch.inference_mode():
        for step, (images, targets) in enumerate(loader):
            outputs = model(images.to(a.device))
            if fusion is not None:
                outputs = encoder_logits.fuse(outputs, fusion)
            results.extend(rtdetr_lib.postprocess_batch(post['bbox'], outputs, targets, size, args.num_classes))
            ids.extend(int(t['image_id']) for t in targets)
            if step % 25 == 0:
                print('PREDICT', len(ids), len(dataset), flush=True)
        tiling = None
        if a.tiles:
            tile_set = TileDataset(dataset, size, a.tiles, a.tile_overlap)
            tile_loader = DataLoader(tile_set, batch_size=a.batch_size, shuffle=False, num_workers=4,
                                     collate_fn=rtdetr_lib.weld_train.collate)
            tiles = {}
            for step, (images, targets) in enumerate(tile_loader):
                outputs = model(images.to(a.device))
                for d in rtdetr_lib.postprocess_batch(post['bbox'], outputs, targets, size, args.num_classes):
                    tiles.setdefault(d['image_id'], []).append(d)
                if step % 25 == 0:
                    print('PREDICT_TILES', min((step + 1) * a.batch_size, len(tile_set)), len(tile_set), flush=True)
            windows = {t: (info['id'], window) for t, (info, window) in enumerate(tile_set.items)}
            sizes = {info['id']: (info['width'], info['height']) for info in dataset.images}
            classes = [common.CLASSES.index(c) for c in a.tile_classes]
            full = len(results)
            results = sliced.merge(results, tiles, windows, sizes, classes, a.merge_iou, a.tile_edge, size)
            tiling = {'grid': a.tiles, 'overlap': a.tile_overlap, 'tiles': len(tile_set), 'classes': a.tile_classes,
                      'merge_iou': a.merge_iou, 'edge_canvas_px': a.tile_edge, 'full_image_detections': full,
                      'tile_detections': sum(len(v) for v in tiles.values())}
            print('TILES', json.dumps(tiling), flush=True)
    tag = a.weights if a.weights in ('last', 'best') else 'custom'
    if a.size:
        tag += f'_s{size}'
    if a.tiles:
        tag += f'_tiles{a.tiles}'
    if fusion is not None:
        tag += f'_esf{a.enc_score_fusion}'
    tag += truncation_tag(a.decoder_layers, a.num_queries)
    if a.split != 'val':
        tag = f'{a.split}_{tag}'  # run.sh evaluate --split test reads <run>/eval/test_<tag>_predictions.json
    out = common.resolve(a.output) if a.output else run / 'eval' / f'{tag}_predictions.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    strict = {}
    if a.strict_fp32:
        if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
            raise RuntimeError('TF32 was enabled during strict PyTorch validation')
        strict = {'tf32': False, 'batch_size': a.batch_size}
    out.write_text(json.dumps({
        **strict,
        'ids': ids, 'results': results, 'experiment': exp['id'], 'seed': cfg['seed'], 'checkpoint': str(ck_path),
        'checkpoint_epoch': epoch, 'weights': 'EMA', 'resize': exp['resize'], 'device': a.device,
        'input_size': size, 'train_size': train_size, 'split': a.split,
        'checkpoint_sha256': common.sha256(ck_path), 'split_fingerprint': fingerprint,
        'split_manifest_sha256': common.split_manifest_sha256(),
        'precision': 'fp32', 'tiling': tiling, 'enc_score_fusion': fusion, 'truncation': truncation,
        'preprocess': a.preprocess,
        'elapsed_seconds': time.time() - started}))
    print('PREDICTIONS', out, len(results), flush=True)
    if a.time_runs:
        image = dataset[0][0]
        with torch.inference_mode():
            timing = {'fp32': time_forward(model, image, a.device, a.time_runs)}
            if a.time_half:
                timing['fp16_autocast'] = time_forward(model, image, a.device, a.time_runs, half=True)
        cuda = str(a.device).startswith('cuda')
        latency = {'experiment': exp['id'], 'seed': cfg['seed'], 'checkpoint_sha256': common.sha256(ck_path),
                   'device': a.device, 'device_name': torch.cuda.get_device_name() if cuda else None,
                   'input_size': size, 'truncation': truncation, 'batch_size': 1, 'timing': timing,
                   'note': 'PyTorch eager forward only; relative numbers for the truncation sweep, '
                           'not deployment latency'}
        stem = out.name[:-len('_predictions.json')] if out.name.endswith('_predictions.json') else out.stem
        latency_path = out.with_name(stem + '_pytorch_latency.json')
        latency_path.write_text(json.dumps(latency, indent=2))
        means = {k: round(v['mean'], 3) for k, v in timing.items()}
        print('PYTORCH_LATENCY', latency_path, json.dumps(means), flush=True)


if __name__ == '__main__':
    main()
