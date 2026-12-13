#!/usr/bin/env python
"""Read-only per-query norm diagnostics for SQ class priors (issue #124).

Run through run.sh class-prior-trace --run SQ9-Gate_s42 --output NEW_DIR.
Aggregates scalar norms only; hooks are removed on exit and never mutate model outputs.
"""
import argparse
import contextlib
import json
import time
from collections import defaultdict

import numpy as np
import torch

import common


class PriorObserver:
    def __init__(self, decoder):
        self.decoder = decoder
        self.values = defaultdict(list)
        self.current = None
        self.handles = []

    def add(self, name, value):
        self.values[name].extend(value.detach().float().cpu().reshape(-1).tolist())

    def collect(self, out):
        dec = self.decoder
        scores = out[3].detach().sigmoid()
        prior = scores @ dec.class_embedding().to(scores.dtype)  # SQ9-OwnE has its own E
        static = dec.static_query.embed.weight[None].expand(scores.shape[0], -1, -1)
        gate = scores.max(-1, keepdim=True).values if dec.class_content_gate == 'max_confidence' else torch.ones_like(scores[..., :1])
        effective = dec.class_content_alpha * gate * prior
        self.current = effective
        s_norm, e_norm, injected = (x.float().norm(dim=-1) for x in (static, prior, effective))
        self.add('static_l2', s_norm)
        self.add('prior_l2', e_norm)
        self.add('injected_l2', injected)
        self.add('injected_over_static', injected / (s_norm + 1e-12))
        self.add('gate', gate)
        self.add('effective_alpha', dec.class_content_alpha * gate)

    @contextlib.contextmanager
    def observe(self):
        dec = self.decoder
        original = dec._get_decoder_input
        def wrapped(*args, **kwargs):
            out = original(*args, **kwargs)
            self.collect(out)
            return out
        dec._get_decoder_input = wrapped
        def layer_output(layer, module, inputs, output):
            if self.current is not None:
                # The observer is eval-only: no denoising queries.
                h = output
                self.add(f'layer_{layer}_prior_over_hidden',
                         self.current.float().norm(dim=-1) / (h.float().norm(dim=-1) + 1e-12))
        try:
            if dec.class_content_target == 'classification_head':
                from functools import partial
                self.handles = [h.register_forward_hook(partial(layer_output, i))
                                for i, h in enumerate(dec.decoder.layers)]
            yield self
        finally:
            dec._get_decoder_input = original
            for handle in self.handles:
                handle.remove()
            self.handles.clear()
            self.current = None

    def summary(self):
        return {key: {'n': len(values), 'mean': float(np.mean(values)),
                      'quantiles': dict(zip(['p10', 'p25', 'p50', 'p75', 'p90'],
                                            np.quantile(values, [.1, .25, .5, .75, .9]).tolist()))}
                for key, values in self.values.items() if values}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    out_dir = common.resolve(a.output)
    if out_dir.exists():
        raise SystemExit('output already exists; choose a new directory')
    fingerprint = common.verify_split()
    run = common.resolve(a.run)
    if not run.is_dir():
        run = common.resolve(common.matrix()['output_root']) / a.run
    import rtdetr_lib
    model, _, _, cfg, exp = rtdetr_lib.build_from_run(run)
    path = run / 'best.pth'
    ck = torch.load(path, map_location='cpu')
    if ck.get('evaluation_pending'):
        raise SystemExit('checkpoint has pending validation')
    common.load_run_ema(model, ck, exp)
    model.to(a.device).eval()
    dec = model.decoder
    if not getattr(dec, 'class_content', False):
        raise SystemExit('requires a class_content experiment')
    dataset = rtdetr_lib.ComparisonDataset('val', int(cfg['size']), training=False, normalize=False, experiment=exp)
    observer = PriorObserver(dec)
    image_ids, started = [], time.time()
    with torch.inference_mode(), observer.observe():
        for i in range(len(dataset)):
            image, target = dataset[i]
            model(image[None].to(a.device))
            image_ids.append(int(target['image_id']))
    result = {'experiment': exp['id'], 'seed': cfg['seed'], 'weights': 'best',
              'checkpoint_sha256': common.sha256(path), 'epoch': int(ck['epoch']) + 1,
              'split': fingerprint, 'image_ids': image_ids, 'epsilon': 1e-12,
              'alpha': dec.class_content_alpha, 'gate': dec.class_content_gate,
              'target': dec.class_content_target, 'class_embed': dec.class_content_embed,
              'summary': observer.summary(),
              'seconds': time.time() - started,
              'layer_note': 'Hidden outputs of every executed decoder layer; no extra classification heads are evaluated.'}
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / 'class_prior_norms.json').write_text(json.dumps(result, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
