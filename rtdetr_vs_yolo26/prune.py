"""Structured channel pruning of the RT-DETR-R18 student (paper contribution 2, "量化减脂"): PR18-* entries.

Only channels that live inside one block are removed, so no residual sum, concatenation, encoder hidden width or
transformer dimension changes:

  backbone BasicBlock   the channels between branch2a and branch2b (branch2a's output, branch2b's input); the block
                        input, its output and the shortcut keep their width.
  encoder CSPRepLayer   the hidden channels: conv1 and conv2 outputs, every RepVGG bottleneck (input and output, both
                        branches), conv3 input. A CSPRepLayer whose conv3 is an Identity (hidden == out) is left alone.

Importance: the batch-norm scale |gamma| of the channels (network slimming, Liu et al., ICCV 2017). A CSPRepLayer
channel is scored by the sum over its batch norms (conv1, conv2 and both branches of every bottleneck), each
divided by its own mean |gamma|. Every group keeps the same share of its channels (prune.keep), rounded to a
multiple of 8, the largest scores, in their original order. Uniform keep ratios rather than one global threshold, so
no block is emptied.

plan(model, spec)       keep indices per group, from the loaded start weights (deterministic)
apply(model, plan)      replaces the convolutions and batch norms by sliced copies, in place; on a freshly built
                        model it gives the pruned shapes, and the run's checkpoints load strictly into it
start(model, exp, path) the training start: the start run's best EMA (SHA256 pinned), plan, apply, prune_plan.json

rtdetr_lib.configure wires it in: the trainer's COCO-weight hook becomes start(); every later build of the run
(resume, evaluation, export, benchmark) applies the saved prune_plan.json of its experiment_config.
"""
import copy
import json
from pathlib import Path

import torch
import torch.nn as nn

import common

SPEC_KEYS = {'start', 'keep', 'criterion', 'round_to', 'scope'}
SCOPES = ('backbone_basic', 'encoder_csp')


def check_spec(spec):
    unknown, missing = set(spec) - SPEC_KEYS, SPEC_KEYS - set(spec)
    if unknown or missing:
        raise ValueError(f'prune block: unknown {sorted(unknown)}, missing {sorted(missing)}')
    if not (isinstance(spec['keep'], float) and 0 < spec['keep'] <= 1):
        raise ValueError('prune.keep must be a float in (0, 1]')
    if spec['criterion'] != 'bn_gamma':
        raise ValueError('prune.criterion must be bn_gamma')
    if not (isinstance(spec['round_to'], int) and spec['round_to'] >= 1):
        raise ValueError('prune.round_to must be a positive integer')
    if not spec['scope'] or set(spec['scope']) - set(SCOPES) or len(set(spec['scope'])) != len(spec['scope']):
        raise ValueError(f'prune.scope must be a subset of {SCOPES}')
    return spec


def kept(channels, keep, round_to):
    """How many of `channels` stay: keep * channels rounded to a multiple of round_to, at least round_to."""
    if keep >= 1:
        return channels
    n = int(round(channels * keep / round_to)) * round_to
    return min(channels, max(round_to, n))


def _gamma(bn):
    return bn.weight.detach().abs().float().cpu()


def groups(model, scope=SCOPES):
    """[(path, kind, module)] of the prunable groups, in module order."""
    found = []
    for path, m in model.named_modules():
        name = type(m).__name__
        if 'backbone_basic' in scope and path.startswith('backbone.') and name == 'BasicBlock':
            found.append((path, 'basic', m))
        elif ('encoder_csp' in scope and path.startswith('encoder.') and name == 'CSPRepLayer'
              and not isinstance(m.conv3, nn.Identity)):
            found.append((path, 'csp', m))
    return found


def _csp_norms(m):
    norms = [m.conv1.norm, m.conv2.norm]
    for b in m.bottlenecks:
        if hasattr(b, 'conv') or not hasattr(b, 'conv1'):
            raise ValueError('prune before RepVGG fusion: the bottleneck branches carry the batch norms')
        norms += [b.conv1.norm, b.conv2.norm]
    return norms


def importance(kind, m):
    if kind == 'basic':
        return _gamma(m.branch2a.norm)
    score = None
    for bn in _csp_norms(m):
        g = _gamma(bn)
        g = g / g.mean().clamp(min=1e-12)
        score = g if score is None else score + g
    return score


def plan(model, spec):
    """Keep indices of every group from the model's current (start) weights."""
    check_spec(spec)
    rows = []
    for path, kind, m in groups(model, spec['scope']):
        score = importance(kind, m)
        n = kept(len(score), spec['keep'], spec['round_to'])
        order = torch.argsort(score, descending=True, stable=True)[:n]
        keep = sorted(int(i) for i in order)
        rows.append({'module': path, 'kind': kind, 'channels': len(score), 'kept': len(keep), 'keep': keep})
    if not rows:
        raise ValueError('no prunable groups in this model')
    return {'spec': spec, 'groups': rows}


def _index(idx, device):
    return torch.as_tensor(idx, dtype=torch.long, device=device)


def _conv(conv, out_idx=None, in_idx=None):
    if conv.groups != 1:
        raise ValueError('grouped convolutions are not pruned here')
    w = conv.weight.data
    if out_idx is not None:
        w = w.index_select(0, _index(out_idx, w.device))
    if in_idx is not None:
        w = w.index_select(1, _index(in_idx, w.device))
    new = nn.Conv2d(w.shape[1], w.shape[0], conv.kernel_size, conv.stride, conv.padding, conv.dilation, 1,
                    bias=conv.bias is not None, padding_mode=conv.padding_mode).to(device=w.device, dtype=w.dtype)
    new.weight.data.copy_(w)
    if conv.bias is not None:
        b = conv.bias.data
        new.bias.data.copy_(b if out_idx is None else b.index_select(0, _index(out_idx, b.device)))
    new.train(conv.training)
    return new


def _norm(bn, idx):
    """A batch norm (nn.BatchNorm2d or rtdetr_pytorch's FrozenBatchNorm2d) restricted to the channels idx."""
    n = len(idx)
    if isinstance(bn, nn.modules.batchnorm._BatchNorm):
        new = type(bn)(n, eps=bn.eps, momentum=bn.momentum, affine=bn.affine,
                       track_running_stats=bn.track_running_stats)
    else:
        new = type(bn)(n)
        if hasattr(bn, 'eps'):
            new.eps = bn.eps
    ref = next(iter(bn.state_dict().values()))
    new = new.to(device=ref.device)
    own = new.state_dict()
    for key, value in bn.state_dict().items():
        own[key].copy_(value if value.dim() == 0 else value.index_select(0, _index(idx, value.device)))
    new.train(bn.training)
    return new


def _prune_basic(m, keep):
    m.branch2a.conv = _conv(m.branch2a.conv, out_idx=keep)
    m.branch2a.norm = _norm(m.branch2a.norm, keep)
    m.branch2b.conv = _conv(m.branch2b.conv, in_idx=keep)


def _prune_csp(m, keep):
    for layer in (m.conv1, m.conv2):
        layer.conv = _conv(layer.conv, out_idx=keep)
        layer.norm = _norm(layer.norm, keep)
    for b in m.bottlenecks:
        for layer in (b.conv1, b.conv2):
            layer.conv = _conv(layer.conv, out_idx=keep, in_idx=keep)
            layer.norm = _norm(layer.norm, keep)
        b.ch_in = b.ch_out = len(keep)  # convert_to_deploy builds the fused convolution from these
    m.conv3.conv = _conv(m.conv3.conv, in_idx=keep)


def apply(model, plan_):
    """Slice every planned group in place; returns the model. A group already at its planned width is an error."""
    for row in plan_['groups']:
        m = model.get_submodule(row['module'])
        kind = row['kind']
        expected = 'BasicBlock' if kind == 'basic' else 'CSPRepLayer'
        if type(m).__name__ != expected:
            raise ValueError(f"{row['module']} is a {type(m).__name__}, not a {expected}")
        width = m.branch2a.conv.out_channels if kind == 'basic' else m.conv1.conv.out_channels
        if width != row['channels']:
            raise ValueError(f"{row['module']} has {width} channels, the plan was made for {row['channels']}")
        keep = row['keep']
        if len(keep) != row['kept'] or keep != sorted(set(keep)) or not 0 <= keep[0] <= keep[-1] < width:
            raise ValueError(f"{row['module']}: invalid keep indices")
        if kind == 'basic':
            _prune_basic(m, keep)
        else:
            _csp_norms(m)  # unfused branches only
            _prune_csp(m, keep)
    model.prune_plan = plan_
    return model


def parameters(model):
    return sum(p.numel() for p in model.parameters())


def start(model, exp, plan_path):
    """Training start of a PR18-* run: load the start EMA (pinned SHA256) strictly into the full model, plan, apply,
    write prune_plan.json. Returns the trainer's pretrained report (with 'sha256')."""
    spec = check_spec(exp['prune'])
    plan_path = Path(plan_path)
    if plan_path.exists() or getattr(model, 'prune_plan', None) is not None:
        raise RuntimeError(f'a fresh pruned start found an existing plan ({plan_path})')
    path = common.resolve(exp['weights'])
    digest = common.sha256(path)
    if digest != exp['weights_sha256']:
        raise SystemExit(f'Prune start {path} sha256 {digest} != pinned {exp["weights_sha256"]}')
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    state = checkpoint.get('ema') if isinstance(checkpoint, dict) else None
    if not isinstance(state, dict):
        raise SystemExit(f'{path} has no flat EMA state')
    model.load_state_dict(state, strict=True)
    before = parameters(model)
    plan_ = plan(model, spec)
    apply(model, plan_)
    after = parameters(model)
    record = {**plan_, 'start': {'experiment': spec['start'], 'path': str(path), 'sha256': digest,
                                 'epoch': checkpoint.get('epoch')},
              'parameters_before': before, 'parameters_after': after}
    plan_path.write_text(json.dumps(record, indent=1))
    print('PRUNE_START', json.dumps({'groups': len(plan_['groups']), 'parameters_before': before,
                                     'parameters_after': after, 'share': round(after / before, 4)}), flush=True)
    return {'type': f"pruned {spec['start']} best EMA", 'path': str(path), 'sha256': digest,
            'source_epoch': checkpoint.get('epoch'), 'prune_plan': str(plan_path),
            'parameters_before': before, 'parameters_after': after}


def load_plan(path):
    record = json.loads(Path(path).read_text())
    check_spec(record['spec'])
    return record


def pruned_copy(model, plan_):
    """A pruned deep copy (tests, diagnostics)."""
    return apply(copy.deepcopy(model), plan_)
