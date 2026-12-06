"""INT8 quantization-aware fine-tuning (QAT) of RT-DETR students, the way TensorRT runs the INT8 engines of #151:
every convolution in INT8, the transformer (AIFI layer, decoder) in floating point.

attach(model)
    RepVGG blocks are fused into their deploy convolution first. deploy() is the form that is exported and
    quantized, and a later deploy() would otherwise overwrite the trained fused weights from the stale branches,
    so the branches are removed and the block's conversion becomes a no-op. Then every nn.Conv2d is wrapped by
    QuantConv2d: per-tensor symmetric INT8 on its input (scale = amax / 127, zero point 0, range [-128, 127]) and
    per-channel symmetric INT8 on its weight (scale = max |w| of the output channel / 127), straight-through
    gradients. Only the convolution inputs and weights carry Q/DQ (TensorRT fuses a Q into its producer), as in
    TensorRT's explicit-quantization recommendations; batch norm after a convolution stays and TensorRT folds it
    per channel, which commutes with per-channel weight quantization.
calibrate(model, batches)
    input amax of every QuantConv2d by the KL-divergence (entropy) criterion as pytorch-quantization implements it:
    a 2048-bin histogram of |x| (two passes: maximum, then histogram), 128 levels, the largest clipping bin with
    the smallest divergence. Diagnostics only (qat_probe.py): on the ReLU outputs of the backbone, whose histogram
    has a large spike of exact zeros, it clips at 0.13-0.57 of TensorRT's ranges and the KDG18 student falls to
    16.6 AP50:95 (#165). The QAT runs take the input ranges of the start run's TensorRT PTQ engine instead
    (tensorrt_amax; qat_train.ptq_ranges).
freeze_bn(model)
    batch-norm running statistics stay as they are while the affine parameters train.
prepare_export(model)
    weight scales frozen into buffers, so the ONNX Q/DQ scales are build-time constants.
resolve(exp, seed)
    an entry's per-seed start weights and (self-distillation) teacher.
tensorrt_amax(model, cache, onnx)
    the input ranges a TensorRT PTQ engine calibrated (its INT8 calibration cache, IInt8EntropyCalibrator2 on the
    500-image list), mapped onto the wrapped convolutions through the ONNX graph the engine was built from. With
    them the fake-quantized KDG18 student scores 50.72 against 50.66 for the engine itself (#165).
"""
import copy
import math
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

QMIN, QMAX, LEVELS = -128, 127, 127
BINS = 2048
SEEDS = (42, 43, 44)
SPEC_KEYS = {'start', 'start_sha256', 'updates', 'lr', 'lr_backbone', 'ema_decay', 'eval_steps', 'calibration'}
# Optional (#192): scope = which convolutions are fake-quantized during the fine-tuning ('all': every one, after
# RepVGG fusion; 'stem': the three stem convolutions only, no fusion; 'none': none, the same fine-tuning without
# quantization as a control); deploy = how the result reaches TensorRT ('qdq': explicit Q/DQ scales, the QAT18
# entries; 'ptq': the fine-tuned weights saved as a plain model and calibrated like any run).
OPTIONAL_SPEC_KEYS = {'scope': ('all', 'stem', 'none'), 'deploy': ('qdq', 'ptq')}
STEM_PREFIX = 'backbone.conv1.'
CALIBRATION_METHODS = ('tensorrt_ptq',)
CALIBRATION = {'method': 'tensorrt_ptq', 'images': 'quant.calibration_list'}


class QuantConv2d(nn.Module):
    """nn.Conv2d with INT8 fake quantization of its input (per tensor) and weight (per output channel)."""

    def __init__(self, conv):
        super().__init__()
        if not isinstance(conv, nn.Conv2d):
            raise TypeError('QuantConv2d wraps an nn.Conv2d')
        self.conv = conv
        self.register_buffer('input_amax', torch.tensor(-1.0))  # set by calibrate(); <= 0 means not calibrated
        self.register_buffer('weight_scale', torch.zeros(conv.out_channels))  # used once frozen for export
        self.register_buffer('_zero', torch.zeros((), dtype=torch.int32), persistent=False)
        self.register_buffer('_wzero', torch.zeros(conv.out_channels, dtype=torch.int32), persistent=False)
        self.enabled = True
        self.quant_input = True  # diagnostics (qat_probe.py): either half of the fake quantization alone
        self.quant_weight = True
        self.frozen_weight_scale = False
        self.observer = None  # calibration: called with the input tensor

    def current_weight_scale(self):
        if self.frozen_weight_scale:
            return self.weight_scale
        w = self.conv.weight.detach().float()
        return (w.abs().amax(dim=(1, 2, 3)) / LEVELS).clamp(min=1e-8)

    def quantize_input(self, x):
        scale = (self.input_amax / LEVELS).float()
        return torch.fake_quantize_per_tensor_affine(x.float(), scale, self._zero, QMIN, QMAX).to(x.dtype)

    def quantize_weight(self):
        w = self.conv.weight.float()
        return torch.fake_quantize_per_channel_affine(w, self.current_weight_scale().float(), self._wzero, 0,
                                                      QMIN, QMAX)

    def forward(self, x):
        if self.observer is not None:
            self.observer(x.detach())
        if not self.enabled:
            return self.conv(x)
        c = self.conv
        x = self.quantize_input(x) if self.quant_input else x
        w = self.quantize_weight() if self.quant_weight else c.weight
        return F.conv2d(x, w, c.bias, c.stride, c.padding, c.dilation, c.groups)


def quant_modules(model):
    return [m for m in model.modules() if isinstance(m, QuantConv2d)]


def fuse_repvgg(model):
    """Fuse every RepVGG block into its 3x3 deploy convolution and freeze that form; returns the count."""
    count = 0
    for m in model.modules():
        if type(m).__name__ != 'RepVggBlock':
            continue
        if hasattr(m, 'conv1'):
            m.convert_to_deploy()
            del m.conv1, m.conv2
        m.convert_to_deploy = _noop
        count += 1
    return count


def _noop():
    return None


def attach(model, scope='all'):
    """scope 'all': fuse RepVGG, then wrap every convolution. 'stem': wrap the stem convolutions only (module paths
    under backbone.conv1.), no fusion. 'none': nothing. Returns (fused blocks, wrapped convolutions)."""
    if scope not in OPTIONAL_SPEC_KEYS['scope']:
        raise ValueError(f'unknown qat scope {scope!r}')
    if quant_modules(model):
        raise ValueError('model already carries fake quantization')
    fused = fuse_repvgg(model) if scope == 'all' else 0
    targets = [(f'{pname}.{name}' if pname else name, parent, name, child)
               for pname, parent in model.named_modules() for name, child in parent.named_children()
               if isinstance(child, nn.Conv2d)]
    if scope == 'stem':
        targets = [t for t in targets if t[0].startswith(STEM_PREFIX)]
        if len(targets) != 3:
            raise ValueError(f'expected 3 stem convolutions under {STEM_PREFIX}, found {len(targets)}')
    elif scope == 'none':
        targets = []
    for _, parent, name, child in targets:
        setattr(parent, name, QuantConv2d(child))
    model.qat_attached = scope
    return fused, len(targets)


def plain_state(model, state):
    """A state dict of an attached model, rewritten for the same model without fake quantization (deploy 'ptq'):
    `<conv>.conv.<param>` -> `<conv>.<param>`, the quantization buffers dropped. Only for scopes without fusion."""
    if getattr(model, 'qat_attached', None) == 'all':
        raise ValueError('a fused model has no plain counterpart; scope all deploys as qdq')
    names = quant_names(model)
    out = {}
    for key, value in state.items():
        owner = next((n for n in names if key.startswith(n + '.')), None)
        if owner is None:
            out[key] = value
            continue
        rest = key[len(owner) + 1:]
        if rest.startswith('conv.'):
            out[f'{owner}.{rest[5:]}'] = value
        elif rest not in ('input_amax', 'weight_scale'):
            raise ValueError(f'unexpected state key {key}')
    return out


def set_enabled(model, enabled):
    for m in quant_modules(model):
        m.enabled = bool(enabled)


def check_calibrated(model):
    bad = [i for i, m in enumerate(quant_modules(model)) if not float(m.input_amax) > 0]
    if bad:
        raise ValueError(f'{len(bad)} quantized convolutions have no calibrated input range')


def freeze_bn(model):
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


def prepare_export(model):
    for m in quant_modules(model):
        m.weight_scale.copy_(m.current_weight_scale())
        m.frozen_weight_scale = True
    check_calibrated(model)


def entropy_amax(hist, max_value, levels=128, start=128):
    """TensorRT-style KL calibration over a histogram of |x| on [0, max_value] (as pytorch-quantization's
    _compute_amax_entropy, vectorised): for every candidate edge i >= start the first i bins, with the tail added to
    the last, are compared with their 128-level requantized version; the last minimum of the divergence wins."""
    hist = np.asarray(hist, dtype=np.float64)
    bins = len(hist)
    if max_value <= 0 or hist.sum() <= 0:
        return 1e-6
    edges = np.linspace(0, max_value, bins + 1)
    start = min(start, bins)
    divergences = np.full(bins + 1 - start, np.inf)
    for n, i in enumerate(range(start, bins + 1)):
        ref = hist[:i].copy()
        ref[-1] += hist[i:].sum()
        nonzero = hist[:i] > 0
        index = (np.arange(i) * levels) // i
        sums = np.bincount(index[nonzero], weights=hist[:i][nonzero], minlength=levels)
        counts = np.bincount(index[nonzero], minlength=levels)
        mean = np.divide(sums, counts, out=np.zeros(levels), where=counts > 0)
        q = np.where(nonzero, mean[index], 0.0)
        if q.sum() <= 0 or ref.sum() <= 0:
            continue
        p, q = ref / ref.sum(), q / q.sum()
        mask = p > 0
        if np.any(q[mask] <= 0):
            continue
        divergences[n] = float(np.sum(p[mask] * np.log(p[mask] / q[mask])))
    if not np.isfinite(divergences).any():
        return float(max_value)
    last = len(divergences) - 1 - int(np.argmin(divergences[::-1]))
    return max(float(edges[start + last]), 1e-6)


@torch.no_grad()
def calibrate(model, batches, bins=BINS):
    """batches: callable returning a fresh iterable of input image batches on the model's device."""
    mods = quant_modules(model)
    if not mods:
        raise ValueError('attach() the fake quantization first')
    was_training = model.training
    model.eval()
    set_enabled(model, False)
    maxima = [0.0] * len(mods)

    def watch_max(i):
        def observe(x):
            maxima[i] = max(maxima[i], float(x.abs().max()))
        return observe

    hists = [torch.zeros(bins, dtype=torch.float64) for _ in mods]

    def watch_hist(i):
        def observe(x):
            if maxima[i] > 0:
                hists[i] += torch.histc(x.abs().float(), bins, 0, maxima[i]).double().cpu()
        return observe

    images = 0
    try:
        for watch in (watch_max, watch_hist):
            for i, m in enumerate(mods):
                m.observer = watch(i)
            images = 0
            for x in batches():
                model(x)
                images += len(x)
    finally:
        for m in mods:
            m.observer = None
        set_enabled(model, True)
        model.train(was_training)
    if not images:
        raise ValueError('no calibration images')
    rows = []
    for m, peak, hist in zip(mods, maxima, hists):
        amax = entropy_amax(hist.numpy(), peak)
        m.input_amax.fill_(amax)
        rows.append({'max': peak, 'amax': amax, 'clipped_share': float(hist[int(amax / peak * bins):].sum() /
                                                                       max(hist.sum(), 1)) if peak > 0 else 0.0})
    check_calibrated(model)
    return {'images': images, 'method': 'entropy', 'bins': bins, 'levels': 128, 'modules': len(mods), 'ranges': rows}


def quant_names(model):
    """Module paths of the wrapped convolutions, in quant_modules() order."""
    return [name for name, m in model.named_modules() if isinstance(m, QuantConv2d)]


def read_tensorrt_cache(path):
    """TensorRT INT8 calibration cache: {tensor name: scale}. The first line names the calibrator; every other
    line is `<tensor>: <big-endian float32 scale in hex>` (amax = scale * 127)."""
    lines = [x for x in Path(path).read_text().splitlines() if x.strip()]
    if not lines or not lines[0].startswith('TRT-'):
        raise ValueError(f'{path} is not a TensorRT calibration cache')
    scales = {}
    for line in lines[1:]:
        name, sep, value = line.rpartition(':')
        if not sep or not name.strip():
            raise ValueError(f'unreadable calibration cache line {line!r}')
        scales[name.strip()] = struct.unpack('!f', bytes.fromhex(value.strip()))[0]
    return scales


def onnx_module_path(node_name):
    """torch.onnx scope name of a node -> module path: '/model/encoder/input_proj.0/input_proj.0.0/Conv' ->
    'encoder.input_proj.0.0' (a child of a container repeats its parent's name before its own index)."""
    parts = [p for p in node_name.split('/') if p]
    if len(parts) < 3 or parts[0] != 'model':
        return None
    path, previous = [], None
    for part in parts[1:-1]:
        path.append(part[len(previous) + 1:] if previous is not None and part.startswith(previous + '.') else part)
        previous = part
    return '.'.join(path)


def conv_input_tensors(onnx_path):
    """{module path: name of the input tensor} for every Conv node of an exported (non-QAT) graph."""
    import onnx
    graph = onnx.load(str(onnx_path), load_external_data=False).graph
    found = {}
    for node in graph.node:
        if node.op_type == 'Conv':
            path = onnx_module_path(node.name)
            if path is not None:
                found[path] = node.input[0]
    return found


def tensorrt_amax(model, cache_path, onnx_path):
    """Per wrapped convolution, the input amax of the TensorRT PTQ engine; (found, missing module paths)."""
    scales = read_tensorrt_cache(cache_path)
    inputs = conv_input_tensors(onnx_path)
    found, missing = {}, []
    for name in quant_names(model):
        tensor = inputs.get(name)
        if tensor is not None and tensor in scales and scales[tensor] > 0:
            found[name] = scales[tensor] * LEVELS
        else:
            missing.append(name)
    return found, missing


def check_spec(spec):
    unknown = set(spec) - SPEC_KEYS - set(OPTIONAL_SPEC_KEYS)
    missing = SPEC_KEYS - set(spec)
    if unknown or missing:
        raise ValueError(f'qat block: unknown {sorted(unknown)}, missing {sorted(missing)}')
    for key, allowed in OPTIONAL_SPEC_KEYS.items():
        if key in spec and spec[key] not in allowed:
            raise ValueError(f'qat.{key} must be one of {allowed}')
    if (spec.get('scope', 'all') == 'all') != (spec.get('deploy', 'qdq') == 'qdq'):
        raise ValueError('scope all deploys as qdq; scopes stem and none deploy as ptq')
    if set(spec['start_sha256']) != set(SEEDS):
        raise ValueError(f'qat.start_sha256 needs seeds {SEEDS}')
    updates = spec['updates']
    if not isinstance(updates, int) or updates <= 0:
        raise ValueError('qat.updates must be a positive integer')
    steps = spec['eval_steps']
    if steps != sorted(set(steps)) or steps[0] != 0 or steps[-1] != updates:
        raise ValueError('qat.eval_steps must increase from 0 to qat.updates')
    for key in ('lr', 'lr_backbone'):
        if not (isinstance(spec[key], float) and 0 < spec[key] < 1e-3):
            raise ValueError(f'qat.{key} must be a small positive float')
    if not (isinstance(spec['ema_decay'], float) and 0 < spec['ema_decay'] < 1):
        raise ValueError('qat.ema_decay must be in (0, 1)')
    if spec['calibration'] != CALIBRATION:
        raise ValueError('qat.calibration must be {method: tensorrt_ptq, images: quant.calibration_list}: the input '
                         'ranges of the start run\'s PTQ engine, calibrated on that list')
    return spec


def resolve(exp, seed):
    """The entry for one seed: start weights (and a per-seed teacher) with their pinned SHA256."""
    if 'qat' not in exp:
        return exp
    seed = int(seed)
    if seed not in SEEDS:
        raise ValueError(f'QAT entries are registered for seeds {SEEDS}')
    spec = check_spec(exp['qat'])
    out = copy.deepcopy(exp)
    out['weights'] = exp['weights'].format(seed=seed)
    out['weights_sha256'] = spec['start_sha256'][seed]
    teacher = out.get('distill')
    if teacher and isinstance(teacher.get('teacher_weights_sha256'), dict):
        teacher['teacher_weights'] = teacher['teacher_weights'].format(seed=seed)
        teacher['teacher_weights_sha256'] = teacher['teacher_weights_sha256'][seed]
    out['qat_seed'] = seed
    return out


def scope_of(exp):
    return exp['qat'].get('scope', 'all') if 'qat' in exp else None
