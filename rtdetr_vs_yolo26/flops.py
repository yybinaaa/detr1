"""One FLOP counter for both environments (torch 2.0.1 for RT-DETR, torch 2.1 for YOLO).

Counts multiply-accumulate work of matrix products and convolutions at the aten level and
reports PARTIAL FLOPs = 2 x MACs (doc 3.5). Element-wise ops, normalisation, softmax, interpolation and
grid_sample are not counted, for either family. The model runs with autograd enabled so that
nn.MultiheadAttention takes its decomposed path (linear + bmm) instead of the fused inference
kernel, which would otherwise be invisible to the counter.
"""
import collections
import math

import torch
from torch.utils._python_dispatch import TorchDispatchMode

aten = torch.ops.aten

FLOP_SCOPE = {
    'coverage': 'partial', 'total_flops_verified': False,
    'counted': ['aten matrix products', 'convolution', 'handled scaled dot product attention'],
    'excluded': ['elementwise operators', 'normalization', 'softmax', 'interpolation',
                 'grid_sample/deformable sampling', 'sorting/top-k', 'postprocessing arithmetic'],
    'definition': '2 FLOPs per multiply-accumulate in handled operators; autograd decomposition, no backward',
    'comparison_limit': 'Different architectures omit different work; not a verified total compute comparison',
}


def _mm(args, out):
    a, b = args[0], args[1]
    return 2 * a.shape[0] * a.shape[1] * b.shape[1]


def _addmm(args, out):
    return _mm(args[1:], out)


def _bmm(args, out):
    a, b = args[0], args[1]
    return 2 * a.shape[0] * a.shape[1] * a.shape[2] * b.shape[2]


def _baddbmm(args, out):
    return _bmm(args[1:], out)


def _conv(args, out):
    x, w = args[0], args[1]
    transposed = bool(args[6]) if len(args) > 6 else False
    kernel = math.prod(w.shape[2:])
    if transposed:
        # weight: [in, out/groups, k...]; every input element touches out/groups * k outputs
        return 2 * x.numel() * w.shape[1] * kernel
    return 2 * out.numel() * w.shape[1] * kernel


def _sdpa(args, out):
    q, k = args[0], args[1]
    b_h = math.prod(q.shape[:-2])
    return 4 * b_h * q.shape[-2] * k.shape[-2] * q.shape[-1]


HANDLERS = {
    aten.mm.default: _mm, aten.addmm.default: _addmm, aten.bmm.default: _bmm,
    aten.baddbmm.default: _baddbmm, aten.convolution.default: _conv,
}
for name in ['_scaled_dot_product_attention_math', '_scaled_dot_product_flash_attention',
             '_scaled_dot_product_efficient_attention', 'scaled_dot_product_attention']:
    op = getattr(aten, name, None)
    if op is not None:
        HANDLERS[op.default] = _sdpa


class FlopCounter(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.flops = collections.Counter()
        self.unhandled_heavy = collections.Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        handler = HANDLERS.get(func)
        if handler is not None:
            first = out[0] if isinstance(out, (tuple, list)) else out
            self.flops[str(func.overloadpacket.__name__)] += int(handler(args, first))
        elif 'attention' in str(func) or 'matmul' in str(func):
            self.unhandled_heavy[str(func)] += 1
        return out

    @property
    def total(self):
        return sum(self.flops.values())


def count(fn, *inputs):
    """Partial counted FLOPs of fn(*inputs); total model FLOPs remain unverified."""
    counter = FlopCounter()
    with torch.enable_grad(), counter:
        fn(*inputs)
    if counter.unhandled_heavy:
        raise RuntimeError(f'Uncounted attention/matmul ops: {dict(counter.unhandled_heavy)}')
    return counter.total, dict(counter.flops)
