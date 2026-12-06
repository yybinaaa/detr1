"""Which part of RT-DETR a TensorRT layer belongs to, for INT8 engines that keep some parts in FP16.

The ONNX exporter names every node by the module call path ('/model/backbone/res_layers.0/.../Conv'); the ONNX
parser keeps that name for the network layers, and the built engine joins fused layers with ' + '. Segments:

    backbone  model.backbone (PResNet)
    encoder   model.encoder (HybridEncoder: input projections, AIFI, CCFM)
    heads     the MLP heads of the decoder: enc_score_head, enc_bbox_head, dec_score_head, dec_bbox_head,
              query_pos_head
    decoder   the rest of model.decoder: input projections, enc_output, query selection, decoder layers

Everything else (the postprocessor, unscoped glue) belongs to no segment and keeps the builder's choice.

Backbone stages (#180 follow-up) split the backbone segment and can be requested in place of it:

    stem      backbone.conv1 (conv1_1..conv1_3) and the max pool
    res2-res5 backbone.res_layers.0-3

A stage and 'backbone' cannot be requested together.

An implicit-INT8 engine runs a layer in INT8 only if its tensors have calibration scales; a tensor without one makes
every layer that produces or consumes it fall back to FP16. A segment is kept in FP16 by dropping, from the plain
INT8 engine's calibration cache, the scales of every tensor its layers produce (filter_calibration_cache). Per-layer
precision constraints were tried first and were not obeyed for the encoder's Conv+SiLU fusions (#180 control).
Pure Python, so the mapping is testable without TensorRT (tests/test_precision_segments.py).
"""
import re

SEGMENTS = ('backbone', 'encoder', 'decoder', 'heads')
STAGES = ('stem', 'res2', 'res3', 'res4', 'res5')  # parts of 'backbone'
INPUT = 'input'  # the network input tensor alone (#186): its consumer, the first convolution, then runs non-INT8
CHOICES = (INPUT,) + SEGMENTS + STAGES
HEADS = ('enc_score_head', 'enc_bbox_head', 'dec_score_head', 'dec_bbox_head', 'query_pos_head')
# a scope path ends at whitespace, brackets, braces, commas, '+' or the '...' that engine names use as an ellipsis
_END = re.compile(r'\.\.\.|[\s\[\]{},+]')


def _paths(name):
    """Module call paths ('/model/<path>/<op>') named in a layer name, as lists of parts."""
    for chunk in (name or '').split('/model/')[1:]:
        yield [part for part in _END.split(chunk, maxsplit=1)[0].split('/') if part]


def _classify(parts):
    if not parts or parts[0] not in ('backbone', 'encoder', 'decoder'):
        return None
    if parts[0] == 'decoder' and any(part.split('.')[0] in HEADS for part in parts[1:]):
        return 'heads'
    return parts[0]


def _stage(parts):
    if not parts or parts[0] != 'backbone' or len(parts) < 2:
        return None
    if parts[1] == 'conv1' or parts[1].startswith('MaxPool'):
        return 'stem'
    head, _, index = parts[1].partition('.')
    if head == 'res_layers' and index.isdigit() and int(index) < 4:
        return f'res{int(index) + 2}'
    return None


def stage_of(name):
    """Backbone stage of one network layer name (its first module path), or None outside the backbone."""
    for parts in _paths(name):
        return _stage(parts)
    return None


def engine_layer_stage(name):
    """Backbone stage of a built engine layer: the stage if every named backbone path agrees, 'mixed' if not,
    None if no backbone path is named."""
    found = {_stage(parts) for parts in _paths(name)} - {None}
    return found.pop() if len(found) == 1 else ('mixed' if found else None)


def segment_of(name):
    """Segment of one network layer name (its first module path), or None."""
    for parts in _paths(name):
        return _classify(parts)
    return None


def engine_layer_segment(name):
    """Segment of a built engine layer, which may fuse several network layers (' + ', or a Myelin
    '{ForeignNode[first...last]}'): the segment if every named path agrees, 'mixed' if they do not, None if
    no path has one."""
    found = {_classify(parts) for parts in _paths(name)} - {None}
    return found.pop() if len(found) == 1 else ('mixed' if found else None)


def check(segments):
    segments = list(segments or [])
    unknown = sorted(set(segments) - set(CHOICES))
    if unknown:
        raise ValueError(f'unknown FP16 segments {unknown}; choose from {list(CHOICES)}')
    if len(set(segments)) != len(segments):
        raise ValueError('an FP16 segment is listed twice')
    if 'backbone' in segments and set(segments) & set(STAGES):
        raise ValueError("list either 'backbone' or backbone stages, not both")
    return [s for s in CHOICES if s in segments]  # canonical order


def artifact_tag(precision, segments):
    """File stem of an engine and its records: 'int8', or 'int8_fp16-backbone-heads' with FP16 segments."""
    segments = check(segments)
    if segments and precision != 'int8':
        raise ValueError('FP16 segments apply to INT8 engines only')
    return precision + (f'_fp16-{"-".join(segments)}' if segments else '')


def filter_calibration_cache(text, drop):
    """A TensorRT calibration cache (first line 'TRT-...', then '<tensor>: <hex scale>') without the scales of the
    tensors in `drop`. Returns (cache text, names of the scales kept, names of the scales dropped)."""
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines or not lines[0].startswith('TRT-'):
        raise ValueError('not a TensorRT calibration cache')
    out, kept, dropped = [lines[0]], [], []
    for line in lines[1:]:
        name, sep, _ = line.rpartition(':')
        if not sep or not name.strip():
            raise ValueError(f'unreadable calibration cache line {line!r}')
        if name.strip() in drop:
            dropped.append(name.strip())
        else:
            kept.append(name.strip())
            out.append(line)
    return '\n'.join(out) + '\n', kept, dropped


def decode_scale(hex_bits):
    """A calibration-cache value: the big-endian IEEE float32 bits of the INT8 scale (amax / 127), in hex."""
    import struct
    return struct.unpack('!f', bytes.fromhex(hex_bits.strip().rjust(8, '0')))[0]


def encode_scale(scale):
    import struct
    return struct.pack('!f', float(scale)).hex()


def read_calibration_scales(text):
    """{tensor name: scale} of a TensorRT calibration cache."""
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines or not lines[0].startswith('TRT-'):
        raise ValueError('not a TensorRT calibration cache')
    scales = {}
    for line in lines[1:]:
        name, sep, value = line.rpartition(':')
        if not sep:
            raise ValueError(f'malformed calibration cache line {line!r}')
        scales[name.strip()] = decode_scale(value)
    return scales


def override_calibration_cache(text, amax):
    """Replace the scales of the named tensors by amax / 127; every other line is kept byte for byte.
    Returns (text, replaced {name: [old_scale, new_scale]}). Every name must already be in the cache."""
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines or not lines[0].startswith('TRT-'):
        raise ValueError('not a TensorRT calibration cache')
    out, replaced = [lines[0]], {}
    for line in lines[1:]:
        name, sep, value = line.rpartition(':')
        name = name.strip()
        if name in amax:
            if not amax[name] > 0:
                raise ValueError(f'amax for {name} must be positive, got {amax[name]}')
            new = float(amax[name]) / 127.0
            replaced[name] = [decode_scale(value), new]
            out.append(f'{name}: {encode_scale(new)}')
        else:
            out.append(line)
    missing = sorted(set(amax) - set(replaced))
    if missing:
        raise ValueError(f'{len(missing)} tensors are not in the calibration cache, e.g. {missing[:3]}')
    return '\n'.join(out) + '\n', replaced


def fake_quant_weight(w, axis=0, bits=8):
    """Per-output-channel symmetric INT8 rounding of a convolution weight (OIHW), as TensorRT quantizes weights.
    bits < 8 (#195, simulation only): the same rounding on 2^(bits-1) - 1 levels per sign."""
    import numpy as np
    if not 2 <= int(bits) <= 8:
        raise ValueError(f'bits must be 2..8, got {bits}')
    qmax = float(2 ** (int(bits) - 1) - 1)
    flat = np.abs(np.moveaxis(w, axis, 0).reshape(w.shape[axis], -1))
    amax = flat.max(axis=1)
    shape = [1] * w.ndim
    shape[axis] = -1
    scale = np.where(amax > 0, amax / qmax, 1.0).reshape(shape)
    return (np.clip(np.round(w / scale), -qmax, qmax) * scale).astype(w.dtype)
