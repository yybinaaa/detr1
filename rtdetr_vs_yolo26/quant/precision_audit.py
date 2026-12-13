"""Read TensorRT inspector data without loading TensorRT or the engine."""
import re
from collections import Counter

_STEM = re.compile(r'(?:^|/)backbone/conv1/conv1_([123])(?:/|$)')


def inspect_convolutions(info):
    """Record weights separately from tensor formats. Missing inspector data stays unknown."""
    convs = []
    for layer in info.get('Layers', []):
        if not isinstance(layer, dict):
            continue
        kind = layer.get('ParameterType') or layer.get('LayerType') or ''
        if 'convolution' not in kind.lower():
            continue
        name = layer.get('Name') or ''
        blocks = set(_STEM.findall(name))
        convs.append({
            'name': name, 'stem_index': int(next(iter(blocks))) if len(blocks) == 1 else None,
            'weights': (layer.get('Weights') or {}).get('Type') or 'unknown',
            'inputs': [t.get('Format/Datatype', 'unknown') for t in layer.get('Inputs', [])],
            'outputs': [t.get('Format/Datatype', 'unknown') for t in layer.get('Outputs', [])],
        })
    stem = [c for c in convs if c['stem_index'] is not None]
    complete = sorted(c['stem_index'] for c in stem) == [1, 2, 3]
    return {'convolutions': convs, 'weight_counts': dict(Counter(c['weights'] for c in convs)),
            'stem_complete': complete,
            'stem_weights': [c['weights'] for c in sorted(stem, key=lambda c: c['stem_index'])]}


def require_stem_weights(audit, expected):
    if not audit['stem_complete']:
        raise ValueError('Expected exactly one inspector row per RT-DETR stem convolution. Use detailed profiling.')
    actual = audit['stem_weights']
    if not all(dtype.lower() == expected.lower() for dtype in actual):
        raise ValueError(f'Stem weights must be {expected}: TensorRT selected {actual}')
