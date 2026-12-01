"""Run the pinned #180 builder/evaluator with stage-specific backbone scopes."""
import json
from pathlib import Path
import sys


STAGES = ('stem', 'res2', 'res3', 'res4', 'res5')
SCOPES = dict(zip(('conv1', 'res_layers.0', 'res_layers.1', 'res_layers.2',
                   'res_layers.3'), STAGES))


def stage_path(parts):
    if len(parts) < 2 or parts[0] != 'backbone':
        return None
    if parts[1] == 'MaxPool':
        return 'stem'
    return SCOPES.get(parts[1])


def prebuild(network, trt, selected, scopes):
    """Keep preceding INT8 scales and explicitly convert only inputs crossing into FP16."""
    producers = {}
    stage_layers = {stage: [] for stage in STAGES}
    selected_layers = []
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        owner = scopes.segment_of(layer.name)
        if owner == 'backbone':
            raise SystemExit(f'unclassified backbone network layer: {layer.name}')
        for j in range(layer.num_outputs):
            tensor = layer.get_output(j)
            if tensor.name in producers:
                raise SystemExit(f'duplicate network tensor: {tensor.name}')
            producers[tensor.name] = owner
        if owner in STAGES:
            stage_layers[owner].append(layer.name)
            if owner in selected:
                selected_layers.append(layer)
    if not all(stage_layers.values()):
        raise SystemExit(f'incomplete backbone scopes: {stage_layers}')
    casts = {}
    boundary_edges = {}
    for layer in selected_layers:
        for i in range(layer.num_inputs):
            tensor = layer.get_input(i)
            if tensor is None or tensor.is_shape_tensor or tensor.dtype != trt.DataType.FLOAT:
                continue
            upstream = producers.get(tensor.name)
            if upstream not in STAGES or upstream in selected:
                continue
            name = tensor.name
            if name not in casts:
                cast = network.add_cast(tensor, trt.DataType.HALF)
                if cast is None:
                    raise SystemExit(f'target FP16 boundary cast failed: {name}')
                cast.name = name + '/StageBoundaryToFP16'
                output = cast.get_output(0)
                output.name = cast.name + '_output'
                casts[name] = output
                boundary_edges[name] = dict(producer_stage=upstream, consumers=[])
            layer.set_input(i, casts[name])
            boundary_edges[name]['consumers'].append(layer.name)
    return dict(network_layers=stage_layers, boundary_edges=boundary_edges)


def run():
    script = Path(sys.argv[1]).resolve()
    sys.argv = [str(script), *sys.argv[2:]]
    sys.path[:0] = [str(script.parent), str(script.parent.parent)]
    from quant import precision_segments as scopes

    old_classify = scopes._classify
    old_segments = scopes.SEGMENTS

    def classify(parts):
        return stage_path(parts) or old_classify(parts)

    scopes._classify = classify
    scopes.SEGMENTS = old_segments + STAGES
    text = script.read_text()
    namespace = {'__file__': str(script), '__name__': '__main__'}
    if script.name == 'build_engine.py':
        old = "    decoder_boundary = keep_decoder_boundary_fp16(network) if a.fp16_decoder_boundary else []"
        new = old + "\n    stage_receipt = stage_prebuild(network, trt, segments, precision_segments)\n"
        new += "    common.save_json(qdir / f'{tag}_stage_network.json', stage_receipt)\n"
        if text.count(old) != 1:
            raise SystemExit('pinned builder hook mismatch')
        text = text.replace(old, new)
        namespace['stage_prebuild'] = prebuild
    elif script.name != 'evaluate_backend.py':
        raise SystemExit(f'unsupported entry point: {script}')
    exec(compile(text, str(script), 'exec'), namespace)


if __name__ == '__main__':
    run()
