"""Fake quantization inserted into an ONNX graph (#187). No TensorRT import, so CPU tests can use it.

insert_activation_fake_quant(model, scales) puts QuantizeLinear -> DequantizeLinear (INT8, zero point 0) on each
named tensor and moves every original consumer of that tensor onto the dequantized copy. The graph is rewritten in
one pass: consumers are renamed in place on the live node list, then the new node list (Q/DQ pairs right after the
producer, or first for a graph input) is assembled once. (#187 v1 kept references to node protos across a
`del graph.node[:]` / `extend`, so only the first target was rewired.)
"""
import numpy as np


def insert_activation_fake_quant(model, scales):
    """In place. scales: {tensor name: INT8 scale}. Returns {tensor name: dequantized tensor name}."""
    from onnx import helper, numpy_helper
    g = model.graph
    inputs = {i.name for i in g.input}
    producer_index = {out: k for k, node in enumerate(g.node) for out in node.output}
    original_consumers = {name: sum(1 for node in g.node for i in node.input if i == name) for name in scales}
    for name in scales:
        if name not in producer_index and name not in inputs:
            raise ValueError(f'{name} is neither produced by a node nor a graph input')
        if original_consumers[name] == 0:
            raise ValueError(f'{name} has no consumer')
    renamed = {name: f'{name}__fq_dq' for name in scales}
    # 1) live rename: every consumer of a target reads its dequantized copy
    for node in g.node:
        for i, name in enumerate(node.input):
            if name in renamed:
                node.input[i] = renamed[name]
    # 2) Q/DQ pairs, grouped by where they go
    after = {}
    for name, scale in scales.items():
        s_name, z_name = f'{name}__fq_scale', f'{name}__fq_zero'
        g.initializer.append(numpy_helper.from_array(np.array(scale, dtype=np.float32), s_name))
        g.initializer.append(numpy_helper.from_array(np.array(0, dtype=np.int8), z_name))
        q = f'{name}__fq_q'
        pair = [helper.make_node('QuantizeLinear', [name, s_name, z_name], [q], name=f'{name}__fq_Q'),
                helper.make_node('DequantizeLinear', [q, s_name, z_name], [renamed[name]], name=f'{name}__fq_DQ')]
        after.setdefault(producer_index.get(name, -1), []).extend(pair)
    # 3) one rebuild of the node list
    nodes = list(after.get(-1, []))
    for k, node in enumerate(g.node):
        nodes.append(node)
        nodes.extend(after.get(k, []))
    rebuilt = [type(n)() for n in nodes]
    for dst, src in zip(rebuilt, nodes):
        dst.CopyFrom(src)
    del g.node[:]
    g.node.extend(rebuilt)
    # 4) check on the final graph: every original consumer now reads the DQ output, nothing reads the raw tensor
    #    except its Q node
    for name, dq in renamed.items():
        on_dq = sum(1 for node in g.node for i in node.input if i == dq)
        on_raw = [node.name for node in g.node for i in node.input if i == name]
        if on_dq != original_consumers[name] or on_raw != [f'{name}__fq_Q']:
            raise RuntimeError(f'{name}: {on_dq} of {original_consumers[name]} consumers on the DQ copy, '
                               f'raw readers {on_raw}')
    return renamed
