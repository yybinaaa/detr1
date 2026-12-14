#!/usr/bin/env python
"""Build a TensorRT FP16 or INT8 engine from a run's ONNX file. One script for both families (doc 7.2).

    python quant/build_engine.py --exp A1 --seed 42 --precision fp16
    python quant/build_engine.py --exp A1 --seed 42 --precision int8

INT8 is plain post-training quantisation: INT8 + FP16 flags (layers without an INT8 kernel fall
back to FP16), IInt8EntropyCalibrator2, batch 1, the committed calibration list from the training
split (quant/calib_images.txt) preprocessed exactly as in training. No per-layer precision
overrides (doc 7.5). Writes <run>/quant/<precision>.engine, <precision>_layers.json (engine
inspector, needs DETAILED profiling verbosity) and <precision>_build.json with the count of layers
that do not run in INT8.

QAT runs (entries with a `qat` block, qat_train.py) export Q/DQ nodes with their own scales. Their INT8 engine
is explicit: INT8 + FP16 flags and no calibrator, so the layers without Q/DQ (the transformer) run in FP16.

TensorRT 10.3 aborts the INT8 calibration pass of every model here with an internal assertion
("region should have been removed from Graph::regions", issue #7). The options below exist to
narrow that down; the defaults are the design-doc configuration:
    --int8-only            INT8 without the FP16 flag (fallback layers run in FP32)
    --calibrator minmax    IInt8MinMaxCalibrator instead of IInt8EntropyCalibrator2
    --profiling default    builder profiling verbosity left at its default (no per-layer formats)

Mixed precision (diagnostic, #180): `--fp16-segments backbone encoder decoder heads` (any subset, see
quant/precision_segments.py) builds an INT8 engine from the plain INT8 engine's calibration cache with the scales
of every tensor produced in those segments removed, so TensorRT runs those layers in FP16 and the rest with the
identical INT8 scales. The plain INT8 engine must be built first; a build that recalibrates instead of reading
the filtered cache stops. Files are named by precision_segments.artifact_tag, e.g.
<run>/quant/int8_fp16-backbone.engine; the build record counts INT8 layers per segment (engine inspector).
Backbone stages (`stem res2 res3 res4 res5`) can be listed instead of `backbone`; the record then also counts INT8
layers per stage (engine_layers_by_stage). `input` (#186) drops only the network input's scale, so the first
convolution reads an unquantized image.

Scale override (diagnostic, #185): `--scale-override FILE.json` (written by quant/stem_activations.py:
{"tag": "stemcal-p9999", "amax": {tensor: amax}}) builds a pure INT8 engine from the plain INT8 engine's cache with
only those tensors' scales replaced by amax / 127. Files are named int8_<tag>; the same no-recalibration check
applies. Cannot be combined with --fp16-segments.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
from quant import pipeline  # noqa: E402
from quant import precision_segments  # noqa: E402
from quant import precision_audit  # noqa: E402
from quant import gray_split  # noqa: E402
from quant.fp32_verification import qat_export_binding, require_verified_fp32  # noqa: E402

import tensorrt as trt  # noqa: E402
import torch  # noqa: E402  (CUDA buffers; avoids a pycuda dependency)


def calibration_images(path, data_root=None):
    """data_root: another contrast level's root (common.sibling_root, #191); its train labels equal ours."""
    names = [x.strip() for x in Path(path).read_text().splitlines() if x.strip() and not x.startswith('#')]
    allowed = {im['file_name'] for im in json.loads(common.annotation_path('train').read_text())['images']}
    if len(names) != len(set(names)) or any(name not in allowed for name in names):
        raise ValueError('Calibration list must contain unique image names from the frozen training split')
    root = (Path(data_root or common.DATA_ROOT) / 'images/train').resolve()
    paths = [(root / name).resolve() for name in names]
    if any(not p.is_relative_to(root) or not p.is_file() for p in paths):
        raise ValueError('Calibration image is missing or outside the training directory')
    return paths


CALIBRATORS = {'entropy2': 'IInt8EntropyCalibrator2', 'minmax': 'IInt8MinMaxCalibrator'}


def calibration_cache_key(export, calib_list, fingerprint, calibrator, calib_domain=None, onnx_variant=None):
    """Identity of a plain INT8 calibration cache: <run>/quant/int8_calibration_<key>.cache. calib_domain (#191):
    the images come from that other contrast level; absent keeps the keys of earlier caches."""
    identity = {'onnx': export['onnx_sha256'], 'calibration_list': common.sha256(calib_list),
                'split': fingerprint, 'family': export['family'], 'input_size': pipeline.SIZE,
                'calibrator': calibrator}
    if calib_domain:
        identity['calib_domain'] = calib_domain
    if onnx_variant:  # #193: sha256 of the variant graph the engine is built from
        identity['onnx_variant'] = onnx_variant
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def make_calibrator(kind, family, images, cache):
    base = getattr(trt, CALIBRATORS[kind])

    class Calibrator(base):
        def __init__(self):
            base.__init__(self)
            self.family, self.images, self.cache, self.index = family, images, Path(cache), 0
            self.buffer = torch.empty((1, 3, pipeline.SIZE, pipeline.SIZE), dtype=torch.float32, device='cuda')

        def get_batch_size(self):
            return 1

        def get_batch(self, names):
            if self.index >= len(self.images):
                return None
            x, _, _ = pipeline.PREPROCESS[self.family](self.images[self.index])
            self.buffer.copy_(torch.from_numpy(x))
            self.index += 1
            if self.index % 50 == 0:
                print('CALIBRATION', self.index, len(self.images), flush=True)
            return [int(self.buffer.data_ptr())]

        def read_calibration_cache(self):
            return self.cache.read_bytes() if self.cache.exists() else None

        def write_calibration_cache(self, cache):
            self.cache.write_bytes(bytes(cache))

    return Calibrator()


def layer_precisions(engine):
    """Per-layer formats from the engine inspector. A layer counts as INT8 if any of its inputs or
    outputs is an Int8 tensor; everything else (FP16/FP32 fallback, shape ops) is 'not INT8'."""
    inspector = engine.create_engine_inspector()
    info = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
    layers = []
    for layer in info.get('Layers', []):
        if isinstance(layer, str):  # inspector without DETAILED verbosity returns names only
            layers.append({'name': layer, 'formats': [], 'int8': None, 'type': None})
            continue
        formats = [t.get('Format/Datatype', '') for t in layer.get('Inputs', []) + layer.get('Outputs', [])]
        layers.append({'name': layer.get('Name'), 'type': layer.get('LayerType'), 'formats': formats,
                       'int8': any('int8' in f.lower() for f in formats)})
    return layers, info


def keep_decoder_boundary_fp16(network):
    """Convert encoder outputs to FP16 only on the edges consumed by the decoder."""
    encoder_outputs = set()
    decoder_layers = []
    for index in range(network.num_layers):
        layer = network.get_layer(index)
        owner = precision_segments.segment_of(layer.name)
        if owner == 'encoder':
            encoder_outputs.update(layer.get_output(j).name for j in range(layer.num_outputs))
        elif owner == 'decoder':
            decoder_layers.append(layer)

    casts = {}
    for layer in decoder_layers:
        for index in range(layer.num_inputs):
            tensor = layer.get_input(index)
            if tensor is None or tensor.name not in encoder_outputs or tensor.is_shape_tensor:
                continue
            if tensor.name not in casts:
                cast = network.add_cast(tensor, trt.DataType.HALF)
                cast.name = tensor.name + '/BoundaryCastToFP16'
                output = cast.get_output(0)
                output.name = cast.name + '_output'
                casts[tensor.name] = output
            layer.set_input(index, casts[tensor.name])
    if not casts:
        raise SystemExit('no encoder-to-decoder floating tensor matched --fp16-decoder-boundary')
    return sorted(casts)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exp')
    p.add_argument('--seed', type=int)
    p.add_argument('--run')
    p.add_argument('--precision', choices=['fp32', 'fp16', 'int8'], required=True,
                   help='fp32 = TensorRT without reduced-precision flags (backend control for fp16/int8)')
    p.add_argument('--calib-list', help='default: the dataset\'s list, or --calib-domain\'s')
    p.add_argument('--workspace-gb', type=float, default=8)
    p.add_argument('--int8-only', action='store_true', help='INT8 without the FP16 flag (diagnostic)')
    p.add_argument('--calibrator', choices=sorted(CALIBRATORS), default='entropy2')
    p.add_argument('--profiling', choices=['detailed', 'default'], default='detailed')
    p.add_argument('--no-tf32', action='store_true', help='clear TensorRT\'s default TF32 flag (strict FP32 math, diagnostic)')
    p.add_argument('--fp16-segments', nargs='+', default=[], choices=precision_segments.CHOICES,
                   help='INT8 only: keep these parts of the model in FP16 (diagnostic mixed precision)')
    p.add_argument('--scale-override', help='INT8 only: JSON {"tag", "amax": {tensor: amax}} from '
                   'quant/stem_activations.py; replaces those scales in the plain INT8 cache (pure INT8, #185)')
    p.add_argument('--calib-domain', help='INT8 only: calibrate on this other contrast level of the dataset (same '
                   'file names), e.g. neu_det_c050; writes int8_cal-<domain>.engine (#191)')
    p.add_argument('--onnx-variant', help='INT8 only: build from <run>/quant/<TAG>.onnx, a graph derived from the '
                   'verified export with only biases moved (quant/bias_correction.py; <TAG>.json binds it to the '
                   'export); writes int8_<TAG>.engine (#193)')
    p.add_argument('--float-tensors', nargs='+', default=[], metavar='SUBSTRING',
                   help='with --onnx-variant (#196): drop the INT8 scales of every network tensor whose name contains '
                   'one of these substrings from the variant\'s own calibration cache, so TensorRT keeps them in '
                   'FP16/FP32; writes int8_<TAG>-<--float-tag>.engine. Build the plain variant engine first.')
    p.add_argument('--float-tag', default='rawfp', help='suffix of the --float-tensors engine tag')
    p.add_argument('--require-stem-weights', choices=['Int8', 'Half', 'Float'],
                   help='Reject a build unless all three stem convolutions have this inspector weight type')
    p.add_argument('--fp16-decoder-boundary', action='store_true',
                   help='keep encoder scales and cast encoder-to-decoder inputs to FP16 (requires decoder in --fp16-segments)')
    a = p.parse_args()
    if a.onnx_variant in gray_split.TAGS:
        if a.float_tensors or a.calib_list is not None:
            p.error('gray-split requires ordinary calibration on the registered training images')
        if a.require_stem_weights not in (None, 'Int8'):
            p.error('gray-split requires Int8 stem weights')
        a.require_stem_weights = 'Int8'
    if a.require_stem_weights and a.profiling != 'detailed':
        p.error('--require-stem-weights requires detailed profiling')
    calib_root, calib_record = None, None
    if a.calib_domain:
        if a.precision != 'int8' or a.int8_only or a.calibrator != 'entropy2' or a.fp16_segments or a.scale_override:
            p.error('--calib-domain needs --precision int8, the default calibrator and no other INT8 variant option')
        calib_root, calib_record = common.sibling_root(a.calib_domain, 'train')
    if a.onnx_variant and (a.precision != 'int8' or a.int8_only or a.calibrator != 'entropy2' or a.fp16_segments
                           or a.scale_override or a.calib_domain
                           or not a.onnx_variant.replace('-', '').replace('_', '').isalnum()):
        p.error('--onnx-variant is a plain tag and needs --precision int8 with no other INT8 variant option')
    if a.float_tensors and (not a.onnx_variant or not a.float_tag.replace('-', '').isalnum()):
        p.error('--float-tensors needs --onnx-variant and a plain --float-tag')
    if a.calib_list is None:
        a.calib_list = str(common.repo_path(common.DATASETS[a.calib_domain]['calibration_list'])
                           if a.calib_domain else common.calibration_list())
    if a.precision != 'int8' and (a.int8_only or a.calibrator != 'entropy2' or a.fp16_segments):
        p.error('--int8-only/--calibrator/--fp16-segments apply to --precision int8 only')
    if a.fp16_segments and a.int8_only:
        p.error('--fp16-segments needs the FP16 flag; drop --int8-only')
    segments = precision_segments.check(a.fp16_segments)
    if a.fp16_decoder_boundary and ('decoder' not in segments or 'encoder' in segments):
        p.error('--fp16-decoder-boundary needs decoder in --fp16-segments and the encoder left INT8-eligible')
    override = json.loads(Path(a.scale_override).read_text()) if a.scale_override else None
    if override is not None:
        if a.precision != 'int8' or segments or a.int8_only or a.calibrator != 'entropy2':
            p.error('--scale-override needs --precision int8, the default calibrator and no --fp16-segments/--int8-only')
        if not str(override.get('tag', '')).replace('-', '').replace('_', '').isalnum() or not override.get('amax'):
            p.error('--scale-override file needs a plain "tag" and a non-empty "amax"')
    tag = (f"int8_{override['tag']}" if override else f'int8_cal-{a.calib_domain}' if a.calib_domain
           else f'int8_{a.onnx_variant}-{a.float_tag}' if a.float_tensors
           else f'int8_{a.onnx_variant}' if a.onnx_variant else precision_segments.artifact_tag(a.precision, segments))
    fingerprint = common.verify_split()
    run = common.resolve(a.run) if a.run else common.run_dir(a.exp, a.seed)
    qdir = run / 'quant'
    export = json.loads((qdir / 'export.json').read_text())
    family = export['family']
    # QAT runs (qat_train.py) export Q/DQ nodes with their own scales: explicit INT8, no calibrator. Their ONNX
    # Runtime FP32 check is skipped (fp32_verification.QAT_SKIP_REASON); the export only has to be unchanged.
    explicit = common.explicit_qat(common.experiment(export['experiment']))
    fp32_verification = qat_export_binding(run) if explicit else require_verified_fp32(run, export['onnx'])
    if explicit and (a.precision != 'int8' or a.int8_only or a.calibrator != 'entropy2' or segments or a.calib_domain
                     or a.onnx_variant):
        p.error('a QAT export carries its Q/DQ scales: build it with --precision int8 and no calibrator options')
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    major = int(trt.__version__.split('.')[0])
    flags = 0 if major >= 10 else 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    onnx_path, variant = Path(export['onnx']), None
    if a.onnx_variant:
        onnx_path = qdir / f'{a.onnx_variant}.onnx'
        record = json.loads((qdir / f'{a.onnx_variant}.json').read_text())
        variant = {'tag': a.onnx_variant, 'onnx': str(onnx_path), 'sha256': common.sha256(onnx_path),
                   'record': str(qdir / f'{a.onnx_variant}.json')}
        if record.get('base_onnx_sha256') != export['onnx_sha256'] or record.get('onnx_variant_sha256') != variant['sha256']:
            raise SystemExit(f'{onnx_path} is not the variant its record describes, or not of this export; rewrite it')
    if not parser.parse(onnx_path.read_bytes()):
        raise SystemExit('ONNX parse failed:\n' + '\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(a.workspace_gb * 2 ** 30))
    if a.profiling == 'detailed':
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    use_fp16 = a.precision == 'fp16' or (a.precision == 'int8' and not a.int8_only)
    if use_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    if a.no_tf32:
        config.clear_flag(trt.BuilderFlag.TF32)
    fp16_tensors = {}  # tensor name -> segment, for every tensor produced by a layer of an FP16 segment
    if segments:
        for i in range(network.num_layers):
            layer = network.get_layer(i)
            segment = precision_segments.segment_of(layer.name)
            stage = precision_segments.stage_of(layer.name)
            owner = stage if stage in segments else segment
            if owner in segments:
                for j in range(layer.num_outputs):
                    fp16_tensors[layer.get_output(j).name] = owner
        if precision_segments.INPUT in segments:
            fp16_tensors[network.get_input(0).name] = precision_segments.INPUT
        missing = [s for s in segments if s not in set(fp16_tensors.values())]
        if missing:
            raise SystemExit(f'no network layer matched FP16 segment(s) {missing}')
    decoder_boundary = keep_decoder_boundary_fp16(network) if a.fp16_decoder_boundary else []
    scales = None
    calib = None
    if explicit:
        config.set_flag(trt.BuilderFlag.INT8)
    elif a.precision == 'int8':
        images = calibration_images(a.calib_list, calib_root)
        if not images:
            raise SystemExit(f'Empty calibration list {a.calib_list}; run quant/make_calib_list.py')
        config.set_flag(trt.BuilderFlag.INT8)
        cache_key = calibration_cache_key(export, a.calib_list, fingerprint, a.calibrator, a.calib_domain,
                                          variant['sha256'] if variant else None)
        base_cache = qdir / f'int8_calibration_{cache_key}.cache'
        cache_path = qdir / f'{tag}_calibration_{cache_key}.cache' if (a.calib_domain or variant) else base_cache
        if override is not None:
            if not base_cache.exists():
                raise SystemExit(f'{base_cache} is missing: build the plain INT8 engine first')
            text, replaced = precision_segments.override_calibration_cache(base_cache.read_text(), override['amax'])
            cache_path = qdir / f'{tag}_calibration_{cache_key}.cache'
            cache_path.write_text(text)
            scales = {'base_cache': str(base_cache), 'base_cache_sha256': common.sha256(base_cache),
                      'override_file': str(Path(a.scale_override).resolve()),
                      'override_sha256': common.sha256(a.scale_override), 'replaced': replaced}
        if segments:
            if not base_cache.exists():
                raise SystemExit(f'{base_cache} is missing: build the plain INT8 engine first; '
                                 'FP16-segment variants reuse its scales')
            text, kept, dropped = precision_segments.filter_calibration_cache(base_cache.read_text(), set(fp16_tensors))
            cache_path = qdir / f'{tag}_calibration_{cache_key}.cache'
            cache_path.write_text(text)
            scales = {'base_cache': str(base_cache), 'base_cache_sha256': common.sha256(base_cache),
                      'kept': len(kept), 'dropped': len(dropped),
                      'dropped_per_segment': {s: sum(fp16_tensors[n] == s for n in dropped) for s in segments}}
            if not all(scales['dropped_per_segment'].values()):
                raise SystemExit(f'no calibration scale of FP16 segment(s) found: {scales["dropped_per_segment"]}')
        if a.float_tensors:
            variant_cache = qdir / f'int8_{a.onnx_variant}_calibration_{cache_key}.cache'
            if not variant_cache.exists():
                raise SystemExit(f'{variant_cache} is missing: build the plain --onnx-variant {a.onnx_variant} engine first')
            names = set()
            for i in range(network.num_layers):
                layer = network.get_layer(i)
                for j in range(layer.num_outputs):
                    name = layer.get_output(j).name
                    if any(sub in name for sub in a.float_tensors):
                        names.add(name)
            text, kept, dropped = precision_segments.filter_calibration_cache(variant_cache.read_text(), names)
            if not dropped:
                raise SystemExit(f'no calibration scale matched --float-tensors {a.float_tensors}')
            cache_path = qdir / f'{tag}_calibration_{cache_key}.cache'
            cache_path.write_text(text)
            scales = {'base_cache': str(variant_cache), 'base_cache_sha256': common.sha256(variant_cache),
                      'float_tensors': a.float_tensors, 'kept': len(kept), 'dropped': sorted(dropped)}
        calib = make_calibrator(a.calibrator, family, images, cache_path)
        cache_reused = calib.cache.exists()
        config.int8_calibrator = calib
    started = time.time()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise SystemExit('TensorRT build failed')
    if (segments or override is not None or a.float_tensors) and calib.index:
        raise SystemExit('TensorRT recalibrated instead of reading the edited cache; the variant is not what was asked')
    engine_path = qdir / f'{tag}.engine'
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(bytes(serialized))
    if engine is None:
        raise SystemExit('TensorRT could not deserialize the new engine')
    layers, raw = layer_precisions(engine)
    audit = precision_audit.inspect_convolutions(raw)
    if a.require_stem_weights:
        try:
            precision_audit.require_stem_weights(audit, a.require_stem_weights)
        except ValueError as exc:
            common.save_json(qdir / f'{tag}_rejected.json',
                             {'reason': str(exc), 'required': a.require_stem_weights, 'audit': audit})
            raise SystemExit(str(exc)) from exc
    engine_path.write_bytes(bytes(serialized))
    common.save_json(qdir / f'{tag}_layers.json', raw)
    by_segment, by_stage = {}, {}
    for layer in layers:
        seg = precision_segments.engine_layer_segment(layer['name']) or 'none'
        row = by_segment.setdefault(seg, {'layers': 0, 'int8': 0})
        row['layers'] += 1
        row['int8'] += int(bool(layer['int8']))
        stage = precision_segments.engine_layer_stage(layer['name'])
        if stage is not None:
            row = by_stage.setdefault(stage, {'layers': 0, 'int8': 0})
            row['layers'] += 1
            row['int8'] += int(bool(layer['int8']))
    not_int8 = [l for l in layers if l['int8'] is False]
    counted = a.precision == 'int8' and a.profiling == 'detailed'  # default verbosity gives names only
    report = {'family': family, 'experiment': export['experiment'], 'precision': a.precision, 'artifact_tag': tag,
              'fp16_segments': segments, 'scale_override_tag': override['tag'] if override else None,
              'fp16_segment_tensors': {s: sum(v == s for v in fp16_tensors.values()) for s in segments},
              'fp16_decoder_boundary_tensors': decoder_boundary,
              'calibration_scales': scales, 'calib_domain': calib_record, 'onnx_variant': variant,
              'engine_layers_by_segment': by_segment if counted else None,
              'engine_layers_by_stage': by_stage if counted else None,
              'engine': str(engine_path), 'engine_mb': engine_path.stat().st_size / 2 ** 20,
              'engine_sha256': common.sha256(engine_path),
              'build_seconds': time.time() - started, 'onnx_sha256': export['onnx_sha256'],
              'quantization': ('explicit_qdq' if explicit else 'implicit_calibration') if a.precision == 'int8' else None,
              'tensorrt': trt.__version__,
              'builder_flags': (['FP16'] if use_fp16 else []) + (['INT8'] if a.precision == 'int8' else []),
              'tf32': bool(config.get_flag(trt.BuilderFlag.TF32)),
              'profiling_verbosity': a.profiling,
              'calibrator': CALIBRATORS[a.calibrator] if calib else None,
              'calibration_list': a.calib_list if calib else None,
              'calibration_list_sha256': common.sha256(a.calib_list) if calib else None,
              'calibration_images': len(calib.images) if calib else None,
              'calibration_cache': str(calib.cache) if calib else None,
              'calibration_cache_reused': cache_reused if calib else None,
              'layers_total': len(layers),
              'layers_not_int8': len(not_int8) if counted else None,
              'layers_not_int8_names': [l['name'] for l in not_int8][:500] if counted else None,
              'grid_sample_layers': [l['name'] for l in layers if 'grid' in (l['name'] or '').lower()
                                     or 'grid' in (l['type'] or '').lower()],
              'split_fingerprint': fingerprint, 'fp32_verification': fp32_verification,
              'environment': common.environment_record()}
    report.update(precision_audit=audit, required_stem_weights=a.require_stem_weights)
    common.save_json(qdir / f'{tag}_build.json', report)
    print('ENGINE_BUILT', json.dumps({k: report[k] for k in ['experiment', 'artifact_tag', 'engine_mb', 'layers_total',
                                                             'layers_not_int8', 'engine_layers_by_segment',
                                                             'tensorrt']}))


if __name__ == '__main__':
    main()
