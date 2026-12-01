import fcntl
import hashlib
import json
import math
import os
import re
import runpy
from pathlib import Path
import shutil
import subprocess
import time
import traceback

ROOT = Path('/home/seu/Desktop/detr')
CONTROL = ROOT / '.code_sync/issue180_backbone_stage_20261201_v1'
SOURCE = Path('/tmp/detr1_issue180_boundary_impl_20261130')
PIN = '35f18344dbd382524e9702990869771f30f99358'
PYTHON = ROOT / 'benchmarks/.venv/bin/python'
WRAPPER = ROOT / '.code_sync/issue172R_20261128_v1/python_quant172.sh'
PARENT = ROOT / '.code_sync/issue179U_20261130_v2/final_done_v1'
PARENT_SHA = '8517a66810b4dbd040fe4de4231e533a9c89237bdb38275685c950a3a0060a4f'
STAGES = ('stem', 'res2', 'res3', 'res4', 'res5')
VARIANTS = (('res2',), ('stem',), ('res3',), ('res4',), ('res5',), ('stem', 'res2', 'res3'))
COARSE = ROOT / '.code_sync/issue180_20261130_v8'
MODE = 'backbone_stage'
ENV = dict(os.environ, DETR_ROOT=str(ROOT), DETR_PYTHON=str(PYTHON), QUANT_PYTHON=str(CONTROL/'quant_wrapper.sh'),
           SKIP_ENV='1', AUTOGIT='0', AUTOGIT_PUSH='0', PYTHONDONTWRITEBYTECODE='1',
           GIT_OPTIONAL_LOCKS='0', GIT_TERMINAL_PROMPT='0')
for key in ('DETR_DATASET', 'DETR_SPLIT_MANIFEST'):
    ENV.pop(key, None)
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    ENV[key] = '1'

def read(path):
    return json.loads(Path(path).read_text())

def write(name, value, replace=False):
    path = CONTROL / name
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('x') as file:
        json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write('\n')
    if not replace and path.exists():
        raise FileExistsError(path)
    temporary.replace(path)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as file:
        for chunk in iter(lambda: file.read(2**22), b''):
            h.update(chunk)
    return h.hexdigest()

def status(phase, **extra):
    write('status.json', dict(issue=180, mode=MODE, planned=18, phase=phase, source_commit=PIN, updated_at=time.time(), **extra), replace=True)

def invoke(name, argv, phase, allow_failure=False, **extra):
    log = CONTROL / (name + '.log')
    start = time.time()
    status(phase, step=name, **extra)
    with log.open('x') as file:
        proc = subprocess.Popen(argv, cwd=SOURCE, env=ENV, stdout=file, stderr=subprocess.STDOUT)
        rc = proc.wait()
    receipt = dict(argv=list(map(str, argv)), returncode=rc, seconds=time.time()-start, started_at=start,
                   finished_at=time.time(), log_sha256=sha(log), **extra)
    write(name+'_receipt.json', receipt)
    if rc and not allow_failure:
        raise RuntimeError(f'{name} exited {rc}, see {log.name}')
    return receipt

def verify_source():
    assert subprocess.check_output(['git','-C',str(SOURCE),'rev-parse','HEAD'],env=ENV,text=True).strip()==PIN
    assert not subprocess.check_output(['git','-C',str(SOURCE),'status','--porcelain','--untracked-files=all'],env=ENV,text=True).strip()
    previous = ROOT / '.code_sync/issue180_20261130_v2/source_pin.json'
    pinned = read(previous)['file_sha256']
    updated = {'rtdetr_vs_yolo26/PUBLIC.md', 'rtdetr_vs_yolo26/experiments.yaml', 'rtdetr_vs_yolo26/run.sh', 'rtdetr_vs_yolo26/quant/build_engine.py'}
    git = ['git', '-C', str(SOURCE)]
    for relative in updated:
        pinned[relative] = hashlib.sha256(subprocess.check_output([*git,'show',f'{PIN}:{relative}'],env=ENV)).hexdigest()
    for relative, expected in pinned.items():
        assert sha(SOURCE/relative)==expected, relative

def history(label):
    script = PARENT / 'monitor_completed_issue179.py'
    assert sha(script)=='64a2e4dee41d70bdf1506814b625ceb64d2a8e146b0bfd3f69244e0c6e35389b'
    assert sha(PARENT/'completed.json')==PARENT_SHA
    return invoke(label, ['python3','-B',str(script),PARENT_SHA], 'checking_previous_results')

def gpu_idle():
    return not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()

def inputs(seed):
    original = ROOT / f'outputs/rtdetr_vs_yolo26/NEU-KDG18_s{seed}'
    original_q = original / 'quant'
    working = CONTROL / 'runs' / original.name
    working_q = working / 'quant'
    export = read(original_q/'export.json')
    verification = read(original_q/'fp32_verification.json')
    assert export['experiment']=='NEU-KDG18' and export['seed']==seed and export['inputs']['images']==[1,3,640,640]
    assert export['weights_selection']=='best' and export['weights']=='EMA'
    assert verification['status']=='passed' and verification['full_validation'] and verification['images']==180
    for binding in verification['bindings'].values():
        assert sha(binding['path'])==binding['sha256'], binding['path']
    cache = Path(read(original_q/'int8_build.json')['calibration_cache'])
    assert cache.parent==original_q and cache.is_file() and cache.stat().st_size>0
    paths = [original_q/n for n in ['export.json','fp32_verification.json','fp16.engine','int8.engine','fp16_build.json','int8_build.json',
                                    'test_tensorrt_fp16_metrics.json','test_tensorrt_int8_metrics.json']]
    paths += [cache, Path(export['onnx']), original/'best.pth']
    for binding in verification['bindings'].values():
        path = Path(binding['path'])
        if path not in paths:
            paths.append(path)
    hashes = {str(p):sha(p) for p in paths}
    assert hashes[export['onnx']]==export['onnx_sha256']
    assert hashes[str(original/'best.pth')]==export['checkpoint_sha256']
    baselines = {}
    for precision in ['fp16','int8']:
        build = read(original_q/f'{precision}_build.json')
        metric = read(original_q/f'test_tensorrt_{precision}_metrics.json')
        assert build['engine_sha256']==hashes[str(original_q/f'{precision}.engine')]
        assert metric['images']==360 and metric['split_fingerprint']==verification['split_fingerprint']
        baselines[precision] = {'ap50_95':metric['ap50_95'],'ap50':metric['ap50'],
                                'metric_sha256':hashes[str(original_q/f'test_tensorrt_{precision}_metrics.json')]}
    working_q.mkdir(parents=True)
    for path in [original_q/'export.json', original_q/'fp32_verification.json', cache]:
        dest = shutil.copy2(path, working_q/path.name)
        assert sha(dest)==hashes[str(path)]
    return {'working':str(working),'export':export,'cache_name':cache.name,
            'cache_sha256':hashes[str(cache)],'baselines':baselines,'original_sha256':hashes}

def whole_backbone(seed, reference):
    quant = COARSE / 'runs' / f'NEU-KDG18_s{seed}' / 'quant'
    tag = 'int8_fp16-backbone'
    build_path = quant / f'{tag}_build.json'
    engine_path = quant / f'{tag}.engine'
    metrics_path = quant / f'test_tensorrt_{tag}_metrics.json'
    build, metrics = read(build_path), read(metrics_path)
    assert build['fp16_segments'] == ['backbone']
    assert build['engine_layers_by_segment']['backbone']['int8'] == 0
    assert build['onnx_sha256'] == reference['export']['onnx_sha256']
    assert build['calibration_scales']['base_cache_sha256'] == reference['cache_sha256']
    assert metrics['images'] == 360 and metrics['split_fingerprint'] == build['split_fingerprint']
    assert sha(engine_path) == build['engine_sha256']
    reference['original_sha256'].update({str(p): sha(p) for p in (build_path, metrics_path, engine_path)})
    return dict(ap50_95=metrics['ap50_95'], ap50=metrics['ap50'],
                engine_mib=build['engine_mb'], metrics_sha256=sha(metrics_path))


def cache_entries(path):
    header, *lines = [line for line in path.read_text().splitlines() if line.strip()]
    names = {line.rpartition(':')[0].strip():line for line in lines}
    assert header.startswith('TRT-') and len(names) == len(lines)
    return header, names


def one(number, seed, stages, ref, completed):
    import stage_adapter
    work = Path(ref['working'])
    quant = work / 'quant'
    tag = 'int8_fp16-' + '-'.join(stages)
    evaluation = f'test_tensorrt_{tag}'
    mark = f'{number:02d}_s{seed}_{tag}'
    progress = dict(variant=number, seed=seed, stages=stages, completed=completed)
    args = ['NEU-KDG18', '--seed', str(seed), '--run', str(work), '--precision', 'int8',
            '--fp16-segments', *stages]
    cli = ['bash', str(SOURCE/'rtdetr_vs_yolo26/run.sh')]
    result = dict(number=number, seed=seed, stages=stages, tag=tag)
    assert gpu_idle(), 'GPU busy before variant'
    build_run = invoke(mark+'_build', [*cli, 'engine', *args], 'building', allow_failure=True, **progress)
    build_log = (CONTROL/(mark+'_build.log')).read_text(errors='replace')
    result.update(logs=[mark+'_build.log'], build_seconds=build_run['seconds'])
    if build_run['returncode']:
        return dict(result, outcome='build_failed', returncode=build_run['returncode'],
                    errors=[l for l in build_log.splitlines() if '[TRT] [E]' in l][-8:] or build_log.splitlines()[-5:])
    build_path = quant / f'{tag}_build.json'
    build = read(build_path)
    layer_path = quant / f'{tag}_layers.json'
    layers = read(layer_path)['Layers']
    network_path = quant / f'{tag}_stage_network.json'
    audit = read(network_path)
    networks = audit['network_layers']
    assert set(networks) == set(STAGES) and all(networks.values())
    assert build['artifact_tag'] == tag and build['fp16_segments'] == list(stages)
    assert build['onnx_sha256'] == ref['export']['onnx_sha256']
    assert build['engine_sha256'] == sha(quant/f'{tag}.engine')
    base = quant / ref['cache_name']
    scales = build['calibration_scales']
    assert Path(scales['base_cache']) == base
    assert sha(base) == scales['base_cache_sha256'] == ref['cache_sha256']
    filtered = Path(build['calibration_cache'])
    assert filtered == quant/(tag + '_' + ref['cache_name'].removeprefix('int8_'))
    old_header, old = cache_entries(base)
    new_header, new = cache_entries(filtered)
    removed = set(old) - set(new)
    assert old_header == new_header and all(old.get(n) == v for n, v in new.items())
    assert len(new) == scales['kept'] and len(removed) == scales['dropped']
    assert set(scales['dropped_per_segment']) == set(stages)
    assert all(scales['dropped_per_segment'].values())
    assert all(edge['producer_stage'] not in stages for edge in audit['boundary_edges'].values())
    assert all(n in new for n in audit['boundary_edges'] if n in old)
    cache_reused = (build['calibration_cache_reused'] is True and build['calibration_images'] == 500
                    and build['calibrator'] == 'IInt8EntropyCalibrator2'
                    and 'CALIBRATION ' not in build_log)
    scope = runpy.run_path(str(SOURCE/'rtdetr_vs_yolo26/quant/precision_segments.py'))
    precision = {stage: dict(compute=0, compute_with_half=0, compute_with_int8=0,
                             reformat=0, reformat_with_int8=0) for stage in STAGES}
    unexpected = []
    assigned_compute = 0
    for layer in layers:
        name = layer.get('Name', '')
        owner = {stage_adapter.stage_path(parts) for parts in scope['_paths'](name)} - {None}
        formats = [t.get('Format/Datatype', '').lower() for t in
                   layer.get('Inputs', []) + layer.get('Outputs', [])]
        int8 = any('int8' in f for f in formats)
        half = any('half' in f or 'fp16' in f for f in formats)
        reformat = layer['LayerType'] == 'Reformat'
        if owner and not reformat:
            assigned_compute += 1
            if int8 and owner.intersection(stages):
                unexpected.append(dict(name=name, stages=sorted(owner), formats=formats))
        for stage in owner:
            stat = precision[stage]
            if reformat:
                stat['reformat'] += 1
                stat['reformat_with_int8'] += int(int8)
            else:
                stat['compute'] += 1
                stat['compute_with_half'] += int(half)
                stat['compute_with_int8'] += int(int8)
    result.update(cache_reused=cache_reused, dropped_per_stage=scales['dropped_per_segment'],
                  network_layers={stage:len(ls) for stage, ls in networks.items()},
                  boundary_edges=audit['boundary_edges'], engine_layers=precision,
                  attributed_compute=assigned_compute, unexpected_int8=unexpected,
                  engine_mib=build['engine_mb'], engine_sha256=build['engine_sha256'],
                  filtered_cache_sha256=sha(filtered),
                  records={p.name:sha(p) for p in (build_path, layer_path, network_path)})
    verified = cache_reused and not unexpected and all(precision[s]['compute_with_half'] for s in stages)
    if not verified:
        return dict(result, outcome='precision_or_cache_failed')
    checked = invoke(mark+'_test', [*cli, 'quant-eval', *args, '--backend', 'tensorrt',
                                   '--split', 'test'], 'evaluating', allow_failure=True, **progress)
    result.update(logs=[*result['logs'], mark+'_test.log'], test_seconds=checked['seconds'])
    if checked['returncode']:
        return dict(result, outcome='evaluation_failed', returncode=checked['returncode'],
                    errors=(CONTROL/(mark+'_test.log')).read_text(errors='replace').splitlines()[-8:])
    metric_path = quant / f'{evaluation}_metrics.json'
    timing_path = quant / f'{evaluation}_latency.json'
    metric, timing = read(metric_path), read(timing_path)
    prediction = read(quant / f'{evaluation}_predictions.json')
    truth = read(metric['annotations'])
    ids = {x['id'] for x in truth['images']}
    assert len(ids) == 360 and len(prediction['ids']) == 360 and set(prediction['ids']) == ids
    assert metric['images'] == 360 and metric['annotations_sha256'] == sha(metric['annotations'])
    assert metric['split_fingerprint'] == build['split_fingerprint']
    assert prediction['engine_sha256'] == timing['engine_sha256'] == build['engine_sha256']
    assert (prediction['split'],prediction['backend'],prediction['precision'],prediction['engine_tag']) == (
        'test','tensorrt','int8',tag)
    lat = timing['execute_only_ms']
    assert lat['runs'] == 300 and lat['warmup'] == 50 and len(lat['samples_ms']) == 300
    assert abs(timing['engine_mb'] - build['engine_mb']) < 1e-12
    ap, ap50 = metric['ap50_95'], metric['ap50']
    assert all(math.isfinite(x) and 0 <= x <= 1 for x in (ap, ap50))
    base_ap = ref['baselines']['int8']['ap50_95']
    fp16_ap = ref['baselines']['fp16']['ap50_95']
    assert fp16_ap > base_ap
    result['records'].update({p.name:sha(p) for p in (metric_path,timing_path)})
    return dict(result, outcome='evaluated', ap50_95=ap, ap50=ap50,
                change_from_int8_pp=100*(ap-base_ap), change_from_fp16_pp=100*(ap-fp16_ap),
                recovery_ratio=(ap-base_ap)/(fp16_ap-base_ap), execute_mean_ms=lat['mean'],
                execute_p95_ms=lat['p95'], inference_nvml_peak_mib=timing['gpu_memory_mb'])


def plans_and_tests():
    import stage_adapter
    scope = runpy.run_path(str(SOURCE/'rtdetr_vs_yolo26/quant/precision_segments.py'))
    stage_path = stage_adapter.stage_path
    paths = scope['_paths']
    fixtures = [(f'/model/backbone/{stage}/Conv', name) for stage,name in stage_adapter.SCOPES.items()]
    fixtures.extend([('/model/backbone/MaxPool', 'stem'),('/model/encoder/conv1/Conv', None),
                     ('/model/decoder/res_layers.0/Conv',None),('/model/backbone/res_layers.10/Conv',None)])
    assert all(stage_path(next(paths(name))) == stage for name, stage in fixtures)
    combos = [(seed, stages) for seed in (42,43,44) for stages in VARIANTS]
    assert len(set(combos)) == 18 and all(set(stages).issubset(STAGES) for stages in VARIANTS)
    return combos


def main():
    started = time.time()
    rows = []
    try:
        with (ROOT/'benchmarks/weld_only/.queue.lock').open('r') as queue, (CONTROL/'runner.lock').open('x') as own:
            fcntl.flock(own, fcntl.LOCK_EX|fcntl.LOCK_NB)
            fcntl.flock(queue, fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert set(os.sched_getaffinity(0)) == set(range(32))-{14,15}
            assert os.getpriority(os.PRIO_PROCESS, 0) == 19
            assert sha(WRAPPER) == 'd4faf562f9093e3cae11306369d32c092dc159ca0907c753501f6ef61408291d'
            assert gpu_idle() and shutil.disk_usage(ROOT).free > 5*2**30
            verify_source()
            combos = plans_and_tests()
            write('plan.json',dict(review_ref='2c57b16', source_commit=PIN, matrix=combos,
                                   cast='inputs from any earlier unselected backbone stage only',
                                   requested_stages=list(STAGES), size_gates_mib=[31,36.7],
                                   primary='test COCO AP50:95', mode=MODE))
            invoke('unit_tests',[str(PYTHON),'-B','-m','unittest','rtdetr_vs_yolo26.tests.test_precision_segments',
                                 'rtdetr_vs_yolo26.tests.test_integrity_guards'],'unit_tests')
            bindings = {seed:inputs(seed) for seed in (42,43,44)}
            for seed, reference in bindings.items():
                for kind in ('int8','fp16'):
                    path = ROOT / f'outputs/rtdetr_vs_yolo26/NEU-KDG18_s{seed}/quant/{kind}_build.json'
                    reference['baselines'][kind]['engine_mib'] = read(path)['engine_mb']
                reference['baselines']['whole_backbone'] = whole_backbone(seed, reference)
            write('inputs.json',bindings)
            history('before')
            for index, (seed, stages) in enumerate(combos, 1):
                row = one(index, seed, stages, bindings[seed], len(rows))
                rows.append(row)
                write(f'variant_{index:02d}.json',row)
                if index == 1:
                    write('gate.json',dict(passed=row['outcome']=='evaluated',row=row))
                    if row['outcome'] != 'evaluated':
                        break
            for binding in bindings.values():
                for p, h in binding['original_sha256'].items():
                    assert sha(p) == h, p
            history('after')
            verify_source()
            assert gpu_idle(), 'GPU busy after execution'
            evaluated = sum(row['outcome']=='evaluated' for row in rows)
            phase = 'matrix_complete_awaiting_archive' if evaluated == len(combos) else 'matrix_incomplete_awaiting_archive'
            write('run_receipt.json',dict(returncode=0 if evaluated==len(combos) else 2,
                  variants_planned=len(combos), variants_attempted=len(rows), variants_evaluated=evaluated,
                  outcomes=[r['outcome'] for r in rows], protected_originals=True, source_commit=PIN,
                  seconds=time.time()-started, phase=phase))
            status(phase,completed=len(rows),evaluated=evaluated)
            return 0 if evaluated==len(combos) else 2
    except Exception as error:
        traceback.print_exc()
        if not (CONTROL/'run_receipt.json').exists():
            write('run_receipt.json',dict(returncode=1,error=str(error),variants_complete=len(rows),
                  source_commit=PIN, seconds=time.time()-started,phase='failed'))
        status('failed',error=str(error),completed=len(rows))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
