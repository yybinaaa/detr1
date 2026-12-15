"""Paired validation AP bootstrap for P5-6..8 using read-only P5-3..5 detections."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_contrast_shift as shift, kdg161_stats as stats
from quant.gray_report import check, read

PLANS = {'p56': 'p53', 'p57': 'p54', 'p58': 'p55'}
VIEWS = ('native', 'shifted')
TAGS = ('fp16', 'int8')
ROLES = 'FABMR'
SEEDS = (42, 43, 44)
DRAWS = 2000
RNG_SEED = 560
AUDIT = (0, 999, 1999)
CONTRASTS = ('AB', 'AF', 'BF', 'MF', 'RF', 'MR')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def indices(n):
    rng = np.random.Generator(np.random.PCG64(RNG_SEED))
    return rng.integers(n, size=(DRAWS, n), dtype=np.int32)


def verify_coverage(ann, ids, draws):
    for category in ann['categories']:
        present = {a['image_id'] for a in ann['annotations'] if a['category_id'] == category['id']
                   and not a.get('iscrowd') and not a.get('ignore')}
        mask = np.array([i in present for i in ids])
        check(mask[draws].any(axis=1).all(), 'A draw omits a category')


def registration(phase):
    source = PLANS[phase]
    meta, ids, _, protocol = shift.manifest(source)
    frozen = common.ROOT / 'contrast' / f'{source}_inputs.json'
    shift.gs.tf.freeze(frozen, meta, 'report')
    ann = read(common.annotation_path('val'))
    other, _ = common.sibling_root(meta['target'], 'val')
    for root in (common.DATA_ROOT, other):
        hashes = {common.sha256(root / 'images/val' / x['file_name']) for x in ann['images']}
        check(len(hashes) == len(ids), 'Duplicate image bytes require a grouped design')
    draws = indices(len(ids))
    verify_coverage(ann, ids, draws)
    reg = dict(phase=phase, source_phase=source, dataset=meta['dataset'], target=meta['target'],
               split='val', images=len(ids), ids_sha256=digest(ids), annotations_sha256=meta['annotations_sha256'],
               source_inputs_sha256=common.sha256(frozen), models=dict(zip(ROLES, shift.plan(source)[2])),
               seeds=list(SEEDS), sampling='paired_image_id', generator='PCG64', seed=RNG_SEED, draws=DRAWS,
               draws_sha256=hashlib.sha256(draws.astype('<i4').tobytes()).hexdigest(),
               audit_indices=list(AUDIT), numpy=np.__version__)
    return reg, ids, meta, protocol


def sources(reg, meta, protocol):
    """Tie the two views to each native engine and its already audited parent."""
    source = reg['source_phase']
    root = common.ROOT / 'contrast'
    jobs, reports, engines = [], {}, set()
    for role, exp in reg['models'].items():
        path = root / f'{exp}_{source}.json'
        sha = common.sha256(path)
        report = read(path)
        mount, phase, name = shift.plan(source)[2][exp]
        parent = root / mount / f'{name}_{phase}.json'
        frozen = root / mount / f'{name}_{phase}_inputs.json'
        rows = shift.parent_runs(parent, frozen, meta['parents'][frozen.name], protocol)
        check([r['seed'] for r in report['runs']] == list(SEEDS), 'Wrong seeds')
        expected = dict(meta, experiment=exp, parent_report=parent.name, parent_sha256=common.sha256(parent),
                        protocol=protocol, runs=report['runs'], evaluations=12, historical=6,
                        inputs_sha256=reg['source_inputs_sha256'])
        check(report == expected and common.sha256(path) == sha, f'{exp}: wrong source report')
        reports[path.name] = sha
        for row, original in zip(report['runs'], rows):
            seed = row['seed']
            run = f'{exp}_s{seed}'
            native = root / mount / ('runs' if role == 'F' else 'crossover') / run / 'quant'
            shifted = root / 'runs' / run / 'quant'
            for tag in TAGS:
                cell = row[tag]
                engine = cell['engine']['engine_sha256']
                check(dict(engine=cell['engine'], **cell['native']) == original['results'][exp][tag],
                      'Mismatched native AP or engine')
                check((native / f'{tag}.engine').samefile(shifted / f'{tag}.engine')
                      and common.sha256(native / f'{tag}.engine') == engine and engine not in engines,
                      'Changed, unpaired or repeated engine')
                engines.add(engine)
                for view, q in zip(VIEWS, (native, shifted)):
                    suffix = '' if view == 'native' else '_img-' + reg['target']
                    pred = q / f'tensorrt_{tag}{suffix}_predictions.json'
                    key = (role, seed, tag, view)
                    jobs.append((key, pred, cell[view]['predictions_sha256'], engine, cell[view]['ap_pp']))
    check(len(engines) == 30 and len(jobs) == 60 and len(reports) == 5, 'Incomplete source phase')
    return jobs, reports


def verify_prediction(data, ids, tag, engine, domain):
    record = data['image_domain']
    check((record is None if domain is None else record and record['domain'] == domain)
          and data['backend'] == 'tensorrt' and data['engine_sha256'] == engine
          and data['precision'] == data['engine_tag'] == tag and data['preprocess'] == 'default'
          and not data.get('input_fake_quant') and not data.get('fp16_segments')
          and data['split'] == 'val' and data['ids'] == ids, 'Wrong predictions or image order')


def load_scores(cache, signature):
    check(cache.is_file() and not cache.is_symlink(), 'Missing or linked score cache')
    with np.load(cache, allow_pickle=False) as saved:
        values = saved['scores']
        check(saved['signature'].item() == signature and values.dtype == np.float64
              and values.shape == (DRAWS,) and np.all((0 <= values) & (values <= 100))
              and saved['sha256'].item() == hashlib.sha256(values.tobytes()).hexdigest(),
              'Changed score cache or source binding')
    return values


def stream(job, ids, reg, action):
    key, pred, sha, engine, expected = job
    role, seed, tag, view = key
    check(common.sha256(pred) == sha, 'Changed predictions')
    verify_prediction(read(pred), ids, tag, engine, None if view == 'native' else reg['target'])
    cells, direct = stats.coco_cells(common.annotation_path('val'), pred, ids)
    check(abs(direct * 100 - expected) <= 1e-9 and abs(stats.sample_ap(cells, ids) * 100 - expected) <= 1e-9
          and common.sha256(pred) == sha, 'AP replay differs from frozen measurement')
    draws = indices(len(ids))
    samples = np.asarray(ids)[draws]
    check(hashlib.sha256(draws.astype('<i4').tobytes()).hexdigest() == reg['draws_sha256'], 'Changed draws')
    cache = common.ROOT / 'runs' / f"{reg['phase']}_{role}_{seed}_{tag}_{view}.npz"
    signature = digest([reg, key, sha, engine, expected])
    if action == 'run' and not cache.exists():
        check(not cache.is_symlink() and not cache.parent.is_symlink()
              and shutil.disk_usage(cache.parent).free >= 16 * 2**30 + 2**20, 'Unsafe score destination')
        values = np.array([100 * stats.sample_ap(cells, sample) for sample in samples])
        check(np.all(np.isfinite(values)), 'Invalid AP sample')
        with cache.open('xb') as f:
            np.savez(f, scores=values, signature=signature, sha256=hashlib.sha256(values.tobytes()).hexdigest())
    values = load_scores(cache, signature)
    for index in AUDIT:
        check(abs(stats.sample_ap(cells, samples[index]) * 100 - values[index]) <= 1e-9,
              'Draw replay differs from score cache')
    return key, np.r_[expected, values], common.sha256(cache)


def estimate(delta):
    """Rows are fixed seeds. Column zero contains the full validation results."""
    check(delta.shape == (3, DRAWS + 1) and np.isfinite(delta).all(), 'Incomplete paired AP')
    means = delta.mean(axis=0)
    return dict(by_seed=delta[:, 0].tolist(), mean=float(means[0]),
                percentile_95=np.quantile(means[1:], [.025, .975], method='linear').tolist())


def summarize(scores):
    check(len(scores) == 60, 'Expected all 60 streams')
    result = {}
    for tag in TAGS:
        result[tag] = {}
        for pair in CONTRASTS:
            left, right = pair
            def series(model, view):
                return np.stack([scores[model, seed, tag, view] for seed in SEEDS])
            native, shifted = [series(left, v) - series(right, v) for v in VIEWS]
            change = shifted - native
            other = ((series(left, 'shifted') - series(left, 'native'))
                     - (series(right, 'shifted') - series(right, 'native')))
            check(np.allclose(change, other, rtol=0, atol=1e-10), 'Interaction does not reconcile')
            result[tag][pair] = dict(native=estimate(native), shifted=estimate(shifted), change=estimate(change))
    return result


def process(phase, action, seal):
    reg, ids, meta, protocol = registration(phase)
    frozen = common.ROOT / f'{phase}_inputs.json'
    shift.gs.tf.freeze(frozen, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, len(ids), 'images', DRAWS, 'paired draws, source measurements pending')
        return
    jobs, reports = sources(reg, meta, protocol)
    scores, hashes = {}, {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(stream, job, ids, reg, action) for job in jobs]
        for future in futures:
            key, values, sha = future.result()
            scores[key] = values
            hashes['_'.join(map(str, key))] = sha
            print('VERIFIED', phase, *key, flush=True)
    check(registration(phase) == (reg, ids, meta, protocol) and sources(reg, meta, protocol) == (jobs, reports),
          'Changed source data')
    shift.gs.tf.freeze(frozen, reg, 'report')
    summary = dict(reg, inputs_sha256=common.sha256(frozen), reports=reports, cache_sha256=hashes,
                   engines=30, streams=len(scores), contrasts=summarize(scores))
    shift.gs.tf.freeze(common.ROOT / f'PAIRED_{phase}.json', summary, action)
    print('AUDITED', phase, '60 AP streams, 30 engines, 36 paired intervals', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'check', 'run', 'report'))
    parser.add_argument('--phase', choices=PLANS, required=True)
    parser.add_argument('--exp')
    parser.add_argument('--seal', action='store_true')
    args = parser.parse_args()
    if args.seal and args.action != 'check':
        parser.error('Only check may register the design')
    if args.exp != ('PAIRED' if args.action == 'run' else None):
        parser.error('Use the queue to run the complete paired comparison')
    dataset = shift.plan(PLANS[args.phase])[0]
    if args.action == 'plan':
        print('PAIRED', dataset)
        return
    if args.action != 'run' and (common.DATASET != dataset or 'DETR_SPLIT_MANIFEST' in os.environ):
        env = dict(os.environ, DETR_DATASET=dataset, CUDA_VISIBLE_DEVICES='')
        env.pop('DETR_SPLIT_MANIFEST', None)
        subprocess.run([sys.executable, '-Bu', __file__, *sys.argv[1:]], env=env, check=True)
        return
    check(common.DATASET == dataset and 'DETR_SPLIT_MANIFEST' not in os.environ, 'Wrong dataset')
    try:
        process(args.phase, args.action, args.seal)
    except Exception:
        print('FAILED', args.phase, 'PAIRED', flush=True)
        raise


if __name__ == '__main__':
    main()
