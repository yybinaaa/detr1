"""P21-4. Paired effects of contrast loss for the nine original weld engines."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from quant import gray_weld_paired_ap as weld, gray_weld_contrast_infer as gpu
from quant.gray_report import check, read
from quant.gray_transfer import freeze

PHASE = 'p214'
SUMMARY = 'WELDCON'
ROOT = common.ROOT
PARENT_SHA = 'd0d6202f9804115927e87229208a50b0fe88b3581269245256b4bb60d40203ae'
NAMES = [f'WC{s}_{t}' for s, t in weld.KEYS]
MANIFEST = ROOT / 'p214_inputs.json'


def register():
    base, ids, groups = weld.registration()
    source = ROOT / 'previous'
    parent = source / 'WELDAP_p213.json'
    check(common.sha256(parent) == PARENT_SHA, 'Wrong P21-3 summary')
    ref = read(parent)
    freeze(source / 'p213_inputs.json', base, 'report')
    check(all(ref[k] == v for k, v in base.items())
          and ref['inputs_sha256'] == common.sha256(source / 'p213_inputs.json')
          and gpu.LEVELS == {'c075': .75, 'c050': .5} and gpu.PROBES == (0, 174, 348),
          'Changed reference or controls')
    reg = dict(base, phase=PHASE, parent='p213', parent_sha256=PARENT_SHA,
               primary='c050 minus native, mixed_int8 overall ap50_95 pp',
               levels=gpu.LEVELS, probes=[ids[i] for i in gpu.PROBES])
    return reg, ref, ids, groups


def unpack(data, ids):
    check(data.dtype == np.dtype('<f8') and data.ndim == 2 and data.shape[1] == 7
          and np.isfinite(data).all(), 'Invalid prediction array')
    images, classes, scores = data[:, :3].T
    check(np.isin(images, ids).all() and (np.diff(images) >= 0).all()
          and np.isin(classes, np.arange(6)).all() and (data[:, 5:] >= 0).all()
          and ((scores >= .001) & (scores <= 1.)).all(), 'Invalid detection')
    check((np.unique(images, return_counts=True)[1] <= 300).all()
          and not ((np.diff(images) == 0) & (np.diff(scores) > 0)).any(), 'Detection list changed')
    return [dict(image_id=int(i), category_id=int(c), score=float(s), bbox=box.tolist())
            for i, c, s, box in zip(images, classes, scores, data[:, 3:])]


def cache(index):
    return ROOT / 'runs' / (NAMES[index] + '.npz')


def load(index, job, ids):
    path = cache(index)
    check(path.is_file() and not path.is_symlink() and not path.parent.is_symlink(),
          'Missing or linked contrast stream')
    sha = common.sha256(path)
    with np.load(path, allow_pickle=False) as saved:
        check(set(saved.files) == {'metadata', *gpu.LEVELS}, 'Unexpected levels')
        meta = json.loads(saved['metadata'].item())
        check(meta['index'] == index and meta['engine'] == job['engine']
              and meta['inputs'] == common.sha256(MANIFEST)
              and set(meta['pixels']) == set(gpu.LEVELS) and len(set(meta['pixels'].values())) == 2,
              'Stream metadata changed')
        records = {}
        for key in gpu.LEVELS:
            data = saved[key]
            check(meta['arrays'][key] == hashlib.sha256(data.tobytes()).hexdigest(), 'Damaged stream')
            records[key] = unpack(data, ids)
    check(common.sha256(path) == sha, 'Changed during read')
    return records, dict(meta, cache_sha256=sha, counts={k: len(v) for k, v in records.items()})


def one_engine(index):
    gpu.space()
    reg = read(MANIFEST)
    check(reg['parent_sha256'] == PARENT_SHA and reg['phase'] == PHASE, 'Wrong preregistration')
    path = cache(index)
    check(not path.is_symlink() and not path.parent.is_symlink(), 'Unsafe cache destination')
    if not path.exists():
        subprocess.run([os.environ['QUANT_PYTHON'], '-Bu', gpu.__file__, str(index), str(path)], check=True)
    ids = sorted(im['id'] for im in read(common.annotation_path('val'))['images'])
    records, _ = load(index, reg['jobs'][index], ids)
    print('READY', PHASE, NAMES[index], *[len(records[k]) for k in gpu.LEVELS], flush=True)


def worker(index, job, ids, groups):
    check(not os.environ.get('CUDA_VISIBLE_DEVICES'), 'CPU evaluation must not use a GPU')
    records, receipt = load(index, job, ids)
    with redirect_stdout(io.StringIO()):
        scores = {'native': weld.stream(job, ids, groups)}
        for key, rows in records.items():
            scores[key] = weld.score_detections(rows, ids, groups)
    check(common.sha256(cache(index)) == receipt['cache_sha256'], 'Changed predictions during scoring')
    print('VERIFIED', PHASE, job['seed'], job['tag'], flush=True)
    return scores, receipt


def panels(values):
    check(len(values) == len(NAMES), 'Incomplete contrast set')
    p, i, m = np.stack(values).reshape(3, 3, weld.ap.DRAWS+1, 7, 3).swapaxes(0, 1)
    check(np.allclose((m-i)-(p-i), m-p, atol=1.e-10, rtol=0), 'Inconsistent contrasts')
    return dict(fp16=p, int8=i, mixed=m, mixed_int8=m-i, mixed_fp16=m-p, fp16_int8=p-i)


def paired_change(native, shifted):
    change = {k: shifted[k] - x for k, x in native.items()}
    for key, left, right in [('mixed_int8', 'mixed', 'int8'), ('mixed_fp16', 'mixed', 'fp16'),
                             ('fp16_int8', 'fp16', 'int8')]:
        check(np.allclose(change[key], change[left]-change[right], atol=1.e-10, rtol=0),
              'Interaction differs across subtraction orders')
    return change


def summarize(data, parent):
    def estimates(rows):
        return {k: weld.estimate(x) for k, x in rows.items()}

    scores, receipts = zip(*data)
    check(len(receipts) == 9 and [r['index'] for r in receipts] == list(range(9))
          and all(r['pixels'] == receipts[0]['pixels'] for r in receipts),
          'Mismatched contrast pixels or engine sequence')
    native = panels([r['native'] for r in scores])
    absolute = dict(native=estimates(native))
    check(absolute['native'] == parent['paired_ap'], 'Original paired scores or intervals changed')
    change = {}
    for level in gpu.LEVELS:
        values = panels([r[level] for r in scores])
        absolute[level] = estimates(values)
        change[level] = estimates(paired_change(native, values))
    for j, seed in enumerate(weld.ap.SEEDS):
        for rows in scores[3*j:3*j+3]:
            for level in ('native', *gpu.LEVELS):
                series = rows[level]
                check(np.allclose(series[:, 0], series[:, 1:].mean(1), atol=1.e-10, rtol=0),
                      'Wrong class mean')
        print('VERIFIED', PHASE, seed, 'paired', flush=True)
    return dict(views=absolute, relative_to_native=change, receipts=list(receipts))


def process(action, exp, seal):
    if action == 'plan':
        for name in [*NAMES, SUMMARY]:
            print(name, 'weld')
        return
    check(common.DATASET == 'weld' and 'DETR_SPLIT_MANIFEST' not in os.environ, 'Wrong dataset')
    if action == 'run' and exp in NAMES:
        one_engine(NAMES.index(exp))
        return
    check(not os.environ.get('CUDA_VISIBLE_DEVICES'), 'Unexpected visible GPU')
    if seal or action == 'run':
        gpu.space()
    reg, ref, ids, groups = register()
    freeze(MANIFEST, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', PHASE, 'native streams and two fixed contrast levels')
        return
    n = len(NAMES)
    with ProcessPoolExecutor(max_workers=3) as pool:
        data = list(pool.map(worker, range(n), reg['jobs'], [ids]*n, [groups]*n))
    summary = dict(reg, inputs_sha256=common.sha256(MANIFEST), **summarize(data, ref))
    check(register()[0] == reg, 'Changed contrast inputs')
    freeze(MANIFEST, reg, 'report')
    if action == 'run':
        gpu.space()
    freeze(ROOT / f'{SUMMARY}_{PHASE}.json', summary, action)
    print('AUDITED p214 9 engines, 27 streams, 2000 grouped draws, paired interactions', flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('check', 'plan', 'run', 'report'))
    cli.add_argument('--phase', required=True, choices=[PHASE])
    cli.add_argument('--exp', choices=[*NAMES, SUMMARY])
    cli.add_argument('--seal', action='store_true')
    a = cli.parse_args()
    if (a.seal and a.action != 'check') or (a.action == 'run') != bool(a.exp):
        cli.error('Registration requires check --seal and runs require one recipe')
    try:
        process(a.action, a.exp, a.seal)
    except Exception:
        print('FAILED', PHASE, a.exp or a.action, flush=True)
        raise


if __name__ == '__main__':
    main()
