"""P21-3. Paired image resampling for the original weld KDG18 stem precision comparison."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import shutil
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
import unified_eval
from quant import gray_guard_box_iou as box, gray_paired_ap as ap
from quant.gray_report import check, read
from quant.gray_transfer import freeze

TAGS = ('fp16', 'int8', 'int8_fp16-stem')
CLASSES = ('overlap', 'porosity', 'slag', 'spatter', 'undercut', 'weld')
METRICS = ('ap50_95', 'ap50', 'ap75')
KEYS = [(s, t) for s in ap.SEEDS for t in TAGS]
ROOT = common.ROOT
ANN_HASH = 'd0d14670a74b0e5f8b3e63bc00acc8a37f6275c1ba706734f557c6641e5a11d9'


def history(repo):
    """Extract only the published numbers and digests needed for a read-only replay."""
    rows = []
    for seed, tag in KEYS:
        name = f'KDG18_s{seed}'
        q = (repo / 'results/stem_fp16_recheck_issue184_2026-12-01' / name if tag == TAGS[2]
             else repo / 'results/runs/rtdetr_vs_yolo26' / name / 'quant')
        build, metrics, timing = [read(q / f) for f in (
            f'{tag}_build.json', f'tensorrt_{tag}_metrics.json', f'tensorrt_{tag}_latency.json')]
        latency = timing['execute_only_ms']
        check(build['engine_sha256'] == timing['engine_sha256'] and metrics['annotations_sha256'] == ANN_HASH
              and metrics['images'] == 349 and metrics['detections_in_file'] == 349 * 300
              and [latency[k] for k in ('warmup', 'runs', 'batch')] == [50, 300, 1]
              and len(latency['samples_ms']) == 300, 'Unexpected historical measurement')
        classes = [metrics['per_class'][key] for key in CLASSES]
        check([x['category_id'] for x in classes] == list(range(6))
              and [x['val_boxes'] for x in classes] == [112, 1636, 453, 130, 77, 106], 'Changed labels')
        rows.append(dict(seed=seed, tag=tag, engine=build['engine_sha256'], onnx=build['onnx_sha256'],
                         calibration=build.get('calibration_list_sha256'),
                         images=metrics['split_fingerprint']['images/val'],
                         overall=[metrics[k]*100 for k in METRICS],
                         classes=[[x[k]*100 for k in METRICS[:2]] for x in classes],
                         execute_median_ms=float(np.median(latency['samples_ms']))))
    return rows


def validate_history(rows):
    check([(r['seed'], r['tag']) for r in rows] == KEYS and len({r['engine'] for r in rows}) == 9
          and len({r['images'] for r in rows}) == 1, 'Missing or repeated historical stream')
    for start in range(0, 9, 3):
        p, i, m = rows[start:start+3]
        check(p['onnx'] == i['onnx'] == m['onnx'] and i['calibration']
              and i['calibration'] == m['calibration'], 'Unpaired model or calibration')


def check_groups(groups, labels, draws):
    for group in groups:
        check(len({tuple(sorted(labels[i])) for i in group}) == 1, 'Conflicting duplicate labels')
    for cid in range(6):
        present = np.array([any(k == cid and not ignore and not crowd
                                for k, _, ignore, crowd in labels[g[0]]) for g in groups])
        check(present[draws].any(axis=1).all(), 'A draw omits a category')


def expand(groups, draw):
    return [iid for index in draw for iid in groups[index]]


def registration():
    check(common.DATASET == 'weld' and common.INPUT_SIZE == 1280 and tuple(common.CLASSES) == CLASSES
          and ap.SEEDS == (42, 43, 44) and (ap.RNG_SEED, ap.DRAWS) == (560, 2000)
          and ap.AUDIT == (0, 999, 1999) and unified_eval.SCORE_THRESHOLD == .001
          and unified_eval.MAX_DETECTIONS == 300, 'Protocol changed')
    ref = read(ROOT / 'reference.json')
    validate_history(ref)
    check(common.sha256(common.annotation_path('val')) == ANN_HASH, 'Changed validation labels')
    ann = read(common.annotation_path('val'))
    ids = sorted(im['id'] for im in ann['images'])
    files = sorted(im['file_name'] for im in ann['images'])
    check(len(set(ids)) == len(ids) == len(set(files)) == 349 and len(ann['annotations']) == 2514
          and sorted((c['id'], c['name']) for c in ann['categories']) == list(enumerate(CLASSES)),
          'Wrong validation data')
    images, labels = [], defaultdict(list)
    digest = hashlib.sha256()
    for im in sorted(ann['images'], key=lambda r: r['file_name']):
        name = im['file_name']
        sha = common.sha256(common.DATA_ROOT / 'images/val' / name)
        images.append(dict(file_name=name, id=im['id'], sha256=sha))
        digest.update(name.encode() + b'\0' + sha.encode() + b'\0')
    check(digest.hexdigest() == ref[0]['images'], 'Changed validation image')
    for a in ann['annotations']:
        labels[a['image_id']].append((a['category_id'], tuple(a['bbox']),
                                      a.get('ignore', 0), a.get('iscrowd', 0)))
    groups = ap.stats.groups_for(images)
    check(sorted(map(len, groups)) == [1]*317 + [2]*16, 'Unexpected duplicate structure')
    draws = ap.indices(len(groups))
    check_groups(groups, labels, draws)
    jobs = []
    for row in ref:
        q = ROOT / 'inputs' / str(row['seed']) / row['tag']
        check(common.sha256(q / 'model.engine') == row['engine'], 'Different deployment engine')
        jobs.append(dict(row, predictions_sha256=common.sha256(q / 'predictions.json')))
    reg = dict(phase='p213', dataset='weld', split='val', model='KDG18', images=len(ids), gt=2514,
               annotation_sha256=ANN_HASH, ids_sha256=ap.digest(ids), seed=ap.RNG_SEED, draws=ap.DRAWS,
               draws_sha256=hashlib.sha256(draws.astype('<i4').tobytes()).hexdigest(),
               grouping='image_sha256', group_count=len(groups), groups_sha256=ap.digest(groups),
               audit_indices=list(ap.AUDIT), categories=['overall', *CLASSES], metrics=list(METRICS),
               primary='mixed_int8 overall ap50_95 pp', jobs=jobs)
    return reg, ids, groups


def validate_predictions(data, job, ids):
    tag = job['tag']
    mixed = tag == TAGS[2]
    check(data['ids'] == ids and data['backend'] == 'tensorrt' and data['engine_sha256'] == job['engine']
          and data['precision'] == ('int8' if mixed else tag) and data['preprocess'] == 'default'
          and data.get('split', 'val') == 'val' and data.get('engine_tag', tag) == tag
          and (data.get('fp16_segments') == ['stem'] if mixed else not data.get('fp16_segments'))
          and not data.get('input_fake_quant') and not data.get('image_domain'),
          'Wrong validation stream')
    count = defaultdict(int)
    for row in data['results']:
        count[row['image_id']] += 1
    check(set(count) == set(ids) and set(count.values()) == {300}, 'Truncated detections')


def metrics(precision):
    """Input dimensions are category, IoU threshold and recall grid."""
    check(precision.shape == (6, 10, 101) and np.isfinite(precision).all()
          and np.all((precision >= 0) & (precision <= 1)), 'Missing category or invalid precision')
    values = precision.mean(axis=2)
    per_class = np.column_stack([values.mean(axis=1), values[:, 0], values[:, 5]])
    return 100 * np.vstack([per_class.mean(axis=0), per_class])


def sample(cells, ids):
    """Reuse image-local matching only. Stable merges preserve draw order on ties."""
    grid = np.linspace(0, 1, 101)
    precision = np.zeros((6, 10, 101))
    for cid, by_id in cells.items():
        rows = [by_id[i] for i in ids if i in by_id]
        positives = sum(row['n'] for row in rows)
        check(positives > 0, 'Draw omitted a category')
        scores = np.concatenate([row['score'] for row in rows])
        order = np.argsort(-scores, kind='stable')
        tp = np.concatenate([row['tp'] for row in rows], axis=1)[:, order].cumsum(axis=1)
        total = np.concatenate([row['valid'] for row in rows], axis=1)[:, order].cumsum(axis=1)
        pr = tp / (total + np.spacing(1))
        envelope = np.maximum.accumulate(pr[:, ::-1], axis=1)[:, ::-1]
        for t, recall in enumerate(tp / positives):
            pos = recall.searchsorted(grid)
            valid = pos < len(scores)
            precision[cid, t, valid] = envelope[t, pos[valid]]
    return metrics(precision)


def pack(ev):
    cells = {cid: {} for cid in range(6)}
    for row in ev.evalImgs:
        if row is None or row['aRng'] != ev.params.areaRng[0] or row['maxDet'] != 100:
            continue
        valid = ~row['dtIgnore'].astype(bool)
        cells[row['category_id']][row['image_id']] = dict(
            score=np.asarray(row['dtScores']), valid=valid, tp=valid & (row['dtMatches'] > 0),
            n=np.count_nonzero(row['gtIgnore'] == 0))
    return cells


def explicit(ann, detections, ids):
    """Copy images, annotations and detections, then redo COCO matching from scratch."""
    from pycocotools.coco import COCO
    images = {im['id']: im for im in ann['images']}
    gt, pred = defaultdict(list), defaultdict(list)
    for row in ann['annotations']:
        gt[row['image_id']].append(row)
    for row in detections:
        pred[row['image_id']].append(row)
    copied, labels, boxes = [], [], []
    for j, iid in enumerate(ids, 1):
        copied.append(dict(images[iid], id=j))
        for g in gt[iid]:
            labels.append(dict(g, id=len(labels)+1, image_id=j))
        boxes.extend(dict(d, image_id=j) for d in pred[iid])
    coco = COCO()
    coco.dataset = dict(images=copied, annotations=labels, categories=ann['categories'], info=ann.get('info', {}))
    coco.createIndex()
    return evaluation(unified_eval.run_eval(coco, boxes))


def evaluation(ev):
    check(list(ev.params.catIds) == list(range(6)), 'Changed category order')
    result = metrics(ev.eval['precision'][:, :, :, 0, -1].transpose(2, 0, 1))
    check(np.allclose(result[0], 100*ev.stats[:3], atol=1.e-9, rtol=0), 'COCO summary mismatch')
    return result


def score_detections(detections, ids, groups, reference=None):
    from pycocotools.coco import COCO
    gt = COCO(str(common.annotation_path('val')))
    ev = unified_eval.run_eval(gt, detections, img_ids=ids)
    direct = evaluation(ev)
    cells = pack(ev)
    if reference is not None:
        check(np.allclose(direct[0], reference['overall'], atol=1.e-9, rtol=0)
              and np.allclose(direct[1:, :2], reference['classes'], atol=1.e-9, rtol=0),
              'Historical AP mismatch')
    check(np.allclose(sample(cells, ids), direct, atol=1.e-9, rtol=0), 'COCO replay changed')
    values = np.empty((1+ap.DRAWS, 7, 3))
    values[0] = direct
    for j, indices in enumerate(ap.indices(len(groups))):
        draw = expand(groups, indices)
        values[j+1] = sample(cells, draw)
        if j in ap.AUDIT:
            check(np.allclose(explicit(gt.dataset, detections, draw), values[j+1], atol=1.e-9, rtol=0),
                  'Explicit duplicate-image audit changed')
    return values


def stream(job, ids, groups):
    path = ROOT / 'inputs' / str(job['seed']) / job['tag'] / 'predictions.json'
    validate_predictions(read(path), job, ids)
    detections, _, _ = unified_eval.load_predictions(path, ids)
    values = score_detections(detections, ids, groups, job)
    check(common.sha256(path) == job['predictions_sha256'], 'Prediction changed during evaluation')
    print('VERIFIED p213', job['seed'], job['tag'], flush=True)
    return values


def estimate(data):
    check(data.shape == (3, ap.DRAWS+1, 7, 3) and np.isfinite(data).all(), 'Incomplete AP draws')
    means = data.mean(axis=0)
    return dict(by_seed=data[:, 0].tolist(), point=means[0].tolist(),
                percentile_95=np.quantile(means[1:], [.025, .975], axis=0, method='linear').tolist(),
                samples_sha256=hashlib.sha256(data.astype('<f8').tobytes()).hexdigest())


def summarize(scores):
    check(len(scores) == len(KEYS), 'Missing streams')
    p, i, m = np.stack(scores).reshape(3, 3, ap.DRAWS+1, 7, 3).swapaxes(0, 1)
    check(np.allclose((m-i)-(p-i), m-p, atol=1.e-10, rtol=0), 'Paired differences changed')
    for j, seed in enumerate(ap.SEEDS):
        for series in (p, i, m):
            check(np.allclose(series[j, :, 0], series[j, :, 1:].mean(1), atol=1.e-10, rtol=0),
                  'Category mean mismatch')
        print('VERIFIED p213', seed, 'paired', flush=True)
    return {key: estimate(x) for key, x in dict(fp16=p, int8=i, mixed=m, mixed_int8=m-i,
                                               mixed_fp16=m-p, fp16_int8=p-i).items()}


def process(phase, action, seal):
    path = ROOT / f'{phase}_inputs.json'
    if seal or action == 'run':
        box.guard.space()
        check(shutil.disk_usage(ROOT).free >= 17039360 * 1024, 'Insufficient output allowance')
    reg, ids, groups = registration()
    freeze(path, reg, 'run' if seal else 'report')
    if action == 'check':
        print('CHECKED', phase, 'nine frozen weld streams')
        return
    with ProcessPoolExecutor(max_workers=3) as pool:
        scores = list(pool.map(stream, reg['jobs'], [ids] * len(KEYS), [groups] * len(KEYS)))
    summary = dict(reg, inputs_sha256=common.sha256(path), paired_ap=summarize(scores))
    check(registration()[0] == reg, 'Changed input manifest')
    freeze(path, reg, 'report')
    if action == 'run':
        check(shutil.disk_usage(ROOT).free >= 17039360 * 1024, 'Insufficient output allowance')
    freeze(ROOT / f'WELDAP_{phase}.json', summary, action)
    print('AUDITED p213 9 streams, 3 paired seeds, 2000 grouped draws, explicit COCO copies', flush=True)


if __name__ == '__main__':
    box.cli(__file__, __doc__, {'p213': 'weld'}, 'WELDAP', lambda _: 'weld', process)
