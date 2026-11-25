"""#158 A. Compare the three seed-42 best EMA runs on the identical GTs and #156 folds."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import subprocess
import sys

import common
import pa18_metrics as pa
from quant import paired_int8_errors as paired
from quant.ptq_threshold_transfer import make_folds
from unified_eval import run_eval, standard_metrics

MODELS = ('KDG18', 'PA18-B0', 'PA18-G2')
FOCUS = ('porosity', 'spatter')
POLICIES = ('own', 'frozen')
CAUSES = ('encoder_uncovered', 'covered_class_or_location', 'low_score', 'competition',
          'raw_eligible_not_published', 'missing_evidence')
SOURCE = common.REPO / 'results/rtdetr_vs_yolo26_pa18_2026-11-25'
ORIGINAL_GATE = common.REPO / 'results/runs/rtdetr_vs_yolo26/KDG18_s42/quant/fp32_verification.json'


def record(path):
    return {'path': str(path), 'sha256': common.sha256(path)}


def historical_folds(best, manifest, images, ann_sha, split_sha):
    computed, _ = make_folds(manifest, images, ann_sha, 151)
    if (best['stage'] != 'best' or best['training_seed'] != 42 or best['fold_seed'] != 151
            or best['annotations_sha256'] != ann_sha or best['split_manifest_sha256'] != split_sha
            or best['folds'] != computed):
        raise ValueError('Archive #156 and live validation folds differ')
    return best['folds']


def bind_model(model, images, cats, gt_coco, ann_sha, fingerprint, expected):
    run = common.run_dir(model, 42)
    ck = record(run / 'best.pth')
    ppath, mpath = [run / 'eval' / f'best_{tag}.json' for tag in ('predictions', 'metrics')]
    data, pred_sha = paired.load(ppath)
    metric, metric_sha = paired.load(mpath)
    if (ck['sha256'], pred_sha, metric_sha) != expected:
        raise ValueError(f'{model}: historical checkpoint, predictions or metrics changed')
    if (data['experiment'], data['seed'], data['weights'], data['checkpoint_sha256'],
            data['split_fingerprint'], data['input_size']) != (model, 42, 'EMA', ck['sha256'], fingerprint, 1280):
        raise ValueError(f'{model}: expected its best EMA predictions at 1280 on the frozen split')
    if (metric['images'] != len(images) or metric['annotations_sha256'] != ann_sha
            or metric['split_fingerprint'] != fingerprint or Path(metric['predictions']).resolve() != ppath.resolve()):
        raise ValueError(f'{model}: metrics validation binding differs')
    pred = pa.indexed_predictions(data, images, cats)
    flat = [det for rows in pred.values() for det in rows]
    ev = run_eval(gt_coco, flat, img_ids=sorted(images))
    overall, per_cat = standard_metrics(ev)
    measured = {**overall, 'ap75': float(ev.stats[2])}
    for key in ('ap50_95', 'ap50', 'ap75'):
        if not math.isclose(measured[key], metric[key], abs_tol=1e-9, rel_tol=0):
            raise ValueError(f'{model}: official {key} not reproduced')
    for cid, cat in cats.items():
        if not math.isclose(per_cat[cid]['ap50_95'], metric['per_class'][cat['name']]['ap50_95'],
                            abs_tol=1e-9, rel_tol=0):
            raise ValueError(f'{model}: official {cat["name"]} AP not reproduced')
    return pred, {'checkpoint': ck, 'predictions': {'path': str(ppath), 'sha256': pred_sha},
                  'metrics': {'path': str(mpath), 'sha256': metric_sha}, 'official_ap': metric['ap50_95'],
                  'remeasured': measured}


def default_traces(commands):
    paths = {MODELS[0]: common.REPO / 'results/rtdetr_vs_yolo26_query_trace_2026-11-08'}
    for model in MODELS[1:]:
        name = 'trace_PA18_' + model.removeprefix('PA18-')
        matched = [r['argv'] for r in commands['commands'] if r['name'] == name and r['returncode'] == 0]
        if len(matched) != 1:
            raise ValueError(f'{name}: missing or ambiguous #156 trace command')
        argv = matched[0]
        paths[model] = Path(argv[argv.index('--output') + 1])
    return paths


def raw_decoder(row):
    """The trace scores the GT class on every geometric hit, before final class×query top-K."""
    if not row.get('best_final_iou'):
        return None
    best_iou = float(row['best_final_iou'])
    if not 0 <= best_iou <= 1:
        raise ValueError('Invalid final decoder IoU')
    rank = int(row['detector_rank']) if row.get('detector_rank') else None
    precise = bool(row.get('detector_score_full'))
    value = row.get('detector_score_full') or row.get('detector_score')
    score = float(value) if value else None
    if (rank is None) != (score is None) or (score is not None and not 0 <= score <= 1):
        raise ValueError('Inconsistent decoder rank and GT-class score')
    if rank is not None and (not 0 <= rank < 300 or best_iou < .5):
        raise ValueError('Invalid geometric match in decoder trace')
    # The historical CSV rounded IoU to four places. A populated rank proves
    # geometry at full precision; a borderline value alone is insufficient.
    has_box = True if rank is not None else (False if best_iou < .5 else None)
    if row.get('decoder_iou_ge50') in ('0', '1'):
        exact = row['decoder_iou_ge50'] == '1'
        if exact != (rank is not None):
            raise ValueError('Decoder rank and precise geometry flag disagree')
        has_box = exact
    return {'best_final_iou_csv': best_iou, 'iou_ge50': has_box, 'query_rank': rank,
            'best_gt_class_score': score, 'score_full_precision': precise}


def load_trace(model, directory, ck_sha, fingerprint, images, cats, raw_gt):
    stem = f'{model}_s42'
    receipt, table = directory / (stem + '.json'), directory / (stem + '_boxes.csv')
    info, sha = paired.load(receipt)
    run = info['run']
    if ((run['experiment'], run['seed'], run['weights'], run['checkpoint_sha256']) != (model, 42, 'best', ck_sha)
            or info['split'] != fingerprint or info['classes'] != list(common.CLASSES)
            or info['images'] != len(images) or info['summary']['queries'] != 300):
        raise ValueError(f'{model}: incompatible encoder trace')
    # ComparisonDataset retains the COCO file's original annotation order within each image.
    order = defaultdict(list)
    for g in raw_gt:
        order[g['image_id']].append(g)
    evidence = {}
    ambiguous = defaultdict(list)
    known_hits = Counter()
    with table.open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            iid, idx = int(row['image_id']), int(row['gt_index'])
            if not 0 <= idx < len(order[iid]):
                raise ValueError(f'{model}: unknown trace image/annotation index {(iid, idx)}')
            g = order[iid][idx]
            name = cats[g['category_id']]['name']
            side = math.sqrt(g['bbox'][2] * g['bbox'][3]) * 1280 / max(images[iid]['width'], images[iid]['height'])
            if (g['id'] in evidence or row['class'] != name
                    or not math.isclose(float(row['size_px']), side, rel_tol=3e-5, abs_tol=0.002)):
                raise ValueError(f'{model}: trace row differs from annotation {g["id"]}')
            val = float(row['max_init_iou'])
            if not 0 <= val <= 1:
                raise ValueError(f'{model}: invalid encoder IoU {val}')
            hit = val >= .5
            if val == .5 and row.get('encoder_iou_ge50') not in ('1', '0'):
                hit = None  # historical CSV has only four decimal places
                ambiguous[name].append(g['id'])
            elif row.get('encoder_iou_ge50') in ('1', '0'):
                hit = row['encoder_iou_ge50'] == '1'
                if val != .5 and hit != (val >= .5):
                    raise ValueError(f'{model}: inconsistent encoder IoU evidence')
            known_hits[name] += int(hit is True)
            evidence[g['id']] = {'max_init_iou_csv': val, 'encoder_iou_ge50': hit, 'raw_decoder': raw_decoder(row)}
    missing = len(raw_gt) - len(evidence)
    exact = info['summary'].get('encoder_box_coverage', {}).get('per_class', {})
    for name, group in (exact.items() if not missing else ()):
        unknown = ambiguous[name]
        needed = group['all']['hits']['0.5'] - known_hits[name]
        if not 0 <= needed <= len(unknown):
            raise ValueError(f'{model}: CSV and exact encoder coverage disagree for {name}')
        if needed in (0, len(unknown)):
            for aid in unknown:
                evidence[aid]['encoder_iou_ge50'] = bool(needed)
    return evidence, {'status': 'partial' if missing else 'available', 'missing_gt_rows': missing,
                      'receipt': {'path': str(receipt), 'sha256': sha},
                      'csv': record(table), 'rounded_ambiguous': sum(r['encoder_iou_ge50'] is None
                                                                     for r in evidence.values())}


def encoder_evidence(model, path, out, fill, ck_sha, fingerprint, images, cats, raw_gt):
    name = f'{model}_s42'
    files = [path / (name + suffix) for suffix in ('.json', '_boxes.csv')]
    source = 'existing'
    if not all(p.is_file() for p in files):
        if not fill:
            return {}, {'status': 'missing', 'expected': list(map(str, files)), 'checkpoint_sha256': ck_sha}
        source = 'recomputed'
        path = out / 'traces' / name
        if path.exists():
            raise FileExistsError(path)
        cmd = [sys.executable, str(common.HERE / 'query_trace.py'), '--run', str(common.run_dir(model, 42)),
               '--weights', 'best', '--device', 'cuda', '--output', str(path)]
        with (out / (name + '_trace.log')).open('w', encoding='utf-8') as f:
            subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT)
    ev, meta = load_trace(model, path, ck_sha, fingerprint, images, cats, raw_gt)
    meta['source'] = source
    if source == 'recomputed':
        meta['command'] = cmd
    return ev, meta


def miss_reason(trace, best_score, cutoff):
    if best_score is not None and paired.active(best_score, cutoff):
        return 'competition'  # a published same-class geometric match was assigned elsewhere
    raw = trace.get('raw_decoder') if trace else None
    if raw and raw['iou_ge50'] is True:
        if cutoff is None:
            return 'low_score'
        score = raw['best_gt_class_score']
        if raw['score_full_precision']:
            passes = score >= cutoff
        elif score - .00005 >= cutoff:
            passes = True
        elif score + .00005 < cutoff:
            passes = False
        else:
            return 'missing_evidence'
        return 'raw_eligible_not_published' if passes else 'low_score'
    if best_score is not None:
        return 'low_score'
    if not raw or raw['iou_ge50'] is None or trace['encoder_iou_ge50'] is None:
        return 'missing_evidence'
    return 'covered_class_or_location' if trace['encoder_iou_ge50'] else 'encoder_uncovered'


def class_rows(cid, name, folds, gt, predictions, traces):
    reference = MODELS[0]
    metrics, hits = {}, {}
    policies = {policy: {} for policy in POLICIES}
    for m in MODELS:
        pred = predictions[m]
        cuts = metrics[reference]['b0_cutoffs'] if m != reference else None
        op = pa.operating_point(cid, folds, gt, pred, cuts, baseline=m == reference)
        metrics[m] = op
        policies['own'][m] = {**op['primary'], 'duplicate_count_at_score_0.5': op['duplicate_count']}
        policies['frozen'][m] = {**op['held_out_pooled'], 'held_out': op['held_out']}
        hits[m] = {}
        for fold in folds:
            for iid in fold:
                hits[m].update(paired.classify(gt[cid, iid], pred[cid, iid], .5)[1])
    rows = []
    for fold_no, ids in enumerate(folds):
        for iid in ids:
            for g in gt[cid, iid]:
                if g.get('ignore') or g.get('iscrowd'):
                    continue
                aid = g['id']
                row = {'image_id': iid, 'category_id': cid, 'annotation_id': aid, 'class': name, 'fold': fold_no,
                       'bbox': g['bbox'], 'encoder': {}, 'decoder': {}, 'own': {}, 'frozen': {}}
                for m in MODELS:
                    match = hits[m].get(aid)
                    best = None
                    if name in FOCUS:
                        scores = (d['score'] for d in predictions[m][cid, iid] if paired.iou(d['bbox'], g['bbox']) >= .5)
                        best = max(scores, default=None)
                        trace = traces[m].get(aid)
                        row['encoder'][m] = ({k: trace[k] for k in ('max_init_iou_csv', 'encoder_iou_ge50')}
                                             if trace else None)
                        row['decoder'][m] = {'raw': trace.get('raw_decoder') if trace else None,
                                             'published_best_eligible_score': best, 'assigned': match}
                    for policy, cut in [('own', metrics[m]['primary']['cutoff']),
                                        ('frozen', metrics[reference]['b0_cutoffs'][fold_no])]:
                        hit = bool(match and paired.active(match['score'], cut))
                        state = {'hit': hit, 'cutoff': cut}
                        if name in FOCUS and not hit:
                            state['cause'] = miss_reason(traces[m].get(aid), best, cut)
                        row[policy][m] = state
                rows.append(row)
    return policies, rows


def lost_gained(rows, table, policy):
    patterns = Counter(''.join(str(int(row[policy][m]['hit'])) for m in MODELS) for row in rows)
    by_model = {}
    for index, m in enumerate(MODELS[1:], 1):
        totals = Counter()
        for key, n in patterns.items():
            label = {('1', '1'): 'retained', ('1', '0'): 'lost', ('0', '1'): 'gained', ('0', '0'): 'both_missed'}
            totals[label[key[0], key[index]]] += n
        if (totals['retained'] + totals['lost'] != table[MODELS[0]]['tp']
                or totals['retained'] + totals['gained'] != table[m]['tp']
                or sum(totals.values()) != table[m]['evaluable_gt']):
            raise ValueError(f'{policy}: paired TP/GT conservation failed for {m}')
        by_model[m] = {k: totals[k] for k in ('retained', 'lost', 'gained', 'both_missed')}
    return {'gt': len(rows), 'models': by_model, 'patterns_original_B0_G2': dict(sorted(patterns.items())),
            'shared_lost': patterns['100'], 'B0_only_lost': patterns['101'], 'G2_only_lost': patterns['110'],
            'shared_gained': patterns['011'], 'B0_only_gained': patterns['010'], 'G2_only_gained': patterns['001']}


def training_gate(rows):
    by_class = {}
    num = den = 0
    for name in FOCUS:
        loss = [set(), set()]
        for r in rows:
            states = r['frozen']
            if r['class'] == name and states[MODELS[0]]['hit']:
                key = (r['image_id'], r['category_id'], r['annotation_id'])
                for i, m in enumerate(MODELS[1:]):
                    if not states[m]['hit']:
                        loss[i].add(key)
        both = len(loss[0] & loss[1])
        either = len(loss[0] | loss[1])
        num += both
        den += either
        by_class[name] = {'both_lost': both, 'either_lost': either, 'B0_lost_ids': sorted(loss[0]),
                          'G2_lost_ids': sorted(loss[1])}
    return {'pass': all(c['both_lost'] > 0 for c in by_class.values()) and num >= 5 and num * 2 >= den,
            'counts_by_class': by_class, 'intersection': num, 'union': den, 'jaccard': num / den if den else None,
            'policy': 'frozen_original_twofold'}


def representative_cases(rows, images, out):
    from PIL import Image, ImageDraw
    samples = {}
    for r in sorted(rows, key=lambda r: (r['image_id'], r['category_id'], r['annotation_id'])):
        states = r['frozen']
        for model in MODELS[1:]:
            if states[model]['hit'] != states[MODELS[0]]['hit']:
                cause = states[model].get('cause', 'regained')
                samples.setdefault((r['class'], model, cause), r)
    folder = out / 'cases'
    folder.mkdir()
    result = []
    for (name, model, reason), r in sorted(samples.items()):
        iid, aid = r['image_id'], r['annotation_id']
        image = images[iid]
        path = common.DATA_ROOT / 'images/val' / image['file_name']
        x, y, w, h = r['bbox']
        with Image.open(path) as im:
            if im.size != (image['width'], image['height']):
                raise ValueError(f'{iid}: source image dimensions differ')
            pad = max(24, .25 * max(w, h))
            left, top = max(0, math.floor(x-pad)), max(0, math.floor(y-pad))
            crop = im.crop((left, top, min(im.width, math.ceil(x+w+pad)),
                            min(im.height, math.ceil(y+h+pad)))).convert('RGB')
            draw = ImageDraw.Draw(crop)
            draw.rectangle((x-left, y-top, x+w-left, y+h-top), outline='lime', width=3)
            crop.thumbnail((480, 480))
            dest = folder / f'{model}_{iid}_{aid}.jpg'
            crop.save(dest, quality=85)
        result.append({'model': model, 'class': name, 'reason': reason, 'image_id': iid, 'category_id': r['category_id'],
                       'annotation_id': aid, 'source_file': image['file_name'], 'crop': dest.relative_to(out).as_posix(),
                       'sha256': common.sha256(dest)})
    return result


def run(args):
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    ann = common.annotation_path('val')
    images, cats, gt, ann_sha = paired.read_gt(ann)
    raw_gt = json.loads(ann.read_bytes())['annotations']
    fingerprint = common.verify_split()
    manifest, split_sha = paired.load(common.SPLIT_MANIFEST)
    best, archive_sha = paired.load(args.pa18_archive / 'native/best.json')
    commands, commands_sha = paired.load(args.pa18_archive / 'checks/commands.json')
    original, original_sha = paired.load(ORIGINAL_GATE)
    folds = historical_folds(best, manifest, images, ann_sha, split_sha)
    if len(images) != 349 or [cats[c]['name'] for c in sorted(cats)] != list(common.CLASSES):
        raise ValueError('Expected the #156 frozen 349 images and six class IDs')
    if (original['status'] != 'passed' or original['split_fingerprint'] != fingerprint
            or original['bindings']['annotations']['sha256'] != ann_sha):
        raise ValueError('Validation differs from #151 original KDG18')
    from pycocotools.coco import COCO
    gt_coco = COCO(str(ann))
    paths = default_traces(commands)
    preds, bindings, traces = {}, {}, {}
    for model in MODELS:
        if model == MODELS[0]:
            expected = tuple(original['bindings'][k]['sha256'] for k in
                             ('checkpoint', 'reference_predictions', 'reference_metrics'))
        else:
            ref = best['arms'][model]
            expected = (ref['checkpoint_sha256'], ref['predictions']['file_sha256'], ref['metrics_sha256'])
        preds[model], bindings[model] = bind_model(model, images, cats, gt_coco, ann_sha, fingerprint, expected)
    out.mkdir(parents=True, exist_ok=False)
    for model in MODELS:
        path = getattr(args, 'trace_' + model.split('-')[-1].lower()) or paths[model]
        traces[model], bindings[model]['trace'] = encoder_evidence(
            model, path, out, args.fill_missing_traces, bindings[model]['checkpoint']['sha256'],
            fingerprint, images, cats, raw_gt)

    tables = {p: {} for p in POLICIES}
    gains = {p: {} for p in POLICIES}
    rows = []
    for cid, cat in cats.items():
        name = cat['name']
        metrics, class_data = class_rows(cid, name, folds, gt, preds, traces)
        for m in MODELS[1:]:
            old = best['arms'][m]['classes'][name]['primary']
            if metrics['own'][m]['cutoff'] != old['cutoff'] or any(metrics['own'][m][k] != old[k]
                    for k in ('tp', 'fp', 'fn', 'evaluable_gt', 'ignored_detections')):
                raise ValueError(f'{m}/{name}: #156 primary TP/FP/FN or cutoff differs')
        for p in POLICIES:
            tables[p][name] = metrics[p]
            gains[p][name] = lost_gained(class_data, metrics[p], p)
        if name in FOCUS:
            rows += class_data
    causes = {}
    for p in POLICIES:
        causes[p] = {}
        for name in FOCUS:
            causes[p][name] = {}
            for m in MODELS:
                missed = [r for r in rows if r['class'] == name and not r[p][m]['hit']]
                totals = Counter(r[p][m]['cause'] for r in missed)
                if sum(totals.values()) != tables[p][name][m]['fn']:
                    raise ValueError('Incomplete miss attribution')
                causes[p][name][m] = {'all_misses': {k: totals[k] for k in CAUSES}}
                if m != MODELS[0]:
                    lost = Counter(r[p][m]['cause'] for r in missed if r[p][MODELS[0]]['hit'])
                    if sum(lost.values()) != gains[p][name]['models'][m]['lost']:
                        raise ValueError('Incomplete attribution of losses from the original')
                    causes[p][name][m]['newly_lost'] = {k: lost[k] for k in CAUSES}

    for p in POLICIES:
        common.save_json(out / f'{p}_operating_points.json', tables[p])
    common.save_json(out / 'transitions.json', gains)
    common.save_json(out / 'loss_causes.json', causes)
    with (out / 'targets.jsonl').open('x', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n')
    common.save_json(out / 'cases.json', representative_cases(rows, images, out))
    common.save_json(out / 'image_index.json', [
        {'image_id': iid, 'file': images[iid]['file_name'], 'held_fold': i,
         'focus_gt_ids': [r['annotation_id'] for r in rows if r['image_id'] == iid]} for i, fold in enumerate(folds)
        for iid in fold])
    gate = training_gate(rows)
    summary = {'gate_d': gate, 'annotations_sha256': ann_sha, 'split_fingerprint': fingerprint,
               'split_manifest_sha256': split_sha, 'folds': folds, 'models': bindings,
               'archives': {'pa18_best': {'path': str(args.pa18_archive / 'native/best.json'), 'sha256': archive_sha},
                            'pa18_commands_sha256': commands_sha, 'original_gate_sha256': original_sha},
               'files_sha256': {p.name: common.sha256(p) for p in sorted(out.iterdir()) if p.is_file()},
               'cause_scope': 'Compare the GT-class decoder score before final ranking with published same-class boxes after the score floor and top-300. raw_eligible_not_published means the trace has an above-cutoff geometric match while the published set has none at cutoff; it does not isolate top-K, clipping, or forward-pass drift. Encoder coverage is descriptive. Rounded boundaries without exact evidence are unknown.'}
    common.save_json(out / 'summary.json', summary)
    print('KDG158_ATTRIBUTION_DONE', out / 'summary.json', 'D_B0_TRIGGER', gate['pass'], flush=True)
    return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True, help='New output directory')
    p.add_argument('--pa18-archive', type=Path, default=SOURCE)
    for key in ('kdg18', 'b0', 'g2'):
        p.add_argument('--trace-' + key, type=Path, help='Directory containing query_trace receipt and boxes.csv')
    p.add_argument('--fill-missing-traces', action='store_true', help='Forward each missing best EMA once on all images')
    return p.parse_args(argv)


if __name__ == '__main__':
    run(parse_args())
