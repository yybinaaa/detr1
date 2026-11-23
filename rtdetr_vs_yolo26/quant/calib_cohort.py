"""Generate matched-size PTQ cohorts from the frozen training split (#151 control).

The original list is preserved byte for byte. The alternative reserves up to half
of its slots for focus defects, weld-only images and unannotated background. It
prefers small defects and fills scarce small strata with the same class at any size.
Remaining slots are sampled across the six classes, then the rest of train.
All selections are image-level; multiple boxes or labels never duplicate an image.
"""
import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402


ISSUE151_LIST_SHA256 = '815b333621611519a157d5ac4e6ec47c00c5c561a878b42247fd52cea0183f39'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def list_lines(data):
    return [line.strip() for line in data.decode('utf-8-sig').splitlines()
            if line.strip() and not line.lstrip().startswith('#')]


def valid_hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def frozen_pool(manifest, train_sha, coco, excluded):
    """Match ID/name identities and train annotation bytes against the server manifest."""
    if manifest['problem_counts'] or manifest['fingerprint']['instances_train.json'] != train_sha:
        raise ValueError('Training COCO differs from the frozen split or split has unresolved problems')
    train = manifest['splits']['train']
    if train['annotation_sha256'] != train_sha:
        raise ValueError('Inconsistent training annotation fingerprint')
    names = {}
    hashes = {}
    for row in train['images']:
        name, sha = row['file_name'], row.get('sha256')
        path = PurePosixPath(name)
        if (not name or name != path.as_posix() or name in ('.', '..') or path.is_absolute()
                or '..' in path.parts or '\\' in name or PureWindowsPath(name).drive
                or name.startswith('#') or name != name.strip() or '\n' in name or '\r' in name):
            raise ValueError(f'Invalid relative train filename: {name!r}')
        if row['id'] in names or name in hashes:
            raise ValueError(f'Duplicate frozen train ID/name: {name}')
        if not valid_hash(sha):
            raise ValueError(f'Missing frozen train image SHA256: {name}. Supply a split manifest with per-image hashes')
        names[row['id']] = name
        hashes[name] = sha
    if (len(coco['images']) != len(names)
            or {(i['id'], i['file_name']) for i in coco['images']} != set(names.items())):
        raise ValueError('COCO image IDs/names differ from the frozen training records')
    blocked = set(excluded)
    for split in sorted({'val'} | (set(manifest['splits']) - {'train'})):
        for image in manifest['splits'][split]['images']:
            sha = image.get('sha256')
            if not valid_hash(sha):
                raise ValueError(f'Missing SHA256 in frozen {split} split')
            blocked.add(sha)
    if blocked.intersection(hashes.values()):
        raise ValueError('Image content overlaps between training and a held-out split')
    return names, hashes


def image_strata(coco, names, focus):
    classes = {c['id']: c['name'] for c in coco['categories']}
    if set(classes.values()) != set(common.CLASSES) or len(classes) != len(common.CLASSES):
        raise ValueError('Expected the frozen six weld classes')
    if not focus or len(set(focus)) != len(focus) or set(focus) - (set(common.CLASSES) - {'weld'}):
        raise ValueError('Focus classes must be distinct defect class names')
    labels = {image: set() for image in names}
    annotated = set()
    small = {name: set() for name in focus}
    sizes = {row['id']: max(row['width'], row['height']) for row in coco['images']}
    for ann in coco['annotations']:
        image = ann['image_id']
        annotated.add(image)
        if ann.get('iscrowd') or ann.get('ignore'):
            continue
        cls = classes[ann['category_id']]
        labels[image].add(cls)
        if cls in small:
            _, _, width, height = ann['bbox']
            area = width * height  # unified_eval.rescaled recomputes area from the bbox
            if not math.isfinite(area) or min(width, height, sizes[image]) <= 0:
                raise ValueError(f'Invalid annotation area or image size: {image}')
            if math.sqrt(area) * common.INPUT_SIZE / sizes[image] < 32:
                small[cls].add(names[image])
    by_class = {cls: {names[i] for i, image_labels in labels.items() if cls in image_labels}
                for cls in common.CLASSES}
    strata = {f'small:{cls}': small[cls] for cls in focus}
    strata['weld_only'] = {names[i] for i, image_labels in labels.items() if image_labels == {'weld'}}
    strata['empty_background'] = {names[i] for i in set(names) - annotated}
    return by_class, strata


def select(pool, by_class, strata, n, seed):
    rng = random.Random(seed)
    chosen = set()
    # Crediting multi-label images towards every applicable quota prevents using
    # extra slots for overlaps. Visit rare strata first to cover scarce examples.
    target = n // (2 * len(strata))
    for key in sorted(strata, key=lambda key: (len(strata[key]), key)):
        group = strata[key]
        candidates = sorted(group - chosen)
        need = min(n - len(chosen), max(0, target - len(chosen & group)))
        chosen.update(rng.sample(candidates, min(need, len(candidates))))
        if key.startswith('small:') and len(group) < target:
            # #151's data has a single small spatter box. Cover the class at
            # its available sizes instead of handing every unused slot to fill.
            full_class = by_class[key.removeprefix('small:')]
            shortfall = max(0, target - len(full_class & chosen))
            candidates = sorted(full_class - chosen)
            chosen.update(rng.sample(candidates, min(shortfall, len(candidates))))
    # Distribute remaining slots as in the original rare-class-first recipe.
    quota = (n - len(chosen)) // len(by_class)
    for cls in sorted(by_class, key=lambda cls: (len(by_class[cls]), cls)):
        candidates = sorted(by_class[cls] - chosen)
        chosen.update(rng.sample(candidates, min(quota, len(candidates))))
    chosen.update(rng.sample(sorted(pool - chosen), n - len(chosen)))
    return sorted(chosen), target


def generate(train_path, split_path, list_path, build_path, out, seed, focus, holdout_sha256=None,
             expected_control_sha=None):
    train_bytes, split_bytes = train_path.read_bytes(), split_path.read_bytes()
    list_bytes, build_bytes = list_path.read_bytes(), build_path.read_bytes()
    coco, manifest, build = map(json.loads, (train_bytes, split_bytes, build_bytes))
    original = list_lines(list_bytes)
    if expected_control_sha is not None and digest(list_bytes) != expected_control_sha:
        raise ValueError('Original calibration list SHA256 differs from the pinned #151 control')
    if expected_control_sha is not None and build.get('split_fingerprint') != manifest['fingerprint']:
        raise ValueError('The split fingerprint must match the original #151 build receipt')
    if (not original or build.get('precision') != 'int8' or build.get('calibration_images') != len(original)
            or build.get('calibration_list_sha256') != digest(list_bytes)):
        raise ValueError('Calibration list SHA256/count must match the baseline INT8 build receipt')
    external = holdout_sha256.read_bytes() if holdout_sha256 is not None else b''
    excluded = set(list_lines(external))
    if (holdout_sha256 is not None and not excluded) or any(not valid_hash(h) for h in excluded):
        raise ValueError('Held-out digest file requires one lowercase SHA256 per line')
    names, train_hashes = frozen_pool(manifest, digest(train_bytes), coco, excluded)
    pool = set(names.values())
    if len(set(original)) != len(original) or set(original) - pool:
        raise ValueError('Original list must contain distinct filenames from frozen train')
    by_class, strata = image_strata(coco, names, focus)
    stratified, target = select(pool, by_class, strata, len(original), seed)
    stratified_bytes = ('\n'.join(stratified) + '\n').encode('utf-8')

    def coverage(items):
        return {key: len(set(items) & group) for key, group in {**by_class, **strata}.items()}

    report = {
        'count_per_arm': len(original), 'seed': seed, 'focus_classes': list(focus),
        'strata_definition': 'sqrt(bbox width * height) * 1280 / max(image width,height) < 32; nonignored GT',
        'priority_target_images_per_stratum': target,
        'scarce_small_strata': {key: len(group) for key, group in strata.items()
                                if key.startswith('small:') and len(group) < target},
        'overlap_images': len(set(original) & set(stratified)),
        'unique_image_sha256_counts': {key: len({train_hashes[name] for name in items})
                                       for key, items in [('train', pool), ('original', original),
                                                          ('stratified', stratified)]},
        'coverage_images': {key: coverage(items) for key, items in
                            [('train', pool), ('original', original), ('stratified', stratified)]},
        'sha256': {'train_annotations': digest(train_bytes), 'split_manifest': digest(split_bytes),
                   'baseline_build': digest(build_bytes), 'baseline_list': digest(list_bytes),
                   'original.txt': digest(list_bytes), 'stratified.txt': digest(stratified_bytes),
                   'external_holdout_file': digest(external) if holdout_sha256 is not None else None},
        'held_out_splits_checked': sorted(set(manifest['splits']) - {'train'}),
        'external_holdout_hash_count': len(excluded),
    }
    out.mkdir(parents=True, exist_ok=False)
    (out / 'original.txt').write_bytes(list_bytes)
    (out / 'stratified.txt').write_bytes(stratified_bytes)
    common.save_json(out / 'manifest.json', report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-annotations', type=Path, default=common.annotation_path('train'))
    p.add_argument('--split-manifest', type=Path,
                   default=common.ROOT / 'rtdetr_vs_yolo26/split/split_manifest.json',
                   help='Frozen split manifest with per-image SHA256 for train and val')
    p.add_argument('--baseline-list', type=Path, required=True, help='Original #151 500-image list, SHA256 pinned')
    p.add_argument('--baseline-build', type=Path,
                   default=common.REPO / 'results/runs/rtdetr_vs_yolo26/KDG18_s42/quant/int8_build.json')
    p.add_argument('--holdout-sha256', type=Path,
                   help='Optional: external sealed-test image hashes, one SHA256 per line; no test labels needed')
    p.add_argument('--focus-classes', nargs='+', default=['porosity', 'slag', 'spatter'])
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--output', type=Path, required=True, help='New directory; never overwrite')
    a = p.parse_args()
    result = generate(a.train_annotations, a.split_manifest, a.baseline_list, a.baseline_build,
                      a.output, a.seed, a.focus_classes, a.holdout_sha256, expected_control_sha=ISSUE151_LIST_SHA256)
    print('CALIB_COHORT_DONE', result['count_per_arm'], a.output)


if __name__ == '__main__':
    main()
