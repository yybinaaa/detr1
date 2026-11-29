#!/usr/bin/env python
"""Freeze the train/val split and check that YOLO and COCO describe the same data (doc 3.1, checklist 1-2).

    python freeze_split.py            # writes common.SPLIT_MANIFEST (split/split_manifest.json for the weld data)
    python freeze_split.py --check    # compare the current data against the committed manifest

Checks, each reported in the manifest:
  * the COCO json and the YOLO data.yaml/images list the same files for train and val;
  * COCO category_id i has the same name as YOLO class i;
  * every image's YOLO label rows equal its COCO boxes (class and normalised xywh, tolerance 1e-4);
  * the decoded image size equals the COCO width/height, and no image carries an EXIF rotation
    (OpenCV, used by Ultralytics, applies EXIF rotation; PIL, used by the DETR loaders, does not);
  * no image file appears in both train and val (byte SHA256).
Also stores per-image SHA256, per-class box counts and the quick fingerprint every run verifies.
"""
import argparse
import collections
import datetime
import json
import sys
from pathlib import Path

import yaml
from PIL import Image

import common

EXIF_ORIENTATION = 0x0112
TOLERANCE = 1e-4


def yolo_split_dir(data, split):
    root = Path(data.get('path', common.DATA_ROOT))
    entry = data[split]
    path = Path(entry) if Path(entry).is_absolute() else root / entry
    if path.suffix == '.txt':
        raise SystemExit(f'{split}: list files are not supported, expected an images directory ({path})')
    return path


def label_path(image_path):
    parts = list(image_path.parts)
    i = len(parts) - 1 - parts[::-1].index('images')
    parts[i] = 'labels'
    return Path(*parts).with_suffix('.txt')


def compare_labels(coco_boxes, yolo_rows):
    if len(coco_boxes) != len(yolo_rows):
        return f'{len(coco_boxes)} COCO boxes vs {len(yolo_rows)} YOLO rows'
    # Tiny x-coordinate roundoff can reorder boxes with the same x and different
    # y. Find a one-to-one tolerance match instead of zipping lexicographic sorts.
    candidates = [[j for j, row in enumerate(yolo_rows)
                   if box[0] == row[0] and all(abs(u-v) <= TOLERANCE for u, v in zip(box[1:], row[1:]))]
                  for box in coco_boxes]
    owner = {}

    def augment(start):
        queue = collections.deque([start])
        parents = {start: None}
        seen_rows = set()
        while queue:
            left = queue.popleft()
            for right in candidates[left]:
                if right in seen_rows:
                    continue
                seen_rows.add(right)
                if right not in owner:
                    while True:
                        owner[right] = left
                        if parents[left] is None:
                            return True
                        left, right = parents[left]
                other = owner[right]
                if other not in parents:
                    parents[other] = (left, right)
                    queue.append(other)
        return False

    for i in sorted(range(len(coco_boxes)), key=lambda n: len(candidates[n])):
        if not augment(i):
            return f'COCO box has no unique YOLO match within tolerance {TOLERANCE}: {coco_boxes[i]}'
    return None


def inspect_split(split, data, hash_images):
    coco = json.loads(common.annotation_path(split).read_text())
    cats = sorted(coco['categories'], key=lambda c: c['id'])
    images_dir = yolo_split_dir(data, split)
    yolo_files = sorted(p.relative_to(images_dir).as_posix() for p in images_dir.rglob('*') if p.is_file())
    coco_files = sorted(im['file_name'] for im in coco['images'])
    anns = collections.defaultdict(list)
    for ann in coco['annotations']:
        anns[ann['image_id']].append(ann)
    problems = collections.defaultdict(list)
    if yolo_files != coco_files:
        only_coco = sorted(set(coco_files) - set(yolo_files))
        only_yolo = sorted(set(yolo_files) - set(coco_files))
        problems['file_list'].append({'only_in_coco': only_coco[:20], 'only_in_yolo': only_yolo[:20],
                                      'counts': [len(only_coco), len(only_yolo)]})
    per_class = collections.Counter()
    aspect = collections.defaultdict(list)
    orientation_counts = collections.Counter()
    images = []
    for im in sorted(coco['images'], key=lambda x: x['id']):
        path = images_dir / im['file_name']
        record = {'id': im['id'], 'file_name': im['file_name'], 'width': im['width'], 'height': im['height']}
        boxes = []
        for ann in anns.get(im['id'], []):
            x, y, w, h = ann['bbox']
            per_class[ann['category_id']] += 1
            if h > 0:
                aspect[ann['category_id']].append(w / h)
            boxes.append((ann['category_id'], (x + w / 2) / im['width'], (y + h / 2) / im['height'],
                          w / im['width'], h / im['height']))
        record['boxes'] = len(boxes)
        if not path.exists():
            problems['missing_image'].append(im['file_name'])
            images.append(record)
            continue
        with Image.open(path) as handle:
            size = handle.size
            orientation = handle.getexif().get(EXIF_ORIENTATION, 1)
        if size != (im['width'], im['height']):
            problems['size_mismatch'].append({'file': im['file_name'], 'decoded': size,
                                              'coco': (im['width'], im['height'])})
        orientation_counts[str(orientation)] += 1
        # The existing JPEGs use 0 for an unspecified orientation. PIL and the
        # server's OpenCV both decode these without any pixel transformation.
        if orientation not in (0, 1, None):
            problems['exif_rotation'].append({'file': im['file_name'], 'orientation': orientation})
        lp = label_path(path)
        rows = []
        if lp.exists():
            for line in lp.read_text().splitlines():
                if line.strip():
                    v = line.split()
                    rows.append((int(v[0]), *[float(t) for t in v[1:5]]))
        issue = compare_labels(boxes, rows)
        if issue:
            problems['label_mismatch'].append({'file': im['file_name'], 'issue': issue})
        if hash_images:
            record['sha256'] = common.sha256(path)
        images.append(record)
    names = [c['name'] for c in cats]
    stats = {'images': len(images), 'boxes': sum(per_class.values()),
             'boxes_per_class': {c['name']: per_class[c['id']] for c in cats},
             'median_box_aspect_w_over_h': {c['name']: (sorted(aspect[c['id']])[len(aspect[c['id']]) // 2] if aspect[c['id']] else None) for c in cats},
             'images_without_boxes': sum(1 for r in images if r['boxes'] == 0)}
    stats['exif_orientation_counts'] = dict(orientation_counts)
    return {'categories': [{'id': c['id'], 'name': c['name']} for c in cats], 'images_dir': str(images_dir),
            'annotation_sha256': common.sha256(common.annotation_path(split)), 'stats': stats,
            'problems': {k: v for k, v in problems.items()}, 'images': images}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--output', default=str(common.SPLIT_MANIFEST))
    p.add_argument('--no-image-hash', action='store_true', help='skip per-image SHA256 (faster, weaker manifest)')
    p.add_argument('--check', action='store_true', help='only compare against the existing manifest')
    a = p.parse_args()
    if a.check:
        print(json.dumps(common.verify_split(), indent=2))
        print('SPLIT_OK')
        return
    data = yaml.safe_load((common.DATA_ROOT / 'data.yaml').read_text())
    names = data['names']
    names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    splits = {s: inspect_split(s, data, not a.no_image_hash) for s in common.SPLITS}
    problems = {}
    for split, info in splits.items():
        coco_names = [c['name'] for c in info['categories']]
        if [c['id'] for c in info['categories']] != list(range(len(coco_names))) or coco_names != names:
            info['problems']['category_mapping'] = {'coco': info['categories'], 'yolo': names}
        if coco_names != common.CLASSES:
            info['problems']['unexpected_classes'] = coco_names
        problems.update({f'{split}.{k}': len(v) if isinstance(v, list) else v for k, v in info['problems'].items()})
    if not a.no_image_hash:
        # no image may appear in two splits (train/val, and test for the public datasets)
        hashes = {s: {r['sha256'] for r in info['images'] if 'sha256' in r} for s, info in splits.items()}
        for i, first in enumerate(common.SPLITS):
            for second in common.SPLITS[i + 1:]:
                shared = [r['file_name'] for r in splits[second]['images'] if r.get('sha256') in hashes[first]]
                if shared:
                    problems[f'{second}_images_identical_to_{first}'] = len(shared)
                    splits[second]['problems'][f'identical_to_{first}'] = shared
    manifest = {
        'created_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'data_root': str(common.DATA_ROOT), 'yolo_names': names,
        'fingerprint': common.quick_fingerprint(), 'problem_counts': problems,
        'splits': splits,
    }
    common.save_json(a.output, manifest)
    for split, info in splits.items():
        print(split, json.dumps(info['stats'], ensure_ascii=False))
    if problems:
        print('SPLIT_PROBLEMS', json.dumps(problems, ensure_ascii=False))
        print(f'Manifest written to {a.output}, but fix the problems above before formal runs.')
        sys.exit(1)
    print('SPLIT_FROZEN', a.output)


if __name__ == '__main__':
    main()
