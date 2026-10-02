#!/usr/bin/env python
"""Fixed INT8 calibration list from the TRAINING split, stratified by class (doc 7.2).

    python quant/make_calib_list.py            # writes quant/calib_images.txt (commit it)

Classes are visited from rarest to most frequent; each takes up to N/6 not-yet-chosen images that
contain it, so undercut and weld are always covered. The rest is filled at random. Seed 0.
"""
import argparse
import collections
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--count', type=int, default=common.matrix()['quant']['calibration_images'])
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--output', default=str(common.repo_path(common.matrix()['quant']['calibration_list'])))
    a = p.parse_args()
    common.verify_split()
    coco = json.loads(common.annotation_path('train').read_text())
    names = {c['id']: c['name'] for c in coco['categories']}
    files = {im['id']: im['file_name'] for im in coco['images']}
    by_class = collections.defaultdict(set)
    for ann in coco['annotations']:
        by_class[ann['category_id']].add(ann['image_id'])
    rng = random.Random(a.seed)
    count = min(a.count, len(files))
    quota = count // len(names)
    chosen = []
    for cat in sorted(names, key=lambda c: len(by_class[c])):
        pool = sorted(by_class[cat] - set(chosen))
        chosen += rng.sample(pool, min(quota, len(pool)))
    rest = sorted(set(files) - set(chosen))
    chosen += rng.sample(rest, count - len(chosen))
    coverage = {names[c]: len(by_class[c] & set(chosen)) for c in sorted(names)}
    lines = [f'# INT8 calibration images: {count} from train, stratified by class, seed {a.seed}',
             f'# images containing each class: {json.dumps(coverage, ensure_ascii=False)}',
             f'# instances_train.json sha256: {common.sha256(common.annotation_path("train"))}']
    lines += sorted(files[i] for i in chosen)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text('\n'.join(lines) + '\n')
    print('CALIBRATION_LIST', a.output, count, json.dumps(coverage, ensure_ascii=False))


if __name__ == '__main__':
    main()
