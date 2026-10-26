#!/usr/bin/env python
"""How consistent are the labels? Duplicate-image agreement, box granularity, degenerate boxes (CPU only, no model).

Duplicate images. Every train and val image gets a SHA256 of its bytes and a difference hash
(--hash-size x --hash-size bits) of a grey thumbnail. Pairs with identical bytes are exact duplicates;
pairs within --near-dhash bits of each other are near duplicates (same scene, re-encoded or re-exposed).
The bit-distance histogram is reported so the threshold can be checked for a gap. Each pair whose
images have the same aspect ratio has its two label sets compared per class: greedy one-to-one matching
by IoU (>= 0.5 and >= 0.75), counting matched boxes, boxes only in A, boxes only in B, and
F1 = 2 matched / (|A| + |B|). Byte-identical label sets are counted apart, since a copied label file
says nothing about agreement. Within-train pairs show whether the same image was labelled the same
way twice; train/val pairs are also leakage the exact-duplicate filter missed.

Granularity, per split and class, over pairs of same-class boxes in one image (sizes are sqrt(area)
after rescaling to a 1280 long side, as in error_breakdown.py):
  double     IoU >= 0.7: the same object boxed twice
  nested     the smaller box lies >= 90 % inside the larger, which is >= 2x its area
  partial    0.3 <= IoU < 0.7 and not nested: one object split into overlapping boxes, or a loose box
  container  a box covering >= 2 other same-class boxes (>= 90 % each): a group box over a cluster
  large      sqrt(area) >= --large-ratio x the class median: a region box where single boxes are usual
Degenerate boxes: zero or negative size, outside the image, or under 2 px on a side in original pixels.

Tiles for human review (yellow = A's boxes, cyan = B's boxes, red = the box in question):
  dup_disagreements.png  crops around boxes one copy of a duplicate pair has and the other lacks,
                         A's image and labels on the left, B's on the right
  nested.png, container.png, large.png   crops around flagged training boxes, other same-class boxes in cyan

  python label_audit.py --output <dir>
"""
import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import common
from compare_cases import font, iou

MATCH_IOUS = (0.5, 0.75)
DOUBLE_IOU = 0.7
PARTIAL_IOU = 0.3
INSIDE = 0.9
NEST_AREA = 2.0
MIN_SIDE = 2.0
TILE = 192
YELLOW, CYAN, RED = (255, 210, 0), (0, 200, 255), (240, 30, 30)
FLAGS = ('double', 'nested', 'partial', 'container', 'large')


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 22), b''):
            digest.update(block)
    return digest.hexdigest()


def dhash(image, size=16):
    """Row-wise difference hash of a PIL image as a flat bool array of size*size bits."""
    grey = np.asarray(image.convert('L').resize((size + 1, size)), dtype=np.int16)
    return (grey[:, 1:] > grey[:, :-1]).ravel()


def image_hash(path, size):
    from PIL import Image
    with Image.open(path) as im:
        im.draft('L', (max(im.width // 8, 64), max(im.height // 8, 64)))  # JPEG decodes at 1/8 scale
        return dhash(im, size)


def near_pairs(hashes, max_dist, hist_max=32):
    """(i, j, distance) for i < j within max_dist bits, plus the histogram of all pair distances up to hist_max."""
    bits = np.asarray(hashes, dtype=bool)
    pairs, hist = [], Counter()
    for i in range(len(bits) - 1):
        dist = (bits[i + 1:] != bits[i]).sum(1)
        for d, n in zip(*np.unique(dist[dist <= hist_max], return_counts=True)):
            hist[int(d)] += int(n)
        for j in np.nonzero(dist <= max_dist)[0]:
            pairs.append((i, i + 1 + int(j), int(dist[j])))
    return pairs, hist


def scaled(anns, sx, sy):
    return [{**a, 'bbox': [a['bbox'][0] * sx, a['bbox'][1] * sy, a['bbox'][2] * sx, a['bbox'][3] * sy]} for a in anns]


def agree(boxes_a, boxes_b, thr):
    """Greedy one-to-one same-class matching by descending IoU. Returns ({cls: [matched, only_a, only_b]},
    unmatched A boxes, unmatched B boxes, IoUs of matched pairs)."""
    candidates = sorted(((iou(a['bbox'], b['bbox']), i, j) for i, a in enumerate(boxes_a)
                         for j, b in enumerate(boxes_b) if a['category_id'] == b['category_id']), reverse=True)
    used_a, used_b, ious = set(), set(), []
    for v, i, j in candidates:
        if v < thr:
            break
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            ious.append(v)
    counts = defaultdict(lambda: [0, 0, 0])
    for i, a in enumerate(boxes_a):
        counts[a['category_id']][0 if i in used_a else 1] += 1
    for j, b in enumerate(boxes_b):
        if j not in used_b:
            counts[b['category_id']][2] += 1
    return (dict(counts), [a for i, a in enumerate(boxes_a) if i not in used_a],
            [b for j, b in enumerate(boxes_b) if j not in used_b], ious)


def label_key(anns):
    return sorted((a['category_id'], *(round(v, 1) for v in a['bbox'])) for a in anns)


def inside(small, big):
    """Share of `small` inside `big`."""
    a, b = small['bbox'], big['bbox']
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return w * h / (a[2] * a[3]) if w > 0 and h > 0 and a[2] * a[3] > 0 else 0.0


def relations(anns):
    """Granularity flags of same-class box pairs in one image: [(flag, box index, other index)].
    For nested/container the first index is the larger box."""
    area = [max(a['bbox'][2] * a['bbox'][3], 0.0) for a in anns]
    found, covers = [], defaultdict(list)
    for i in range(len(anns)):
        for j in range(i + 1, len(anns)):
            if anns[i]['category_id'] != anns[j]['category_id'] or not area[i] or not area[j]:
                continue
            big, small = (i, j) if area[i] >= area[j] else (j, i)
            share, v = inside(anns[small], anns[big]), iou(anns[i]['bbox'], anns[j]['bbox'])
            if share >= INSIDE:
                covers[big].append(small)
            if v >= DOUBLE_IOU:
                found.append(('double', i, j))
            elif share >= INSIDE and area[big] >= NEST_AREA * area[small]:
                found.append(('nested', big, small))
            elif v >= PARTIAL_IOU:
                found.append(('partial', i, j))
    found += [('container', big, smalls[0]) for big, smalls in covers.items() if len(smalls) >= 2]
    return found


def degenerate(ann, image):
    x, y, w, h = ann['bbox']
    if w <= 0 or h <= 0:
        return 'empty'
    if x < -1 or y < -1 or x + w > image['width'] + 1 or y + h > image['height'] + 1:
        return 'outside'
    if min(w, h) < MIN_SIDE:
        return 'thin'
    return None


def size_1280(box, image):
    return math.sqrt(max(box[2] * box[3], 0.0)) * 1280 / max(image['width'], image['height'])


def load(path):
    data = json.loads(Path(path).read_text())
    by_image = {im['id']: [] for im in data['images']}
    for ann in data['annotations']:
        if not ann.get('iscrowd', 0):
            by_image[ann['image_id']].append(ann)
    return data, by_image


def granularity(images, by_image, cat_names, large_ratio):
    """Per class: box/image counts of each flag, size percentiles and aspect percentiles; plus flagged boxes."""
    sizes = defaultdict(list)
    for image_id, anns in by_image.items():
        for a in anns:
            sizes[a['category_id']].append(size_1280(a['bbox'], images[image_id]))
    median = {c: float(np.median(v)) for c, v in sizes.items()}
    flagged = []
    for image_id, anns in by_image.items():
        for flag, i, j in relations(anns):
            flagged.append({'flag': flag, 'image_id': image_id, 'box': anns[i], 'other': anns[j]})
        for a in anns:
            if size_1280(a['bbox'], images[image_id]) >= large_ratio * median[a['category_id']]:
                flagged.append({'flag': 'large', 'image_id': image_id, 'box': a, 'other': None})
            bad = degenerate(a, images[image_id])
            if bad:
                flagged.append({'flag': bad, 'image_id': image_id, 'box': a, 'other': None})
    per_class = {}
    for cid, name in cat_names.items():
        anns = [a for v in by_image.values() for a in v if a['category_id'] == cid]
        mine = [f for f in flagged if f['box']['category_id'] == cid]
        boxes = defaultdict(set)
        for f in mine:
            boxes[f['flag']].add(f['box']['id'])
            if f['other'] is not None and f['flag'] in ('double', 'partial'):
                boxes[f['flag']].add(f['other']['id'])
        aspect = [max(a['bbox'][2], a['bbox'][3]) / min(a['bbox'][2], a['bbox'][3])
                  for a in anns if min(a['bbox'][2], a['bbox'][3]) > 0]
        q = lambda x: {p: round(float(np.percentile(x, p)), 2) for p in (10, 50, 90, 99)} if x else {}
        per_class[name] = {
            'boxes': len(anns), 'images': len({a['image_id'] for a in anns}),
            'sqrt_area_1280': q(sizes.get(cid, [])), 'aspect_long_short': q(aspect),
            'flag_pairs': dict(Counter(f['flag'] for f in mine)),
            'flag_boxes': {k: len(v) for k, v in boxes.items()},
            'flag_images': {k: len({f['image_id'] for f in mine if f['flag'] == k}) for k in boxes}}
    return per_class, flagged


def crop(src, region, boxes, label, sx=1.0, sy=1.0):
    """Square crop `region` (x0, y0, side in A's pixels) of src, scaled by (sx, sy) into src's pixels,
    with [(bbox in src pixels, colour, width)] drawn."""
    from PIL import Image, ImageDraw
    x0, y0, side = region
    box = (round(x0 * sx), round(y0 * sy), round((x0 + side) * sx), round((y0 + side) * sy))
    tile = src.crop(box).resize((TILE, TILE))
    kx, ky = TILE / (box[2] - box[0]), TILE / (box[3] - box[1])
    draw = ImageDraw.Draw(tile)
    for b, colour, width in boxes:
        if b[0] + b[2] < box[0] or b[1] + b[3] < box[1] or b[0] > box[2] or b[1] > box[3]:
            continue
        draw.rectangle([(b[0] - box[0]) * kx, (b[1] - box[1]) * ky, (b[0] + b[2] - box[0]) * kx,
                        (b[1] + b[3] - box[1]) * ky], outline=colour, width=width)
    out = Image.new('RGB', (TILE, TILE + 30), 'white')
    out.paste(tile, (0, 0))
    ImageDraw.Draw(out).text((3, TILE + 3), label, fill='black', font=font(12))
    return out


def region(b, min_side=96.0):
    side = max(min_side, 4 * max(b[2], b[3]))
    return b[0] + b[2] / 2 - side / 2, b[1] + b[3] / 2 - side / 2, side


def sheet(path, tiles, cols=8):
    from PIL import Image
    if not tiles:
        return 0
    w, h = tiles[0].size
    rows = math.ceil(len(tiles) / cols)
    out = Image.new('RGB', (cols * (w + 4), rows * (h + 4)), 'white')
    for i, t in enumerate(tiles):
        out.paste(t, ((i % cols) * (w + 4), (i // cols) * (h + 4)))
    path.parent.mkdir(parents=True, exist_ok=True)
    out.quantize(256).save(path, optimize=True)
    return len(tiles)


class Images:
    """The last two decoded images: enough for tiles sorted by image, or by image pair."""
    def __init__(self):
        self.cache = {}

    def __call__(self, path):
        from PIL import Image
        if path not in self.cache:
            if len(self.cache) >= 2:
                self.cache.pop(next(iter(self.cache)))
            self.cache[path] = Image.open(path).convert('RGB')
        return self.cache[path]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--output', required=True)
    p.add_argument('--hash-size', type=int, default=16, help='difference hash is hash-size^2 bits')
    p.add_argument('--near-dhash', type=int, default=8, help='max differing bits for a near duplicate')
    p.add_argument('--large-ratio', type=float, default=5.0, help='large = sqrt(area) >= ratio x class median')
    p.add_argument('--tile-max', type=int, default=64, help='tiles per sheet')
    p.add_argument('--tile-classes', nargs='*', default=['porosity', 'slag', 'spatter'])
    a = p.parse_args()
    fingerprint = common.verify_split()
    out = common.resolve(a.output)
    out.mkdir(parents=True, exist_ok=True)

    docs, by_image, images = {}, {}, {}
    for split in ('train', 'val'):
        docs[split], by_image[split] = load(common.annotation_path(split))
        images[split] = {im['id']: im for im in docs[split]['images']}
    cat_names = {c['id']: c['name'] for c in sorted(docs['val']['categories'], key=lambda c: c['id'])}
    if list(cat_names.values()) != common.CLASSES:
        raise SystemExit('Unexpected categories')
    unknown = set(a.tile_classes) - set(common.CLASSES)
    if unknown:
        raise SystemExit(f'unknown --tile-classes {sorted(unknown)}')
    tile_ids = {i for i, n in cat_names.items() if n in a.tile_classes}

    # Duplicate images
    entries = [(split, im) for split in ('train', 'val') for im in images[split].values()]
    path_of = lambda split, im: common.DATA_ROOT / 'images' / split / im['file_name']
    digests, hashes = [], []
    for k, (split, im) in enumerate(entries):
        digests.append(sha256(path_of(split, im)))
        hashes.append(image_hash(path_of(split, im), a.hash_size))
        if (k + 1) % 500 == 0:
            print('LABEL_AUDIT_HASHED', k + 1, len(entries), flush=True)
    found, hist = near_pairs(hashes, a.near_dhash)
    exact = {(i, j) for i, j, _ in found if digests[i] == digests[j]}
    by_digest = defaultdict(list)
    for k, d in enumerate(digests):
        by_digest[d].append(k)
    missed_exact = {(i, j) for ks in by_digest.values() for x, i in enumerate(ks) for j in ks[x + 1:]} - exact
    found += [(i, j, int((hashes[i] != hashes[j]).sum())) for i, j in sorted(missed_exact)]

    pair_rows, box_rows, dup_tiles = [], [], []
    totals = {t: defaultdict(lambda: defaultdict(lambda: [0, 0, 0])) for t in MATCH_IOUS}
    tally = Counter()
    for i, j, dist in sorted(found):
        (sa, ia), (sb, ib) = entries[i], entries[j]
        scope = f'{sa}-{sb}'
        kind = 'exact' if digests[i] == digests[j] else 'near'
        tally[f'{scope}/{kind}'] += 1
        anns_a, anns_b = by_image[sa][ia['id']], by_image[sb][ib['id']]
        row = {'scope': scope, 'kind': kind, 'dhash_bits': dist, 'file_a': ia['file_name'], 'file_b': ib['file_name'],
               'size_a': f'{ia["width"]}x{ia["height"]}', 'size_b': f'{ib["width"]}x{ib["height"]}',
               'boxes_a': len(anns_a), 'boxes_b': len(anns_b)}
        if abs(ia['width'] / ia['height'] - ib['width'] / ib['height']) > 0.01:
            row['compared'] = 'aspect differs'
            pair_rows.append(row)
            continue
        sx, sy = ia['width'] / ib['width'], ia['height'] / ib['height']
        in_a = scaled(anns_b, sx, sy)  # B's boxes in A's pixels
        identical = label_key(anns_a) == label_key(in_a)
        row['compared'] = 'identical labels' if identical else 'yes'
        tally[f'{scope}/{kind}/identical' if identical else f'{scope}/{kind}/compared'] += 1
        for t in MATCH_IOUS:
            counts, only_a, only_b, ious = agree(anns_a, in_a, t)
            if not identical:
                for cid, c in counts.items():
                    for k in range(3):
                        totals[t][f'{scope}/{kind}'][cid][k] += c[k]
            matched = sum(c[0] for c in counts.values())
            row[f'f1@{t}'] = round(2 * matched / max(len(anns_a) + len(anns_b), 1), 3)
            if t == 0.5:
                row['mean_iou_matched@0.5'] = round(float(np.mean(ious)), 3) if ious else None
                for side, boxes in (('only_a', only_a), ('only_b', only_b)):
                    for b in boxes:
                        box_rows.append({'scope': scope, 'kind': kind, 'side': side, 'file_a': ia['file_name'],
                                         'file_b': ib['file_name'], 'class': cat_names[b['category_id']],
                                         'bbox_in_a': ' '.join(f'{v:.1f}' for v in b['bbox']),
                                         'size_1280': round(size_1280(b['bbox'], ia), 1)})
                        if b['category_id'] in tile_ids:
                            dup_tiles.append((sa, ia, sb, ib, sx, sy, side, b, anns_a, anns_b, dist))
        pair_rows.append(row)

    def f1_table(t):
        rows = {}
        for scope, per in totals[t].items():
            rows[scope] = {}
            for cid, (m, oa, ob) in sorted(per.items()):
                rows[scope][cat_names[cid]] = {'matched': m, 'only_a': oa, 'only_b': ob,
                                               'f1': round(2 * m / max(2 * m + oa + ob, 1), 3)}
            m, oa, ob = (sum(v[k] for v in per.values()) for k in range(3))
            rows[scope]['all'] = {'matched': m, 'only_a': oa, 'only_b': ob, 'f1': round(2 * m / max(2 * m + oa + ob, 1), 3)}
        return rows
    agreement = {str(t): f1_table(t) for t in MATCH_IOUS}

    # Granularity and degenerate boxes
    gran, flagged = {}, {}
    for split in ('train', 'val'):
        gran[split], flagged[split] = granularity(images[split], by_image[split], cat_names, a.large_ratio)
    gran_rows = [{'split': split, 'flag': f['flag'], 'class': cat_names[f['box']['category_id']],
                  'file_name': images[split][f['image_id']]['file_name'],
                  'bbox': ' '.join(f'{v:.1f}' for v in f['box']['bbox']),
                  'size_1280': round(size_1280(f['box']['bbox'], images[split][f['image_id']]), 1),
                  'other_bbox': '' if f['other'] is None else ' '.join(f'{v:.1f}' for v in f['other']['bbox'])}
                 for split in flagged for f in flagged[split]]
    degenerate_counts = {split: dict(Counter(f['flag'] for f in flagged[split] if f['flag'] not in FLAGS))
                         for split in flagged}

    # Tiles
    rng = random.Random(0)
    load_image = Images()
    tiles_done = {}
    pick = sorted(rng.sample(dup_tiles, min(a.tile_max, len(dup_tiles))), key=lambda x: (x[1]['file_name'], x[3]['file_name']))
    from PIL import Image
    tiles = []
    for sa, ia, sb, ib, sx, sy, side, b, anns_a, anns_b, dist in pick:
        r = region(b['bbox'])
        label = f'{cat_names[b["category_id"]]} {side} {size_1280(b["bbox"], ia):.0f}px d={dist}'
        left = crop(load_image(path_of(sa, ia)), r, [(x['bbox'], YELLOW, 2) for x in anns_a] + [(b['bbox'], RED, 3)],
                    f'A {sa} ' + label)
        hb = [b['bbox'][0] / sx, b['bbox'][1] / sy, b['bbox'][2] / sx, b['bbox'][3] / sy]
        right = crop(load_image(path_of(sb, ib)), r, [(x['bbox'], CYAN, 2) for x in anns_b] + [(hb, RED, 3)],
                     f'B {sb}', 1 / sx, 1 / sy)
        pair = Image.new('RGB', (2 * TILE + 2, TILE + 30), 'white')
        pair.paste(left, (0, 0))
        pair.paste(right, (TILE + 2, 0))
        tiles.append(pair)
    tiles_done['dup_disagreements'] = {'available': len(dup_tiles), 'drawn': sheet(out / 'dup_disagreements.png', tiles, 4)}
    for flag in ('nested', 'container', 'large'):
        items = list({f['box']['id']: f for f in flagged['train']
                      if f['flag'] == flag and f['box']['category_id'] in tile_ids}.values())  # one tile per box
        pick = sorted(rng.sample(items, min(a.tile_max, len(items))), key=lambda f: f['image_id'])
        tiles = []
        for f in pick:
            im = images['train'][f['image_id']]
            same = [x for x in by_image['train'][f['image_id']]
                    if x['category_id'] == f['box']['category_id'] and x['id'] != f['box']['id']]
            label = f'{cat_names[f["box"]["category_id"]]} {size_1280(f["box"]["bbox"], im):.0f}px {len(same)} others'
            tiles.append(crop(load_image(path_of('train', im)), region(f['box']['bbox'], 160.0),
                              [(x['bbox'], CYAN, 2) for x in same] + [(f['box']['bbox'], RED, 3)], label))
        tiles_done[flag] = {'available': len(items), 'drawn': sheet(out / f'{flag}.png', tiles)}

    # Report
    md = ['# 标注核对：重复图一致性、框粒度、异常框', '',
          f'训练集 {len(images["train"])} 张，验证集 {len(images["val"])} 张。不涉及模型。定义见 label_audit.py 开头。', '',
          '## 重复图', '',
          f'差异哈希 {a.hash_size * a.hash_size} 位，≤ {a.near_dhash} 位算近似重复。所有图对的位差分布（0–32）：', '',
          '| 位差 | ' + ' | '.join(str(d) for d in range(0, 33, 2)) + ' |', '|---|' + '---|' * 17,
          '| 图对数 | ' + ' | '.join(str(hist.get(d, 0) + hist.get(d + 1, 0) if d < 32 else hist.get(d, 0))
                                 for d in range(0, 33, 2)) + ' |', '',
          '（每格为该位差与下一位差之和，最后一格只含 32。阈值附近应有明显的空档。）', '',
          '| 范围 | 类型 | 图对 | 标注完全相同 | 参与比对 |', '|---|---|---|---|---|']
    for key in sorted({k.rsplit('/', 1)[0] if k.count('/') == 2 else k for k in tally}):
        md.append(f'| {key.split("/")[0]} | {key.split("/")[1]} | {tally[key]} | {tally[key + "/identical"]} '
                  f'| {tally[key + "/compared"]} |')
    for t in MATCH_IOUS:
        md += ['', f'### 标注不完全相同的图对：两份标注的一致程度（同类 IoU ≥ {t}）', '',
               '| 范围/类型 | 类别 | 匹配 | 只在 A | 只在 B | F1 |', '|---|---|---|---|---|---|']
        for scope, per in sorted(agreement[str(t)].items()):
            for name, v in per.items():
                md.append(f'| {scope} | {name} | {v["matched"]} | {v["only_a"]} | {v["only_b"]} | {v["f1"]:.3f} |')
        if not agreement[str(t)]:
            md.append('| — | — | — | — | — | — |')
    md += ['', 'F1 可当作“同一张图标两次能对上多少”，是模型在该类上 AP50 的粗略上限参照。'
           f'逐对结果在 duplicate_pairs.csv，对不上的框在 duplicate_unmatched_boxes.csv。', '']
    for split in ('train', 'val'):
        md += [f'## 框粒度：{split}', '',
               '| 类别 | 框数 | √面积 1280 p50/p90/p99 | 长短边比 p50/p90/p99 | '
               + ' | '.join(f'{f} 框（图）' for f in FLAGS) + ' |', '|---|---|---|---|' + '---|' * len(FLAGS)]
        for name, v in gran[split].items():
            qs = lambda q: '/'.join(str(q.get(k, '—')) for k in (50, 90, 99))
            cells = [f'{v["flag_boxes"].get(f, 0)} ({v["flag_images"].get(f, 0)})' for f in FLAGS]
            md.append(f'| {name} | {v["boxes"]} | {qs(v["sqrt_area_1280"])} | {qs(v["aspect_long_short"])} | '
                      + ' | '.join(cells) + ' |')
        bad = degenerate_counts[split]
        md += ['', '异常框：' + ('，'.join(f'{k} {n}' for k, n in sorted(bad.items())) if bad else '无'), '']
    md += ['## 拼图（训练集，类别 ' + '、'.join(a.tile_classes) + '）', '',
           '红框 = 被标记的框；重复图拼图左为 A 的图和标注（黄），右为 B 的图和标注（青）；其余拼图青框为同图其他同类框。', '']
    for name, v in tiles_done.items():
        md.append(f'- {name}：共 {v["available"]} 个，拼图 {v["drawn"]} 个'
                  + (f' [{name}.png]({name}.png)' if v['drawn'] else ''))
    md += ['', '全部被标记的框在 granularity_boxes.csv。', '']
    (out / 'label_audit.md').write_text('\n'.join(md) + '\n')

    for name, rows in (('duplicate_pairs', pair_rows), ('duplicate_unmatched_boxes', box_rows),
                       ('granularity_boxes', gran_rows)):
        fields = list(dict.fromkeys(k for r in rows for k in r)) or ['empty']
        with open(out / f'{name}.csv', 'w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    common.save_json(out / 'label_audit.json', {
        'images': {s: len(images[s]) for s in images}, 'dhash_histogram': dict(sorted(hist.items())),
        'duplicate_pairs': dict(tally), 'agreement': agreement, 'granularity': gran,
        'degenerate': degenerate_counts, 'tiles': tiles_done, 'dataset_fingerprint': fingerprint,
        'annotations_sha256': {s: common.sha256(common.annotation_path(s)) for s in ('train', 'val')},
        'definition': {'hash_size': a.hash_size, 'near_dhash': a.near_dhash, 'match_ious': MATCH_IOUS,
                       'double_iou': DOUBLE_IOU, 'partial_iou': PARTIAL_IOU, 'inside': INSIDE,
                       'nest_area': NEST_AREA, 'large_ratio': a.large_ratio, 'min_side_px': MIN_SIDE}})
    print('LABEL_AUDIT_DONE', out / 'label_audit.md', json.dumps(dict(tally)), flush=True)


if __name__ == '__main__':
    main()
