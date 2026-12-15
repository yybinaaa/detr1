#!/usr/bin/env python
"""Convert a public dataset into the layout every step of this folder reads (PUBLIC.md).

    DETR_DATASET=lohi_weld python public_data.py lohi-weld --source IMAGES_DIR --lists LOHI_REPO/weld-dataset
    DETR_DATASET=neu_det   python public_data.py neu-det   --source NEU_DET_DIR

The output goes to the active dataset's data root (common.DATA_ROOT, e.g. data/public/lohi_weld), which must be
missing or empty: images/{train,val,test}/ (image bytes copied unchanged), labels/{split}/*.txt (YOLO rows),
annotations/instances_{split}.json (COCO, category ids 0..K-1 in the order of common.DATASETS), data.yaml and
conversion_report.json. Freeze it afterwards with `run.sh split` (same DETR_DATASET).

LoHi-WELD (Block et al., IEEE Access 2024, github.com/SylvioBlock/LoHi-Weld): the low- and high-resolution
weld-bead crops together. Labels and split lists come from the authors' repository at commit LOHI_COMMIT (YOLO
labels <tier>_resolution_welds/<stem>.yolo; kfold_<tier>/test.txt is their 20% test split, kfold_<tier>/fold0/
{train,val}.txt their fold-0 split of the rest); the list files must match LOHI_LIST_SHA256. Images are searched
by file name under --source (the authors' Google Drive archive); a .yolo file next to an image must equal the
repository's. Output names get the tier as a prefix (low_<stem>.jpg, high_<stem>.jpg).

NEU-DET (Song and Yan 2013; 1,800 200x200 grayscale images, 300 per class, Pascal VOC XML): every *.xml under
--source with the image of the same stem. There is no official split; each class (the file-name prefix, e.g.
rolled-in_scale_12 -> rolled-in_scale) is shuffled with random.Random(NEU_SEED) and cut 70/10/20 into
train/val/test (210/30/60 per class). VOC boxes are 1-based inclusive: x = xmin - 1, w = xmax - xmin + 1.
"""
import argparse
import collections
import hashlib
import json
import random
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

import common

SPLITS = ('train', 'val', 'test')
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp'}

LOHI_COMMIT = '14e7b7a628af00c16bde27c58a032adc5c7c7802'  # SylvioBlock/LoHi-Weld, 2024-09-17
LOHI_TIERS = ('low', 'high')
# split -> list file under kfold_<tier>/ (fold 0, pre-registered in PUBLIC.md)
LOHI_LISTS = {'train': 'fold0/train.txt', 'val': 'fold0/val.txt', 'test': 'test.txt'}
LOHI_LIST_SHA256 = {
    'kfold_low/test.txt': '856098434b451302adb4236be3bdd58e14ffe8ef58682b1091149443d75f5fa3',
    'kfold_low/fold0/train.txt': 'bb9253a79a03adc42c9df540a8e1644656004e663f4857ba00c8cc06e66f5b36',
    'kfold_low/fold0/val.txt': '6a5845dfa4c291b8b6a6af52ab247bcaa22a137641757b0424c113df2060756f',
    'kfold_high/test.txt': '5d66e41991348d3bcbc58befe0c600fdc0dff07c6f4fbe739e28de4e4a45e4fb',
    'kfold_high/fold0/train.txt': 'd399f41af1ad22fca0eca8128102cd7745c60b5be9bf603fd733f36f14a94fcc',
    'kfold_high/fold0/val.txt': '6f5aaf08c05796c48fa332f34b47f40bb3ca7fab66652122d3251b87504e6753',
}
LOHI_COUNTS = {'low': {'train': 1280, 'val': 320, 'test': 400}, 'high': {'train': 653, 'val': 164, 'test': 205}}

NEU_SEED = 0
NEU_FRACTIONS = (0.7, 0.1)  # train, val; the rest is test
NEU_IMAGES = 1800


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def index_images(source):
    """stem -> sorted image paths under source (any depth)."""
    found = collections.defaultdict(list)
    for path in sorted(Path(source).rglob('*')):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            found[path.stem].append(path)
    return found


def pick_image(stem, candidates, prefer_parent=None):
    """One source file for a stem; several copies are allowed only if their bytes are identical."""
    if not candidates:
        raise LookupError(stem)
    digests = {file_sha256(p) for p in candidates}
    if len(digests) > 1:
        raise ValueError(f'{stem}: {len(candidates)} different image files: {[str(p) for p in candidates[:4]]}')
    preferred = [p for p in candidates if prefer_parent and p.parent.name == prefer_parent]
    return (preferred or candidates)[0]


def clip_box(x, y, w, h, width, height):
    x0, y0 = max(0.0, x), max(0.0, y)
    x1, y1 = min(float(width), x + w), min(float(height), y + h)
    return x0, y0, x1 - x0, y1 - y0


def yolo_rows(text):
    rows = []
    for line in text.splitlines():
        if line.strip():
            v = line.split()
            if len(v) != 5:
                raise ValueError(f'YOLO row with {len(v)} fields: {line!r}')
            rows.append((int(v[0]), *[float(t) for t in v[1:]]))
    return rows


def lohi_weld_items(source, lists, pinned=LOHI_LIST_SHA256, counts=LOHI_COUNTS):
    """split -> items, and the report entries, for LoHi-WELD (module docstring)."""
    source, lists = Path(source), Path(lists)
    list_hashes = {}
    for rel in (f'kfold_{t}/{f}' for t in LOHI_TIERS for f in LOHI_LISTS.values()):
        list_hashes[rel] = file_sha256(lists / rel)
        if pinned is not None and list_hashes[rel] != pinned[rel]:
            raise SystemExit(f'{lists / rel} sha256 {list_hashes[rel]} != pinned {pinned[rel]} '
                             f'(check out SylvioBlock/LoHi-Weld at {LOHI_COMMIT})')
    images = index_images(source)
    splits = {s: [] for s in SPLITS}
    seen, missing, mismatched = set(), [], []
    for tier in LOHI_TIERS:
        for split, rel in LOHI_LISTS.items():
            stems = [Path(line.strip()).stem for line in (lists / f'kfold_{tier}' / rel).read_text().splitlines()
                     if line.strip()]
            if counts is not None and len(stems) != counts[tier][split]:
                raise SystemExit(f'kfold_{tier}/{rel}: {len(stems)} images, expected {counts[tier][split]}')
            for stem in stems:
                if (tier, stem) in seen:
                    raise SystemExit(f'{tier} {stem} is listed twice')
                seen.add((tier, stem))
                label = lists / f'{tier}_resolution_welds' / f'{stem}.yolo'
                try:
                    image = pick_image(stem, images.get(stem, []), prefer_parent=f'{tier}_resolution_welds')
                except LookupError:
                    missing.append(f'{tier}/{stem}')
                    continue
                text = label.read_text()
                local = image.with_suffix('.yolo')
                if local.is_file() and yolo_rows(local.read_text()) != yolo_rows(text):
                    mismatched.append(f'{tier}/{stem}')
                with Image.open(image) as im:
                    width, height = im.size
                boxes = []
                for cls, cx, cy, bw, bh in yolo_rows(text):
                    boxes.append((cls, (cx - bw / 2) * width, (cy - bh / 2) * height, bw * width, bh * height))
                splits[split].append({'name': f'{tier}_{stem}{image.suffix.lower()}', 'source': image,
                                      'width': width, 'height': height, 'boxes': boxes, 'group': tier})
    if missing:
        raise SystemExit(f'{len(missing)} listed images are not under {source}: {missing[:10]}')
    if mismatched:
        raise SystemExit(f'{len(mismatched)} .yolo files next to the images differ from the repository labels '
                         f'({LOHI_COMMIT}): {mismatched[:10]}')
    report = {'dataset': 'lohi_weld', 'source': str(source), 'lists': str(lists), 'repository_commit': LOHI_COMMIT,
              'list_sha256': list_hashes, 'split_rule': "the authors' kfold_<tier>/test.txt as test and "
                                                         'kfold_<tier>/fold0/{train,val}.txt as train/val, low and high tiers together',
              'labels': 'YOLO <tier>_resolution_welds/<stem>.yolo of the repository, normalised by the decoded image size'}
    return splits, report


def voc_objects(path):
    root = ET.parse(path).getroot()
    size = root.find('size')
    dims = (int(float(size.find('width').text)), int(float(size.find('height').text))) if size is not None else None
    objects = []
    for obj in root.findall('object'):
        box = obj.find('bndbox')
        objects.append((obj.find('name').text.strip(),
                        *[float(box.find(k).text) for k in ('xmin', 'ymin', 'xmax', 'ymax')]))
    return dims, objects


def neu_det_items(source, classes, seed=NEU_SEED, expected=NEU_IMAGES):
    """split -> items, and the report entries, for NEU-DET (module docstring)."""
    source = Path(source)
    xmls = collections.defaultdict(list)
    for path in sorted(source.rglob('*.xml')):
        xmls[path.stem].append(path)
    images = index_images(source)
    by_class = collections.defaultdict(list)
    other_class_objects, size_mismatch = [], []
    for stem, paths in sorted(xmls.items()):
        if len({file_sha256(p) for p in paths}) > 1:
            raise SystemExit(f'{stem}: {len(paths)} different annotation files: {[str(p) for p in paths[:4]]}')
        prefix = stem.rsplit('_', 1)[0]
        if prefix not in classes:
            raise SystemExit(f'{paths[0]}: file-name class {prefix!r} is not one of {classes}')
        try:
            image = pick_image(stem, images.get(stem, []))
        except LookupError:
            raise SystemExit(f'{paths[0]} has no image named {stem}.* under {source}') from None
        dims, objects = voc_objects(paths[0])
        with Image.open(image) as im:
            width, height = im.size
        if dims is not None and dims != (width, height):
            size_mismatch.append(stem)
        boxes = []
        for name, xmin, ymin, xmax, ymax in objects:
            if name not in classes:
                raise SystemExit(f'{paths[0]}: object class {name!r} is not one of {classes}')
            if name != prefix:
                other_class_objects.append(stem)
            boxes.append((classes.index(name), xmin - 1, ymin - 1, xmax - xmin + 1, ymax - ymin + 1))
        by_class[prefix].append({'name': f'{stem}{image.suffix.lower()}', 'source': image, 'width': width,
                                 'height': height, 'boxes': boxes, 'group': prefix})
    total = sum(len(v) for v in by_class.values())
    if expected is not None and total != expected:
        raise SystemExit(f'{total} annotated images under {source}, expected {expected}')
    rng = random.Random(seed)
    splits = {s: [] for s in SPLITS}
    for cls in classes:
        items = sorted(by_class[cls], key=lambda it: (len(it['name']), it['name']))
        rng.shuffle(items)
        n_train, n_val = round(len(items) * NEU_FRACTIONS[0]), round(len(items) * NEU_FRACTIONS[1])
        splits['train'] += items[:n_train]
        splits['val'] += items[n_train:n_train + n_val]
        splits['test'] += items[n_train + n_val:]
    report = {'dataset': 'neu_det', 'source': str(source), 'seed': seed, 'fractions': [0.7, 0.1, 0.2],
              'split_rule': 'per file-name class: sort by (name length, name), random.Random(seed).shuffle, '
                            'first 70% train, next 10% val, rest test',
              'box_convention': 'Pascal VOC 1-based inclusive -> COCO x = xmin - 1, w = xmax - xmin + 1',
              'images_with_objects_of_another_class': sorted(set(other_class_objects)),
              'xml_size_differs_from_image': size_mismatch}
    return splits, report


def write_dataset(out, classes, splits, report):
    """images/, labels/, annotations/, data.yaml and conversion_report.json under an empty `out`."""
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} is not empty; convert into a new data root')
    names = [it['name'] for items in splits.values() for it in items]
    if len(names) != len(set(names)):
        raise SystemExit('two images would get the same output name')
    summary = {}
    for split in SPLITS:
        image_dir, label_dir = out / 'images' / split, out / 'labels' / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        coco = {'images': [], 'annotations': [], 'categories': [{'id': i, 'name': n} for i, n in enumerate(classes)]}
        per_class, dropped, tiny = collections.Counter(), 0, 0
        for image_id, it in enumerate(sorted(splits[split], key=lambda it: it['name']), 1):
            shutil.copyfile(it['source'], image_dir / it['name'])
            w_img, h_img = it['width'], it['height']
            coco['images'].append({'id': image_id, 'file_name': it['name'], 'width': w_img, 'height': h_img})
            rows = []
            for cls, x, y, w, h in it['boxes']:
                if not 0 <= cls < len(classes):
                    raise SystemExit(f'{it["name"]}: class id {cls} outside 0..{len(classes) - 1}')
                x, y, w, h = clip_box(x, y, w, h, w_img, h_img)
                if w <= 0 or h <= 0:
                    dropped += 1
                    continue
                tiny += int(w < 1 or h < 1)
                per_class[classes[cls]] += 1
                coco['annotations'].append({'id': len(coco['annotations']) + 1, 'image_id': image_id,
                                            'category_id': cls, 'bbox': [x, y, w, h], 'area': w * h, 'iscrowd': 0})
                rows.append(f'{cls} {(x + w / 2) / w_img:.6f} {(y + h / 2) / h_img:.6f} {w / w_img:.6f} {h / h_img:.6f}')
            (label_dir / f'{Path(it["name"]).stem}.txt').write_text(''.join(r + '\n' for r in rows))
        (out / 'annotations').mkdir(exist_ok=True)
        (out / 'annotations' / f'instances_{split}.json').write_text(json.dumps(coco))
        groups = collections.Counter(it['group'] for it in splits[split])
        with_boxes = {a['image_id'] for a in coco['annotations']}
        summary[split] = {'images': len(coco['images']), 'boxes': len(coco['annotations']),
                          'boxes_per_class': {c: per_class[c] for c in classes},
                          'images_per_group': dict(sorted(groups.items())),
                          'images_without_boxes': sum(1 for im in coco['images'] if im['id'] not in with_boxes),
                          'dropped_empty_boxes': dropped, 'boxes_under_one_pixel': tiny}
    import yaml
    (out / 'data.yaml').write_text(yaml.safe_dump({'path': str(out), **{s: f'images/{s}' for s in SPLITS},
                                                   'names': dict(enumerate(classes))}, sort_keys=False))
    report = {**report, 'classes': list(classes), 'splits': summary,
              'converter_sha256': file_sha256(__file__), 'output': str(out)}
    (out / 'conversion_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return report


CONTRAST_VARIANTS = {  # DETR_DATASET -> (source dataset, mode, parameter); #188, #189
    'lohi_weld_c050': ('lohi_weld', 'scale', 0.5),
    'neu_det_stretch': ('neu_det', 'stretch', 1.0),
    'lohi_weld_c075': ('lohi_weld', 'scale', 0.75),
    'lohi_weld_c030': ('lohi_weld', 'scale', 0.3),
    'neu_det_c050': ('neu_det', 'scale', 0.5),
    'neu_det_c075': ('neu_det', 'scale', 0.75),
    'neu_det_c150': ('neu_det', 'scale', 1.5),
    # #195, test images only (TEST_ONLY): a further scale level, physical contrast losses and enhancement baselines.
    'neu_det_c030': ('neu_det', 'scale', 0.3),
    'neu_det_haze075': ('neu_det', 'haze', 0.75),
    'neu_det_haze050': ('neu_det', 'haze', 0.5),
    'neu_det_h050_c030': ('neu_det', 'haze_mean050', 0.3),
    'neu_det_dark025': ('neu_det', 'dark', 0.25),
    'neu_det_noisy025': ('neu_det', 'noisy', 0.25),
    'neu_det_gray_dark025': ('neu_det', 'gray_dark', 0.25),
    'neu_det_gray_noisy025': ('neu_det', 'gray_noisy', 0.25),
    'lohi_weld_haze075': ('lohi_weld', 'haze', 0.75),
    'lohi_weld_haze050': ('lohi_weld', 'haze', 0.5),
    'lohi_weld_h050_c030': ('lohi_weld', 'haze_mean050', 0.3),
    'lohi_weld_dark025': ('lohi_weld', 'dark', 0.25),
    'lohi_weld_noisy025': ('lohi_weld', 'noisy', 0.25),
    'lohi_weld_gray_dark025': ('lohi_weld', 'gray_dark', 0.25),
    'lohi_weld_gray_noisy025': ('lohi_weld', 'gray_noisy', 0.25),
    'neu_det_c050_he': ('neu_det_c050', 'he', None),
    'neu_det_c050_clahe': ('neu_det_c050', 'clahe', None),
    'neu_det_c050_match': ('neu_det_c050', 'match', None),
    'lohi_weld_c030_he': ('lohi_weld_c030', 'he', None),
    'lohi_weld_c030_clahe': ('lohi_weld_c030', 'clahe', None),
    'lohi_weld_c030_match': ('lohi_weld_c030', 'match', None),
}
TEST_ONLY = {name for name in CONTRAST_VARIANTS if name.endswith(('_c030', '_haze075', '_haze050', '_dark025',
                                                                   '_noisy025', '_he', '_clahe', '_match'))
             and name != 'lohi_weld_c030'}  # lohi_weld_c030 is a training level (#189)
HAZE_AIRLIGHT = 204.0  # 0.8 * 255: the scattered light a haze, smoke or glare veil adds
FULL_WELL = 4000.0     # electrons of a saturated pixel (dark / noisy sensor model)
READ_NOISE = 3.0       # electrons, Gaussian
GAMMA = 2.2            # display gamma between stored pixel values and linear light
SENSOR_MODES = ('dark', 'noisy', 'gray_dark', 'gray_noisy')


def contrast_image(arr, mode, param, rng=None, ref=None):
    """Per-image contrast change of a uint8 image (H x W or H x W x C), returned as uint8.
    scale:   m + param * (x - m), m the image's mean over all pixels and channels (lower contrast for param < 1);
    stretch: (x - lo) * 255 / (hi - lo) with lo, hi the image's param-th and (100 - param)-th percentiles.
    #195:
    haze:    param * x + (1 - param) * A, A = HAZE_AIRLIGHT (atmospheric scattering: contrast falls, the mean rises);
    haze_mean050: mean of haze at t=0.5, with an independently set contrast multiplier (P2-4);
    dark:    exposure param on linear light (x / 255)^GAMMA, photon (Poisson, FULL_WELL electrons at saturation) and
             read noise (READ_NOISE electrons), no gain: darker and noisier; rng required;
    noisy:   as dark, then a gain of 1 / param (auto exposure): the original brightness with the noise of the short
             exposure; rng required;
    he:      global histogram equalization of the luminance (OpenCV; Y of YCrCb for colour images);
    clahe:   contrast-limited adaptive histogram equalization of the luminance (OpenCV, clip 2.0, 8 x 8 tiles);
    match:   m_ref + (s_ref / s) * (x - m), m, s the image's mean and standard deviation, ref = (m_ref, s_ref)."""
    import numpy as np
    if mode in ('gray_dark', 'gray_noisy'):
        # Simulate a monochrome exposure only once. Paired gain settings use the same image_rng.
        if arr.ndim == 2:
            return contrast_image(arr, mode[5:], param, rng)
        if arr.ndim != 3 or arr.shape[2] != 3 or not np.all(arr == arr[..., :1]):
            raise ValueError('Monochrome sensor model needs grayscale input')
        mono = contrast_image(arr[..., 0], mode[5:], param, rng)
        return np.repeat(mono[..., None], 3, axis=2)
    x = arr.astype(np.float64)
    if mode == 'scale':
        m = x.mean()
        y = m + param * (x - m)
    elif mode == 'stretch':
        lo, hi = np.percentile(x, [param, 100.0 - param])
        y = x if hi <= lo else (x - lo) * 255.0 / (hi - lo)
    elif mode == 'haze':
        y = param * x + (1.0 - param) * HAZE_AIRLIGHT
    elif mode == 'haze_mean050':
        m = x.mean()
        y = (m + HAZE_AIRLIGHT) / 2 + param * (x - m)
    elif mode in ('dark', 'noisy'):
        if rng is None:
            raise ValueError(f'{mode} needs a random generator')
        electrons = (x / 255.0) ** GAMMA * param * FULL_WELL
        measured = rng.poisson(electrons) + rng.normal(0.0, READ_NOISE, x.shape)
        linear = measured / (FULL_WELL * (param if mode == 'noisy' else 1.0))
        y = 255.0 * np.clip(linear, 0.0, 1.0) ** (1.0 / GAMMA)
    elif mode in ('he', 'clahe'):
        import cv2
        u8 = np.ascontiguousarray(arr.astype(np.uint8))
        op = cv2.equalizeHist if mode == 'he' else cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply
        if u8.ndim == 2:
            return op(u8)
        if u8.shape[2] != 3:
            raise ValueError(f'{mode} expects a grey or RGB image, got {u8.shape}')
        ycc = cv2.cvtColor(u8, cv2.COLOR_RGB2YCrCb)
        ycc[..., 0] = op(np.ascontiguousarray(ycc[..., 0]))
        return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)
    elif mode == 'match':
        if ref is None:
            raise ValueError('match needs ref = (mean, std)')
        m, sd = x.mean(), x.std()
        y = ref[0] + (ref[1] / max(sd, 1e-6)) * (x - m)
    else:
        raise ValueError(f'unknown contrast mode {mode}')
    return np.clip(np.round(y), 0, 255).astype(np.uint8)


def image_rng(split, name):
    """Random generator of one image's sensor noise: fixed by its split and file name."""
    import numpy as np
    return np.random.default_rng(int.from_bytes(hashlib.sha256(f'{split}/{name}'.encode()).digest()[:8], 'little'))


def reference_stats(root, split='train'):
    """(mean of per-image means, mean of per-image standard deviations) of a converted dataset's split, in uint8
    units: the target of the match mode."""
    import numpy as np
    means, stds = [], []
    for path in sorted((Path(root) / 'images' / split).iterdir()):
        with Image.open(path) as im:
            x = np.asarray(im.convert('RGB') if im.mode not in ('L', 'RGB') else im, dtype=np.float64)
        means.append(x.mean())
        stds.append(x.std())
    if not means:
        raise SystemExit(f'no images in {root}/images/{split}')
    return float(np.mean(means)), float(np.mean(stds))


def write_contrast_variant(source_root, out, mode, param, splits=SPLITS, ref=None):
    """Copy a converted dataset with every image's contrast changed; labels, annotations and names are unchanged.
    JPEG files are re-encoded at quality 100 without chroma subsampling, other formats losslessly. splits (#195): the
    test-time variants write the test images only; all annotations are copied, so common.sibling_root accepts them."""
    import numpy as np
    source_root, out = Path(source_root), Path(out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} is not empty; write the variant into a new data root')
    if not (source_root / 'data.yaml').exists():
        raise SystemExit(f'{source_root} is not a converted dataset (no data.yaml)')
    stats = {}
    for split in splits:
        for sub in ('labels',):
            shutil.copytree(source_root / sub / split, out / sub / split)
        (out / 'images' / split).mkdir(parents=True)
        before, after = [], []
        for src in sorted((source_root / 'images' / split).iterdir()):
            with Image.open(src) as im:
                fmt, img_mode = im.format, im.mode
                arr = np.asarray(im)
            rng = image_rng(split, src.name) if mode in SENSOR_MODES else None
            new = contrast_image(arr, mode, param, rng=rng, ref=ref)
            before.append(float(arr.astype(np.float64).std()))
            after.append(float(new.astype(np.float64).std()))
            dst = out / 'images' / split / src.name
            img = Image.fromarray(new, mode=img_mode if img_mode in ('L', 'RGB') else None)
            if fmt == 'JPEG':
                img.save(dst, format='JPEG', quality=100, subsampling=0)
            else:
                img.save(dst, format=fmt)
        stats[split] = {'images': len(before), 'pixel_std_mean_before': float(np.mean(before)),
                        'pixel_std_mean_after': float(np.mean(after))}
    shutil.copytree(source_root / 'annotations', out / 'annotations')
    import yaml
    data = yaml.safe_load((source_root / 'data.yaml').read_text())
    data['path'] = str(out)
    (out / 'data.yaml').write_text(yaml.safe_dump(data, sort_keys=False))
    report = {'source': str(source_root), 'source_report_sha256': file_sha256(source_root / 'conversion_report.json'),
              'mode': mode, 'parameter': param, 'splits': stats, 'match_reference': ref,
              'model_constants': {'haze_airlight': HAZE_AIRLIGHT, 'full_well': FULL_WELL, 'read_noise': READ_NOISE,
                                  'gamma': GAMMA} if mode in ('haze', 'haze_mean050', *SENSOR_MODES) else None,
              'converter_sha256': file_sha256(__file__),
              'output': str(out)}
    (out / 'conversion_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='dataset', required=True)
    lohi = sub.add_parser('lohi-weld')
    lohi.add_argument('--source', required=True, help='directory with the LoHi-WELD images (any depth)')
    lohi.add_argument('--lists', required=True, help='weld-dataset/ of a SylvioBlock/LoHi-Weld checkout at LOHI_COMMIT')
    neu = sub.add_parser('neu-det')
    neu.add_argument('--source', required=True, help='directory with the NEU-DET XML files and images (any depth)')
    sub.add_parser('contrast', help='contrast-changed copy of a converted dataset; DETR_DATASET names the variant '
                   f'({", ".join(CONTRAST_VARIANTS)})')
    a = p.parse_args()
    if a.dataset == 'contrast':
        if common.DATASET not in CONTRAST_VARIANTS:
            raise SystemExit(f'run with DETR_DATASET set to one of {sorted(CONTRAST_VARIANTS)}')
        source, mode, param = CONTRAST_VARIANTS[common.DATASET]
        ref = None
        if mode == 'match':  # the original data's average brightness and contrast (family source, train split)
            ref = reference_stats(common.ROOT / common.DATASETS[common.contrast_family(common.DATASET)]['root'])
        splits = ('test',) if common.DATASET in TEST_ONLY else SPLITS
        report = write_contrast_variant(common.ROOT / common.DATASETS[source]['root'], common.DATA_ROOT, mode, param,
                                        splits, ref)
        print('CONTRAST_VARIANT', json.dumps(report['splits']))
        print('PUBLIC_DATA_WRITTEN', common.DATA_ROOT)
        return
    expected = a.dataset.replace('-', '_')
    if common.DATASET != expected:
        raise SystemExit(f'run with DETR_DATASET={expected} (now {common.DATASET!r}); the output is its data root')
    if a.dataset == 'lohi-weld':
        splits, report = lohi_weld_items(a.source, a.lists)
    else:
        splits, report = neu_det_items(a.source, common.CLASSES)
    report = write_dataset(common.DATA_ROOT, common.CLASSES, splits, report)
    for split, info in report['splits'].items():
        print(split, json.dumps(info, ensure_ascii=False))
    print('PUBLIC_DATA_WRITTEN', common.DATA_ROOT)


if __name__ == '__main__':
    sys.exit(main())
