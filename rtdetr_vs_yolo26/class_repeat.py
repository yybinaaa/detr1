"""Class-aware repeat sampling of the training images (SQ1-RFS2).

An experiment's `class_repeat` maps class names to repeat factors, e.g. {spatter: 2}. An image's factor r is the
largest factor among the classes of its boxes, 1 if none of them is listed. Each epoch every training image goes
into a pool floor(r) times, and once more with probability r - floor(r); the pool is shuffled and its first N
indices are the epoch, N the number of training images. An epoch therefore has as many steps as without repeats,
so the learning-rate drop, early stopping and the per-epoch validation keep their meaning, and an image of factor r
is drawn about r * N / sum(r) times an epoch. The shuffle is seeded from torch's global generator, as
RandomSampler does, so a resumed run (its checkpoint restores that generator) draws the same epochs.

Only the training loader changes (the trainer's one DataLoader with shuffle=True); validation, the model, the
losses and the augmentation are untouched. The sampler's settings and expected frequencies are written to
<run>/class_repeat.json when the loader is built.
"""
import json
import math
import random
from pathlib import Path


def validate(class_repeat, names):
    """{class name: factor >= 1}; names are the dataset's classes in category-id order."""
    if not isinstance(class_repeat, dict) or not class_repeat:
        raise ValueError('class_repeat must map class names to factors')
    unknown = sorted(set(class_repeat) - set(names))
    if unknown:
        raise ValueError(f'class_repeat names unknown classes {unknown}; classes are {list(names)}')
    out = {}
    for name, factor in class_repeat.items():
        if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not math.isfinite(factor) or factor < 1:
            raise ValueError(f'class_repeat[{name}] must be a finite number >= 1, got {factor!r}')
        out[name] = float(factor)
    return out


def image_factors(images, annotations, names, class_repeat):
    """Repeat factor of each image (in `images` order): the largest factor of the classes among its boxes."""
    rep = validate(class_repeat, names)
    out = []
    for info in images:
        cats = {a['category_id'] for a in annotations.get(info['id'], [])}
        out.append(max((rep.get(names[c], 1.0) for c in cats), default=1.0))
    return out


def epoch_indices(factors, length, rng):
    """One epoch: the pool of floor(r) (+1 with probability r - floor(r)) copies of each index, shuffled, cut to
    `length`. `rng` is a random.Random."""
    pool = []
    for i, r in enumerate(factors):
        k = int(math.floor(r))
        if r > k and rng.random() < r - k:
            k += 1
        pool.extend([i] * k)
    if len(pool) < length:
        raise ValueError(f'pool of {len(pool)} is shorter than the epoch ({length})')
    rng.shuffle(pool)
    return pool[:length]


def describe(factors, class_repeat, images=None, annotations=None, names=None):
    """What the sampler does to an epoch: counts and the expected draws per epoch for each factor."""
    n, total = len(factors), sum(factors)
    by_factor = {}
    for r in factors:
        by_factor[r] = by_factor.get(r, 0) + 1
    out = {'class_repeat': dict(class_repeat), 'images': n, 'epoch_length': n, 'pool_mean_size': total,
           'images_by_factor': {f'{r:g}': c for r, c in sorted(by_factor.items())},
           'expected_draws_per_epoch': {f'{r:g}': r * n / total for r in sorted(by_factor)} if n else {},
           'share_of_epoch': {f'{r:g}': c * r / total for r, c in sorted(by_factor.items())} if n else {}}
    if images is not None and annotations is not None and names is not None:
        per_class = {name: {'images': 0, 'boxes': 0} for name in names}
        for info in images:
            anns = annotations.get(info['id'], [])
            for c in {a['category_id'] for a in anns}:
                per_class[names[c]]['images'] += 1
            for a in anns:
                per_class[names[a['category_id']]]['boxes'] += 1
        out['per_class'] = per_class
    return out


def describe_split(annotation_file, class_repeat):
    """describe() for a COCO annotation file, without the trainer (for the pre-run check)."""
    data = json.loads(Path(annotation_file).read_text())
    names = [c['name'] for c in sorted(data['categories'], key=lambda c: c['id'])]
    annotations = {}
    for a in data['annotations']:
        annotations.setdefault(a['image_id'], []).append(a)
    factors = image_factors(data['images'], annotations, names, class_repeat)
    return describe(factors, validate(class_repeat, names), data['images'], annotations, names)


class ClassRepeatSampler:
    """Sampler for torch's DataLoader (any iterable with a length will do)."""

    def __init__(self, factors, length=None):
        self.factors = [float(r) for r in factors]
        self.length = len(self.factors) if length is None else int(length)

    def __len__(self):
        return self.length

    def __iter__(self):
        import torch
        seed = int(torch.empty((), dtype=torch.int64).random_().item())  # as RandomSampler draws its seed
        return iter(epoch_indices(self.factors, self.length, random.Random(seed)))


def loader_factory(class_repeat, data_loader, record=None):
    """A drop-in for the trainer's DataLoader: the shuffled (training) loader gets the class-repeat sampler,
    every other loader is built unchanged."""
    def make(dataset, *args, shuffle=False, **kwargs):
        if not shuffle:
            return data_loader(dataset, *args, shuffle=shuffle, **kwargs)
        if 'sampler' in kwargs:
            raise ValueError('class_repeat replaces the shuffled loader with its own sampler')
        base, indices = dataset, None
        if hasattr(dataset, 'dataset') and hasattr(dataset, 'indices'):  # torch Subset (smoke runs)
            base, indices = dataset.dataset, list(dataset.indices)
        if not getattr(base, 'training', False):
            raise ValueError('class_repeat applies to the training set only')
        factors = image_factors(base.images, base.annotations, base.names, class_repeat)
        images = base.images
        if indices is not None:
            factors = [factors[i] for i in indices]
            images = [base.images[i] for i in indices]
        sampler = ClassRepeatSampler(factors)
        if record is not None:
            info = describe(factors, validate(class_repeat, base.names), images, base.annotations, base.names)
            info['subset'] = indices is not None
            Path(record).write_text(json.dumps(info, indent=2, ensure_ascii=False))
            print('CLASS_REPEAT', json.dumps({k: info[k] for k in ('class_repeat', 'images', 'images_by_factor',
                                                                 'expected_draws_per_epoch')}), flush=True)
        return data_loader(dataset, *args, sampler=sampler, **kwargs)
    return make
