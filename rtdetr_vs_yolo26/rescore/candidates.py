"""File layout of the rescoring stage. numpy and the standard library only, so both the DETR
environment (extraction) and the TabPFN environment (rescoring) can import it.

One candidate = one detection the unified evaluator would see for an RT-DETR run (score >= 0.001,
at most 300 per image), plus what the second stage needs from the decoder query it came from.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

# Per candidate (first axis = candidates).
CANDIDATE_ARRAYS = {
    'image_id': np.int64,
    'category_id': np.int16,
    'bbox': np.float32,          # COCO xywh in original-image pixels, as in the prediction files
    'score': np.float32,         # detector score of this (query, class) pair
    'query': np.int16,           # decoder query index (0..299)
    'class_scores': np.float32,  # sigmoid scores of all classes for that query, (N, C)
    'feature': np.float16,       # last decoder layer hidden state of that query, (N, D)
}
# Per image (every image of the split, including those without candidates).
IMAGE_ARRAYS = {'images': np.int64, 'widths': np.int32, 'heights': np.int32}


def weights_tag(weights):
    return weights if weights in ('last', 'best') else 'custom'


def rescore_dir(run):
    return Path(run) / 'rescore'


def candidates_path(run, weights, split):
    return rescore_dir(run) / f'{weights_tag(weights)}_{split}_candidates.npz'


def meta_path(npz):
    return Path(npz).with_suffix('.json')


def sha256(path, chunk=1 << 22):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(chunk), b''):
            digest.update(block)
    return digest.hexdigest()


def save(path, arrays, meta):
    """Write the arrays (.npz) and their provenance (.json next to it) atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    expected = set(CANDIDATE_ARRAYS) | set(IMAGE_ARRAYS)
    if set(arrays) != expected:
        raise ValueError(f'candidate arrays {sorted(arrays)} != {sorted(expected)}')
    n = len(arrays['score'])
    for key in CANDIDATE_ARRAYS:
        if len(arrays[key]) != n:
            raise ValueError(f'{key} has {len(arrays[key])} rows, expected {n}')
    tmp = path.with_name(path.name + '.tmp.npz')
    np.savez(tmp, **{k: np.asarray(v, dtype={**CANDIDATE_ARRAYS, **IMAGE_ARRAYS}[k]) for k, v in arrays.items()})
    os.replace(tmp, path)
    meta = {**meta, 'candidates': int(n), 'npz_sha256': sha256(path)}
    tmp_meta = meta_path(path).with_suffix('.json.tmp')
    tmp_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str))
    os.replace(tmp_meta, meta_path(path))
    return meta


def load(path):
    """-> (arrays, meta). The npz must be the file the metadata was written for."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f'Missing candidates {path}; run `bash rtdetr_vs_yolo26/run.sh rescore-extract` first')
    meta = json.loads(meta_path(path).read_text())
    if meta.get('npz_sha256') != sha256(path):
        raise SystemExit(f'{path} does not match the sha256 recorded in {meta_path(path)}')
    with np.load(path) as data:
        arrays = {k: data[k] for k in data.files}
    return arrays, meta
