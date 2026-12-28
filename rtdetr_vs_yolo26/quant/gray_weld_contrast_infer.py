"""P21-4. Invoke one existing KDG18 engine under the shared GPU lock."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
from public_data import contrast_image
from quant import pipeline

LEVELS = {'c075': .75, 'c050': .50}
PROBES = (0, 174, 348)
MIN_FREE_KIB = 17301504


def require(ok, message):
    if not ok:
        raise ValueError(message)


def space():
    require(shutil.disk_usage(common.ROOT).free >= MIN_FREE_KIB * 1024, 'Insufficient output allowance')


def scaled(image, factor):
    require(image.mode == 'RGB' and factor in LEVELS.values(), 'Wrong image or contrast level')
    return Image.fromarray(contrast_image(np.asarray(image), 'scale', factor))


def verify_pixels(image, changed, factor):
    x = np.asarray(image, dtype=np.float64)
    y = np.asarray(changed, dtype=np.float64)
    require(x.shape == y.shape and np.max(np.abs((y-x.mean()) - factor*(x-x.mean()))) <= .50000001,
            'Incorrect pixel transformation')


def as_array(rows):
    return np.array([[r['image_id'], r['category_id'], r['score'], *r['bbox']] for r in rows],
                    dtype='<f8').reshape(-1, 7)


def predict(backend, image, info):
    x, meta, (width, height) = pipeline.transform_rtdetr(image)
    require((width, height) == (info['width'], info['height']) and x.shape == (1, 3, 1280, 1280),
            'Image dimensions changed')
    return pipeline.postprocess('rtdetr', backend(x), meta, width, height, info['id'])


def infer(index, dest):
    from quant.evaluate_backend import TensorRTBackend
    space()
    require(common.DATASET == 'weld' and not dest.exists() and not dest.is_symlink(), 'Unsafe run')
    reg_path = common.ROOT / 'p214_inputs.json'
    reg = json.loads(reg_path.read_bytes())
    job = reg['jobs'][index]
    q = common.ROOT / 'inputs' / str(job['seed']) / job['tag']
    require(common.sha256(q / 'model.engine') == job['engine']
            and common.sha256(q / 'predictions.json') == job['predictions_sha256']
            and common.sha256(common.annotation_path('val')) == reg['annotation_sha256'],
            'Engine, predictions or labels changed')
    images = sorted(json.loads(common.annotation_path('val').read_bytes())['images'], key=lambda x: x['id'])
    old = json.loads((q / 'predictions.json').read_bytes())
    require(old['ids'] == [im['id'] for im in images] and len(images) == 349, 'Validation order changed')
    backend = TensorRTBackend(q / 'model.engine')
    buffers = {k: [] for k in LEVELS}
    hashes = {k: hashlib.sha256() for k in LEVELS}
    for i, im in enumerate(images):
        raw = (common.DATA_ROOT / 'images/val' / im['file_name']).read_bytes()
        image = pipeline.decode_rtdetr(raw)
        if i in PROBES:
            original = [r for r in old['results'] if r['image_id'] == im['id']]
            require(predict(backend, image, im) == original, 'Unchanged-image replay differs')
        for key, factor in LEVELS.items():
            changed = scaled(image, factor)
            if i in PROBES:
                verify_pixels(image, changed, factor)
            hashes[key].update(changed.tobytes())
            buffers[key].append(as_array(predict(backend, changed, im)))
        if (i+1) % 50 == 0:
            print('INFER', job['seed'], job['tag'], i+1, flush=True)
    arrays = {k: np.concatenate(rows) for k, rows in buffers.items()}
    meta = dict(index=index, engine=job['engine'], inputs=common.sha256(reg_path),
                pixels={k: v.hexdigest() for k, v in hashes.items()},
                arrays={k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in arrays.items()})
    space()
    with dest.open('xb') as stream:
        np.savez_compressed(stream, metadata=json.dumps(meta, sort_keys=True), **arrays)


if __name__ == '__main__':
    infer(int(sys.argv[1]), Path(sys.argv[2]))
