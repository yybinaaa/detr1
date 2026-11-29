"""Pre/post-processing shared by every backend in section 7 (PyTorch check, ONNX Runtime, TensorRT).

Each family keeps its training-time preprocessing (doc 7.2):
  * RT-DETR: PIL RGB, bilinear stretch to 1280x1280, [0, 1] float, no mean/std (= WeldDataset val);
  * YOLO26: OpenCV decode (as Ultralytics), LetterBox(1280, centre, pad 114, INTER_LINEAR), BGR->RGB, /255.
Outputs are mapped back to original pixels with the same arithmetic as rtdetr_lib.canvas_to_original,
then written as COCO results for unified_eval.py. numpy/PIL/OpenCV only, so it runs in either env.

RT-DETR preprocessing variants (deployment probe, evaluate_backend.py / stage_timing.py --preprocess); the
default stays the training transform above, and the ONNX Runtime FP32 check always uses it:
  * pil_draft: PIL with JPEG draft decoding (DCT-domain 1/2, 1/4, 1/8 scaling, never below the 1280 canvas),
    then the same bilinear stretch;
  * cv2_area: OpenCV decode, INTER_AREA stretch to 1280x1280;
  * cv2_reduced2: OpenCV decode at half resolution (IMREAD_REDUCED_COLOR_2), INTER_AREA stretch.
Every variant keeps the original image size for mapping boxes back and ignores EXIF orientation, as PIL does.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402

SIZE = common.INPUT_SIZE  # network canvas of the active dataset: 1280 for the weld data, 640 for PUBLIC.md
SCORE_THRESHOLD = 0.001
MAX_DETECTIONS = 300
PAD_VALUE = 114


def decode_rtdetr(data):
    """Encoded image bytes -> PIL RGB image (the decode step of preprocess_rtdetr)."""
    import io
    with Image.open(io.BytesIO(data)) as src:
        return src.convert('RGB')


def transform_rtdetr(im, size=SIZE):
    w, h = im.size
    im = im.resize((size, size), Image.Resampling.BILINEAR)
    x = np.asarray(im, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    return np.ascontiguousarray(x), [size / w, size / h, 0.0, 0.0], (w, h)


def preprocess_rtdetr(path, size=SIZE):
    with open(path, 'rb') as handle:
        return transform_rtdetr(decode_rtdetr(handle.read()), size)


def decode_yolo(data):
    """Encoded image bytes -> BGR array (the decode step of preprocess_yolo)."""
    import cv2
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def transform_yolo(img, size=SIZE):
    import cv2
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = round(w * r), round(h * r)
    dw, dh = (size - nw) / 2, (size - nh) / 2
    if (w, h) != (nw, nh):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(PAD_VALUE,) * 3)
    x = img[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(x), [nw / w, nh / h, float(left), float(top)], (w, h)


def preprocess_yolo(path, size=SIZE):
    with open(path, 'rb') as handle:
        return transform_yolo(decode_yolo(handle.read()), size)


def image_size(data):
    """Original (width, height) from the encoded header, without decoding the pixels."""
    import io
    with Image.open(io.BytesIO(data)) as src:
        return src.size


def decode_rtdetr_draft(data, size=SIZE):
    """PIL decode with JPEG draft scaling down to no less than the canvas -> (RGB image, original size)."""
    import io
    with Image.open(io.BytesIO(data)) as src:
        original = src.size
        if src.format == 'JPEG':
            src.draft('RGB', (size, size))
        return src.convert('RGB'), original


def transform_rtdetr_decoded(decoded, size=SIZE):
    """Bilinear stretch of a (PIL image, original size) pair; boxes map back to the original size."""
    im, (w, h) = decoded
    x, _, _ = transform_rtdetr(im, size)
    return x, [size / w, size / h, 0.0, 0.0], (w, h)


def _cv2_flags(reduced):
    import cv2
    base = cv2.IMREAD_REDUCED_COLOR_2 if reduced else cv2.IMREAD_COLOR
    return base | cv2.IMREAD_IGNORE_ORIENTATION


def decode_rtdetr_cv2(data, reduced=False):
    """OpenCV decode (BGR, EXIF orientation ignored as in PIL) -> (array, original size)."""
    import cv2
    img = cv2.imdecode(np.frombuffer(data, np.uint8), _cv2_flags(reduced))
    if img is None:
        raise ValueError('OpenCV could not decode the image')
    original = image_size(data) if reduced else (img.shape[1], img.shape[0])
    if reduced and (abs(img.shape[1] * 2 - original[0]) > 2 or abs(img.shape[0] * 2 - original[1]) > 2):
        raise ValueError(f'half-resolution decode {img.shape[1]}x{img.shape[0]} does not match {original}')
    return img, original


def transform_rtdetr_cv2(decoded, size=SIZE):
    """INTER_AREA stretch of a BGR (array, original size) pair to the RGB [0, 1] canvas."""
    import cv2
    img, (w, h) = decoded
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    x = img[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(x), [size / w, size / h, 0.0, 0.0], (w, h)


PREPROCESS = {'rtdetr': preprocess_rtdetr, 'yolo': preprocess_yolo}
# Split steps for per-stage timing (quant/stage_timing.py); PREPROCESS = TRANSFORM(DECODE(bytes)).
DECODE = {'rtdetr': decode_rtdetr, 'yolo': decode_yolo}
TRANSFORM = {'rtdetr': transform_rtdetr, 'yolo': transform_yolo}
DEFAULT_VARIANT = 'default'
# RT-DETR deployment variants: name -> (decode(bytes), transform(decoded)); 'default' is the training transform
RTDETR_VARIANTS = {
    'pil_draft': (decode_rtdetr_draft, transform_rtdetr_decoded),
    'cv2_area': (decode_rtdetr_cv2, transform_rtdetr_cv2),
    'cv2_reduced2': (lambda data: decode_rtdetr_cv2(data, reduced=True), transform_rtdetr_cv2),
}
VARIANTS = (DEFAULT_VARIANT, *RTDETR_VARIANTS)


def steps(family, variant=DEFAULT_VARIANT):
    """(decode, transform, preprocess(path)) of a family and preprocessing variant."""
    if variant == DEFAULT_VARIANT:
        return DECODE[family], TRANSFORM[family], PREPROCESS[family]
    if family != 'rtdetr' or variant not in RTDETR_VARIANTS:
        raise ValueError(f'preprocessing variant {variant!r} is defined for RT-DETR only: {sorted(RTDETR_VARIANTS)}')
    decode, transform = RTDETR_VARIANTS[variant]

    def preprocess(path):
        with open(path, 'rb') as handle:
            return transform(decode(handle.read()))
    return decode, transform, preprocess


def variant_tag(variant):
    """Suffix of the output files of a non-default variant, so the training-transform results stay as they are."""
    return '' if variant == DEFAULT_VARIANT else f'_pre-{variant}'


def canvas_to_original(boxes, meta, w, h):
    sx, sy, padx, pady = meta
    out = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
    out[:, 0::2] = np.clip((out[:, 0::2] - padx) / sx, 0, w)
    out[:, 1::2] = np.clip((out[:, 1::2] - pady) / sy, 0, h)
    return out


def to_coco(image_id, boxes, scores, labels):
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels).reshape(-1).astype(int)
    keep = np.where(scores >= SCORE_THRESHOLD)[0]
    keep = keep[np.argsort(-scores[keep], kind='stable')][:MAX_DETECTIONS]
    return [{'image_id': int(image_id), 'category_id': int(labels[i]),
             'bbox': [float(boxes[i, 0]), float(boxes[i, 1]), float(boxes[i, 2] - boxes[i, 0]),
                      float(boxes[i, 3] - boxes[i, 1])], 'score': float(scores[i])} for i in keep]


def postprocess(family, outputs, meta, w, h, image_id):
    """outputs: dict name -> array from the exported graph (batch 1)."""
    if family == 'rtdetr':
        # official export wrapper: labels [1,300], boxes [1,300,4] xyxy on the 1280 canvas, scores [1,300]
        boxes = canvas_to_original(outputs['boxes'][0], meta, w, h)
        return to_coco(image_id, boxes, outputs['scores'][0], outputs['labels'][0])
    # Ultralytics end-to-end YOLO26 ONNX: [1, 300, 6] = x1, y1, x2, y2, score, class on the letterboxed canvas
    det = np.asarray(next(iter(outputs.values())))[0]
    boxes = canvas_to_original(det[:, :4], meta, w, h)
    return to_coco(image_id, boxes, det[:, 4], det[:, 5])
