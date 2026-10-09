"""Pre/post-processing shared by every backend in section 7 (PyTorch check, ONNX Runtime, TensorRT).

Each family keeps its training-time preprocessing (doc 7.2):
  * RT-DETR: PIL RGB, bilinear stretch to 1280x1280, [0, 1] float, no mean/std (= WeldDataset val);
  * YOLO26: OpenCV decode (as Ultralytics), LetterBox(1280, centre, pad 114, INTER_LINEAR), BGR->RGB, /255.
Outputs are mapped back to original pixels with the same arithmetic as rtdetr_lib.canvas_to_original,
then written as COCO results for unified_eval.py. numpy/PIL/OpenCV only, so it runs in either env.
"""
import numpy as np
from PIL import Image

SIZE = 1280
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


PREPROCESS = {'rtdetr': preprocess_rtdetr, 'yolo': preprocess_yolo}
# Split steps for per-stage timing (quant/stage_timing.py); PREPROCESS = TRANSFORM(DECODE(bytes)).
DECODE = {'rtdetr': decode_rtdetr, 'yolo': decode_yolo}
TRANSFORM = {'rtdetr': transform_rtdetr, 'yolo': transform_yolo}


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
