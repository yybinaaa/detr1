"""Labels and per-candidate features of the rescoring stage (numpy only).

Label: a candidate is positive when greedy same-class matching in descending detector score
(compare_cases.match, i.e. COCO matching at one IoU threshold) assigns it a ground-truth box with
IoU >= 0.5. A second detection of an already matched box is negative, as it is for COCO AP.

Features use only the detections of the same image and the image size, never the ground truth:
  score       score, logit
  class       one-hot of the candidate class
  query       sigmoid scores of all six classes for the candidate's query, the best other class,
              margin to it, whether the candidate class is the query's top class, number of
              candidates sharing the query
  ranking     log1p rank in the image and in the image's class, log1p number of detections with
              score >= 0.3 in the image and in the class, best score of the class in the image
  duplicates  max IoU with a higher-ranked candidate of the same class / of other classes,
              log1p number of higher-ranked same-class candidates with IoU >= 0.5
  geometry    centre, width and height relative to the image, log size and aspect after scaling
              the long side to 1280 (the size convention of unified_eval.py), log image long side
The query's hidden state is added by rescore.py after a PCA fitted on the context rows.
"""
import numpy as np

MATCH_IOU = 0.5
CONFIDENT = 0.3
SIZE_REFERENCE = 1280
EPS = 1e-6


def iou_matrix(a, b):
    """IoU between COCO xywh boxes, (n, 4) x (m, 4) -> (n, m); 0 without overlap (compare_cases.iou)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    w = np.minimum((a[:, 0] + a[:, 2])[:, None], (b[:, 0] + b[:, 2])[None]) - np.maximum(a[:, 0][:, None], b[:, 0][None])
    h = np.minimum((a[:, 1] + a[:, 3])[:, None], (b[:, 1] + b[:, 3])[None]) - np.maximum(a[:, 1][:, None], b[:, 1][None])
    inter = np.where((w > 0) & (h > 0), w * h, 0.0)
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(inter > 0, inter / union, 0.0)


def ground_truth(annotations):
    """COCO annotation dict -> {image_id: (classes (k,), boxes (k, 4))}, crowd boxes left out."""
    by_image = {im['id']: ([], []) for im in annotations['images']}
    for ann in annotations['annotations']:
        if not ann.get('iscrowd', 0):
            by_image[ann['image_id']][0].append(ann['category_id'])
            by_image[ann['image_id']][1].append(ann['bbox'])
    return {k: (np.asarray(c, dtype=np.int64), np.asarray(b, dtype=np.float64).reshape(-1, 4))
            for k, (c, b) in by_image.items()}


def image_groups(image_id):
    """{image_id: candidate indices in stored order}."""
    order = np.argsort(image_id, kind='stable')
    ids, starts = np.unique(image_id[order], return_index=True)
    return {int(i): order[s:e] for i, s, e in zip(ids, starts, list(starts[1:]) + [len(order)])}


def by_score(idx, score):
    """Indices sorted by descending score; ties keep the stored order (a stable sort, as Python's)."""
    return idx[np.argsort(-score[idx], kind='stable')]


def match_labels(arrays, gt, iou_thr=MATCH_IOU):
    """-> (label 0/1, IoU with the matched GT box or 0) per candidate."""
    n = len(arrays['score'])
    label = np.zeros(n, dtype=np.int8)
    matched_iou = np.zeros(n, dtype=np.float32)
    for image_id, idx in image_groups(arrays['image_id']).items():
        if image_id not in gt:
            raise SystemExit(f'candidate image {image_id} is not in the annotations')
        classes, boxes = gt[image_id]
        if not len(classes):
            continue
        idx = by_score(idx, arrays['score'])
        ious = iou_matrix(arrays['bbox'][idx], boxes)
        same = arrays['category_id'][idx][:, None].astype(np.int64) == classes[None]
        used = np.zeros(len(classes), dtype=bool)
        for row, i in enumerate(idx):
            # compare_cases.match: best unused same-class GT with IoU >= thr; `>=` keeps the last of equal IoUs
            best, best_iou = None, iou_thr
            for j in np.flatnonzero(same[row] & ~used & (ious[row] >= iou_thr)):
                if ious[row, j] >= best_iou:
                    best, best_iou = j, ious[row, j]
            if best is not None:
                used[best] = True
                label[i] = 1
                matched_iou[i] = best_iou
    return label, matched_iou


def feature_names(classes):
    return (['score', 'logit'] + [f'is_{c}' for c in classes] + [f'query_p_{c}' for c in classes] +
            ['query_p_other_max', 'query_margin', 'query_top_class', 'query_candidates',
             'rank_image', 'rank_class', 'confident_image', 'confident_class', 'class_best_score',
             'iou_higher_same', 'iou_higher_other', 'dup_higher_same',
             'cx', 'cy', 'w_rel', 'h_rel', 'log_size_1280', 'log_aspect', 'log_image_long_side'])


def build_features(arrays, classes):
    """-> (X float32 (N, F), names). Rows follow the stored candidate order."""
    names = feature_names(classes)
    n, c = len(arrays['score']), len(classes)
    x = np.zeros((n, len(names)), dtype=np.float64)
    col = {name: k for k, name in enumerate(names)}
    score = arrays['score'].astype(np.float64)
    cls = arrays['category_id'].astype(np.int64)
    probs = arrays['class_scores'].astype(np.float64)
    if probs.shape != (n, c):
        raise ValueError(f'class_scores has shape {probs.shape}, expected {(n, c)}')
    clipped = np.clip(score, EPS, 1 - EPS)
    x[:, col['score']] = score
    x[:, col['logit']] = np.log(clipped / (1 - clipped))
    x[np.arange(n), col[f'is_{classes[0]}'] + cls] = 1.0
    x[:, col[f'query_p_{classes[0]}']:col[f'query_p_{classes[0]}'] + c] = probs
    other = probs.copy()
    other[np.arange(n), cls] = -np.inf
    x[:, col['query_p_other_max']] = other.max(1)
    x[:, col['query_margin']] = probs[np.arange(n), cls] - other.max(1)
    x[:, col['query_top_class']] = (probs.argmax(1) == cls).astype(np.float64)

    sizes = dict(zip(arrays['images'].tolist(), zip(arrays['widths'].tolist(), arrays['heights'].tolist())))
    for image_id, idx in image_groups(arrays['image_id']).items():
        w_img, h_img = sizes[image_id]
        idx = by_score(idx, score)                         # rank 0 = highest score in the image
        k = len(idx)
        boxes = arrays['bbox'][idx].astype(np.float64)
        c_i = cls[idx]
        s_i = score[idx]
        q = arrays['query'][idx]
        x[idx, col['rank_image']] = np.log1p(np.arange(k))
        x[idx, col['confident_image']] = np.log1p((s_i >= CONFIDENT).sum())
        _, q_inverse, q_counts = np.unique(q, return_inverse=True, return_counts=True)
        x[idx, col['query_candidates']] = q_counts[q_inverse]
        same = c_i[:, None] == c_i[None]
        higher = np.tri(k, k, -1, dtype=bool)              # higher[i, j]: j ranks above i
        ious = iou_matrix(boxes, boxes)
        x[idx, col['rank_class']] = np.log1p((same & higher).sum(1))
        x[idx, col['confident_class']] = np.log1p((same & (s_i[None] >= CONFIDENT)).sum(1))
        x[idx, col['class_best_score']] = np.where(same, s_i[None], 0.0).max(1)
        x[idx, col['iou_higher_same']] = np.where(same & higher, ious, 0.0).max(1, initial=0.0)
        x[idx, col['iou_higher_other']] = np.where(~same & higher, ious, 0.0).max(1, initial=0.0)
        x[idx, col['dup_higher_same']] = np.log1p((same & higher & (ious >= MATCH_IOU)).sum(1))
        long_side = max(w_img, h_img)
        x[idx, col['cx']] = (boxes[:, 0] + boxes[:, 2] / 2) / w_img
        x[idx, col['cy']] = (boxes[:, 1] + boxes[:, 3] / 2) / h_img
        x[idx, col['w_rel']] = boxes[:, 2] / w_img
        x[idx, col['h_rel']] = boxes[:, 3] / h_img
        side = np.sqrt(np.maximum(boxes[:, 2] * boxes[:, 3], 0.0)) * SIZE_REFERENCE / long_side
        x[idx, col['log_size_1280']] = np.log1p(side)
        x[idx, col['log_aspect']] = np.log((boxes[:, 2] + 1.0) / (boxes[:, 3] + 1.0))
        x[idx, col['log_image_long_side']] = np.log(long_side)
    if not np.isfinite(x).all():
        raise ValueError('non-finite candidate features')
    return x.astype(np.float32), names
