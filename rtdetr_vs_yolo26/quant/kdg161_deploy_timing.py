"""Single-read, threshold-inclusive JPEG routing and exclusive AB/BA timing for #161."""
import io
from pathlib import Path
from time import perf_counter

from PIL import Image

from quant import pipeline
from quant.paired_int8_errors import active
from quant.stage_timing import STAGES


ROUTES = {"B1": 3840, "B2": 3072}
STREAMS = ("default", "pil_draft", "cv2_reduced2", *ROUTES)


def selected_variant(stream, fmt, width, height):
    if stream not in ROUTES:
        return stream
    return "pil_draft" if fmt == "JPEG" and min(width, height) >= ROUTES[stream] else "default"


def header(data):
    with Image.open(io.BytesIO(data)) as image:
        return image.format, *image.size


def prepare(data, info, stream):
    if stream in ROUTES:
        fmt, w, h = header(data)
        if (w, h) != (info["width"], info["height"]):
            raise ValueError(f"Header dimensions differ for {info['id']}")
        stream = selected_variant(stream, fmt, w, h)
    decode, transform, _ = pipeline.steps("rtdetr", stream)
    decoded = decode(data)
    return stream, transform, decoded


def pass_once(backend, root, images, stream, cutoffs, reference=None):
    """Compare timed predictions outside the timer; all reported latencies include actual score filtering."""
    samples, predictions, decisions = [], {}, {}
    for info in images:
        iid = info["id"]
        before = perf_counter()
        data = (root / info["file_name"]).read_bytes()
        after_read = perf_counter()
        selection, transform, decoded = prepare(data, info, stream)
        after_decode = perf_counter()
        tensor, meta, (w, h) = transform(decoded)
        if (w, h) != (info["width"], info["height"]):
            raise ValueError(f"Original dimensions differ for {iid}")
        after_transform = perf_counter()
        raw = backend(tensor)
        after_infer = perf_counter()
        rows = pipeline.postprocess("rtdetr", raw, meta, w, h, iid)
        cuts = cutoffs[iid]
        accepted = [d for d in rows if active(d["score"], cuts[d["category_id"]])]
        after_post = perf_counter()
        times = (before, after_read, after_decode, after_transform, after_infer, after_post)
        samples.append({"image_id": iid, "total": (after_post - before) * 1000, "active_rows": len(accepted),
                        **{stage: 1000 * (end - start) for stage, start, end in zip(STAGES, times, times[1:])}})
        if reference is not None:
            if rows != reference[iid]:
                raise ValueError(f"{stream}: predictions changed during timed passes, image {iid}")
        else:
            predictions[iid] = rows
        decisions[iid] = selection
    return samples, predictions, decisions


def measure_pair(backends, root, images, candidate, cutoffs):
    """backends[arm], cutoffs[arm][image_id][category_id]; one backend per arm or a shared engine."""
    arms = ("default", candidate)
    root = Path(root)
    predictions, by_image, decisions = {}, {}, {}
    for arm in arms:
        first = images[0]
        _, transform, decoded = prepare((root / first["file_name"]).read_bytes(), first, arm)
        tensor = transform(decoded)[0]
        for _ in range(50):
            backends[arm](tensor)
        _, rows, decisions[arm] = pass_once(backends[arm], root, images, arm, cutoffs[arm])
        by_image[arm] = rows
        predictions[arm] = {"ids": list(rows), "results": [d for boxes in rows.values() for d in boxes]}
    rounds = []
    for i in range(4):
        order = arms if i % 2 == 0 else arms[::-1]
        samples = {}
        for arm in order:
            samples[arm], _, routes = pass_once(backends[arm], root, images, arm, cutoffs[arm], by_image[arm])
            if routes != decisions[arm]:
                raise ValueError(f"{arm}: image routes changed during timed passes")
        rounds.append({"round": i+1, "order": list(order), "samples": samples})
    return rounds, predictions, decisions
