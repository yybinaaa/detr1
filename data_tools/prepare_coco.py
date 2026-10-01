#!/usr/bin/env python
"""Validate every image/YOLO label and create COCO annotations, preserving IDs."""

import json
import math
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from project_paths import SERVER_ROOT  # noqa: E402  data lives on the server, not in this repo

ROOT = SERVER_ROOT
DATA = ROOT / "data/weld"
NAMES = ["overlap", "porosity", "slag", "spatter", "undercut", "weld", "luoshuan"]
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def inspect(pair):
    image, label = pair
    with Image.open(image) as im:
        im.load()
        width, height = im.size
        mode = im.mode
    boxes = []
    clipped = 0
    rejected = []
    for no, line in enumerate(label.read_text().splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{label}:{no}: expected 5 fields")
        values = list(map(float, parts))
        cls, cx, cy, bw, bh = values
        if not all(math.isfinite(v) for v in values):
            raise ValueError(f"{label}:{no}: nonfinite value")
        if cls != int(cls) or int(cls) not in range(len(NAMES)):
            raise ValueError(f"{label}:{no}: invalid class {cls}")
        if bw <= 0 or bh <= 0:
            rejected.append(
                {
                    "file": str(label.relative_to(DATA)),
                    "line": no,
                    "values": values,
                    "reason": "nonpositive width or height",
                }
            )
            continue
        if any(v < -1e-5 or v > 1.00001 for v in values[1:]):
            raise ValueError(f"{label}:{no}: invalid normalized box {values}")
        raw = [(cx - bw / 2) * width, (cy - bh / 2) * height, (cx + bw / 2) * width, (cy + bh / 2) * height]
        fixed = [
            max(0, min(width, raw[0])),
            max(0, min(height, raw[1])),
            max(0, min(width, raw[2])),
            max(0, min(height, raw[3])),
        ]
        clipped += int(any(abs(a - b) > 1e-6 for a, b in zip(raw, fixed)))
        x1, y1, x2, y2 = fixed
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"{label}:{no}: zero area after clipping")
        boxes.append(
            {
                "category_id": int(cls),
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "area": (x2 - x1) * (y2 - y1),
                "iscrowd": 0,
            }
        )
    return {"file_name": image.name, "width": width, "height": height}, boxes, clipped, mode, rejected


def main():
    summary = {
        "classes": dict(enumerate(NAMES)),
        "splits": {},
        "note": "Existing val split is used for validation; no independent test split exists.",
    }
    seen = set()
    all_rejected = []
    for split in ("train", "val"):
        paths = sorted((DATA / "images" / split).iterdir())
        images = {p.stem: p for p in paths if p.is_file() and p.suffix.lower() in EXTS}
        labels = {p.stem: p for p in (DATA / "labels" / split).glob("*.txt")}
        assert len(images) == len(paths), "Non-image files or duplicate image stems"
        assert images.keys() == labels.keys(), f"Unpaired files in {split}"
        assert not seen.intersection(images), "Train/validation filename overlap"
        seen.update(images)
        coco = {
            "info": {"description": "Weld detection, original YOLO class IDs 0..6"},
            "licenses": [],
            "images": [],
            "annotations": [],
            "categories": [{"id": i, "name": n, "supercategory": "weld_scene"} for i, n in enumerate(NAMES)],
        }
        counts, modes = Counter(), Counter()
        clipping = 0
        rejected_split = []
        max_boxes = 0
        densest = None
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = pool.map(inspect, [(p, labels[s]) for s, p in images.items()])
            for image_id, (im, boxes, clipped, mode, rejected) in enumerate(results, 1):
                im["id"] = image_id
                rejected_split.extend(rejected)
                coco["images"].append(im)
                modes[mode] += 1
                clipping += clipped
                if len(boxes) > max_boxes:
                    max_boxes, densest = len(boxes), im["file_name"]
                for box in boxes:
                    box.update(id=len(coco["annotations"]) + 1, image_id=image_id)
                    coco["annotations"].append(box)
                    counts[NAMES[box["category_id"]]] += 1
                if image_id % 250 == 0:
                    print(split, "decoded", image_id, flush=True)
        dest = DATA / "annotations" / f"instances_{split}.json"
        temporary = dest.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(coco, ensure_ascii=False), encoding="utf-8")
        temporary.replace(dest)
        all_rejected.extend(rejected_split)
        summary["splits"][split] = {
            "images": len(coco["images"]),
            "boxes": len(coco["annotations"]),
            "excluded_zero_area_boxes": len(rejected_split),
            "class_boxes": dict(counts),
            "max_boxes_per_image": max_boxes,
            "densest_image": densest,
            "boxes_clipped_at_image_boundary": clipping,
            "image_modes": dict(modes),
            "min_width": min(x["width"] for x in coco["images"]),
            "max_width": max(x["width"] for x in coco["images"]),
            "min_height": min(x["height"] for x in coco["images"]),
            "max_height": max(x["height"] for x in coco["images"]),
        }
        print(split, summary["splits"][split], flush=True)
    (ROOT / "reports/dataset_audit.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (ROOT / "reports/excluded_boxes.json").write_text(
        json.dumps(all_rejected, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("DATASET_SUCCESS", flush=True)


if __name__ == "__main__":
    main()
