import datetime
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from project_paths import SERVER_ROOT  # noqa: E402  data lives on the server, not in this repo

ROOT = SERVER_ROOT
SOURCE = ROOT / "data/weld"
TARGETS = {"weld_only": {i: i for i in range(6)}, "bolts_only": {6: 0}}
CLASSES = {
    "weld_only": ["overlap", "porosity", "slag", "spatter", "undercut", "weld"],
    "bolts_only": ["luoshuan"],
}
report = {
    "generated_at": datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
    "source": str(SOURCE),
    "storage": "Hardlinks for unchanged image bytes; independent label and COCO annotation files",
    "datasets": {},
}


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(4194304), b""):
            h.update(b)
    return h.hexdigest()


source = {s: json.loads((SOURCE / f"annotations/instances_{s}.json").read_text()) for s in ["train", "val"]}
for dataset, mapping in TARGETS.items():
    dest = ROOT / "data" / dataset
    if dest.exists():
        raise RuntimeError(f"Refusing to overwrite existing dataset: {dest}")
    for directory in ["images/train", "images/val", "labels/train", "labels/val", "annotations"]:
        (dest / directory).mkdir(parents=True, exist_ok=True)
    record = {
        "path": str(dest),
        "classes": CLASSES[dataset],
        "num_classes": len(CLASSES[dataset]),
        "splits": {},
    }
    split_hashes = {}
    for split, d in source.items():
        byimage = defaultdict(list)
        for a in d["annotations"]:
            byimage[a["image_id"]].append(a)
        selected = []
        annotations = []
        hashes = {}
        counts = Counter()
        class_images = defaultdict(set)
        for img in d["images"]:
            all_anns = byimage[img["id"]]
            chosen = [a for a in all_anns if a["category_id"] in mapping]
            if not chosen:
                continue
            other = [a for a in all_anns if a["category_id"] not in mapping]
            assert not other, ("Mixed welding/bolt image requires explicit handling", img["file_name"])
            src = SOURCE / "images" / split / img["file_name"]
            dst = dest / "images" / split / img["file_name"]
            assert src.is_file()
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(src, dst)
            with Image.open(src) as image:
                assert image.size == (img["width"], img["height"]), (
                    src,
                    image.size,
                    img["width"],
                    img["height"],
                )
            digest = sha(src)
            hashes[img["file_name"]] = digest
            selected.append(img)
            lines = []
            for a in chosen:
                category = mapping[a["category_id"]]
                x, y, w, h = a["bbox"]
                W, H = img["width"], img["height"]
                assert (
                    w > 0 and h > 0 and x >= -1e-6 and y >= -1e-6 and x + w <= W + 1e-6 and y + h <= H + 1e-6
                ), (img["file_name"], a["bbox"])
                box = [(x + w / 2) / W, (y + h / 2) / H, w / W, h / H]
                assert all(0 <= v <= 1 for v in box)
                lines.append(str(category) + " " + " ".join(format(v, ".10f") for v in box))
                annotations.append({**a, "category_id": category})
                counts[category] += 1
                class_images[category].add(img["id"])
            label = dest / "labels" / split / Path(img["file_name"]).with_suffix(".txt")
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text("\n".join(lines) + "\n")
        new = {k: v for k, v in d.items() if k not in ["images", "annotations", "categories"]}
        new.update(
            images=selected,
            annotations=annotations,
            categories=[
                {"id": i, "name": name, "supercategory": dataset} for i, name in enumerate(CLASSES[dataset])
            ],
        )
        (dest / f"annotations/instances_{split}.json").write_text(json.dumps(new, ensure_ascii=False))
        record["splits"][split] = {
            "images": len(selected),
            "boxes": len(annotations),
            "boxes_per_class": {CLASSES[dataset][i]: counts[i] for i in mapping.values()},
            "images_per_class": {CLASSES[dataset][i]: len(class_images[i]) for i in mapping.values()},
            "annotation_sha256": sha(dest / f"annotations/instances_{split}.json"),
        }
        split_hashes[split] = hashes
        print("SPLIT_READY", dataset, split, len(selected), len(annotations), flush=True)
    duplicates = set(split_hashes["train"].values()) & set(split_hashes["val"].values())
    record["exact_train_val_duplicate_images"] = len(duplicates)
    record["duplicate_train_files"] = [n for n, h in split_hashes["train"].items() if h in duplicates]
    record["duplicate_val_files"] = [n for n, h in split_hashes["val"].items() if h in duplicates]
    (dest / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(dest),
                "train": "images/train",
                "val": "images/val",
                "nc": len(CLASSES[dataset]),
                "names": dict(enumerate(CLASSES[dataset])),
            },
            allow_unicode=True,
            sort_keys=False,
        )
    )
    (dest / "image_sha256.json").write_text(json.dumps(split_hashes, indent=2))
    (dest / "dataset_manifest.json").write_text(json.dumps(record, ensure_ascii=False, indent=2))
    report["datasets"][dataset] = record
(root_report := ROOT / "reports/weld_only").mkdir(exist_ok=True)
(root_report / "dataset_split_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
print("DATASETS_READY", json.dumps(report, ensure_ascii=False), flush=True)
