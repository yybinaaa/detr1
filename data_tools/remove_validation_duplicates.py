"""Exclude validation images whose exact bytes also occur in training.

Only cross-split duplicates are filtered. Training samples and duplicates within
one split are retained, matching the welding experiment. Removed files and the
original metadata are preserved under excluded_validation_duplicates/.
"""

import argparse
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def child(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes dataset directory: {relative}")
    return path


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def filter_dataset(root, apply=False):
    root = root.resolve(strict=True)
    documents, hashes = {}, {}
    for split in ("train", "val"):
        documents[split] = json.loads(
            (root / f"annotations/instances_{split}.json").read_text(encoding="utf-8")
        )
        hashes[split] = {
            item["file_name"]: sha256(child(root / "images" / split, item["file_name"]))
            for item in documents[split]["images"]
        }

    train_hashes = set(hashes["train"].values())
    excluded = [
        item for item in documents["val"]["images"] if hashes["val"][item["file_name"]] in train_hashes
    ]
    summary = {
        "training_images": len(documents["train"]["images"]),
        "validation_images_before": len(documents["val"]["images"]),
        "excluded_validation_images": len(excluded),
        "validation_images_after": len(documents["val"]["images"]) - len(excluded),
        "applied": False,
    }
    if not apply or not excluded:
        return summary

    excluded_ids = {item["id"] for item in excluded}
    filtered = dict(documents["val"])
    filtered["images"] = [item for item in filtered["images"] if item["id"] not in excluded_ids]
    filtered["annotations"] = [
        item for item in filtered["annotations"] if item["image_id"] not in excluded_ids
    ]
    manifest_path = root / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    excluded_root = child(root, "excluded_validation_duplicates")
    moves = []
    for item in excluded:
        filename = Path(item["file_name"])
        for kind, relative in (("images", filename), ("labels", filename.with_suffix(".txt"))):
            source = child(root / kind / "val", relative)
            destination = child(excluded_root / kind, relative)
            if not source.is_file():
                raise FileNotFoundError(source)
            if destination.exists():
                raise FileExistsError(destination)
            moves.append((source, destination))
    backups = [root / "annotations/instances_val.json", manifest_path, root / "image_sha256.json"]
    for path in backups:
        if (excluded_root / path.name).exists():
            raise FileExistsError(excluded_root / path.name)

    excluded_root.mkdir(parents=True, exist_ok=True)
    for path in backups:
        if path.is_file():
            shutil.copy2(path, excluded_root / path.name)
    for source, destination in moves:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))

    annotation_path = root / "annotations/instances_val.json"
    write_json(annotation_path, filtered)
    counts = Counter()
    class_images = defaultdict(set)
    categories = {item["id"]: item["name"] for item in filtered["categories"]}
    for item in filtered["annotations"]:
        counts[item["category_id"]] += 1
        class_images[item["category_id"]].add(item["image_id"])
    manifest["splits"]["val"] = {
        "images": len(filtered["images"]),
        "boxes": len(filtered["annotations"]),
        "boxes_per_class": {name: counts[key] for key, name in categories.items()},
        "images_per_class": {name: len(class_images[key]) for key, name in categories.items()},
        "annotation_sha256": sha256(annotation_path),
    }
    removed_names = {item["file_name"] for item in excluded}
    hashes["val"] = {name: digest for name, digest in hashes["val"].items() if name not in removed_names}
    remaining_overlap = train_hashes & set(hashes["val"].values())
    manifest["exact_train_val_duplicate_images_after_filter"] = len(remaining_overlap)
    manifest["excluded_validation_duplicate_files"] = sorted(removed_names)
    write_json(root / "image_sha256.json", hashes)
    write_json(manifest_path, manifest)
    summary["applied"] = True
    summary["excluded_files"] = sorted(removed_names)
    write_json(excluded_root / "filter_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--apply", action="store_true", help="Move duplicates and update metadata; otherwise preview only"
    )
    args = parser.parse_args()
    print(json.dumps(filter_dataset(args.dataset, args.apply), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
