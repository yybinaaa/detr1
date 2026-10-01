"""Six-class weld-only COCO dataset shared by all DETR-family models."""

import json
import random

import numpy as np
import torch
import torchvision
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

torchvision.disable_beta_transforms_warning()
from torchvision.transforms import v2 as T  # noqa: E402  (must follow the warning switch)

from project_paths import DATA_ROOT  # noqa: E402

EXPECTED_NAMES = ["overlap", "porosity", "slag", "spatter", "undercut", "weld"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def annotation_file(split):
    return DATA_ROOT / "annotations" / ("instances_" + split + ".json")


def dataset_classes():
    """Class names of the train and val splits; both must equal EXPECTED_NAMES with ids 0..5."""
    names = None
    for split in ["train", "val"]:
        data = json.loads(annotation_file(split).read_text())
        categories = sorted(data["categories"], key=lambda x: x["id"])
        assert [c["id"] for c in categories] == list(range(len(categories)))
        current = [c["name"] for c in categories]
        assert current == EXPECTED_NAMES, current
        if names is None:
            names = current
        else:
            assert current == names
    return names


class WeldDataset(Dataset):
    """Square-resized weld images with normalized cxcywh boxes.

    Training augmentation: RandomPhotometricDistort(p=0.5) and horizontal flip (p=0.5).
    RT-DETR expects 0-1 input (normalize=False); the other models use ImageNet normalization.
    """

    def __init__(self, split, size, training, normalize=True):
        self.split = split
        self.size = size
        self.training = training
        self.normalize = normalize
        self.root = DATA_ROOT / "images" / split
        self.ann_file = annotation_file(split)
        data = json.loads(self.ann_file.read_text())
        self.names = dataset_classes()
        category_ids = [c["id"] for c in sorted(data["categories"], key=lambda c: c["id"])]
        assert category_ids == list(range(len(self.names)))
        self.images = data["images"]
        self.annotations = {}
        for ann in data["annotations"]:
            self.annotations.setdefault(ann["image_id"], []).append(ann)
        self.photo = T.RandomPhotometricDistort(p=0.5)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        info = self.images[index]
        w, h = info["width"], info["height"]
        with Image.open(self.root / info["file_name"]) as src:
            im = src.convert("RGB").resize((self.size, self.size), Image.Resampling.BILINEAR)

        anns = self.annotations.get(info["id"], [])
        boxes = torch.tensor([a["bbox"] for a in anns], dtype=torch.float32).reshape(-1, 4)
        if len(boxes):
            boxes[:, :2] += boxes[:, 2:] / 2  # xywh -> cxcywh
            boxes /= torch.tensor([w, h, w, h], dtype=torch.float32)

        if self.training:
            im = self.photo(im)
            if random.random() < 0.5:
                im = TF.hflip(im)
                boxes[:, 0] = 1 - boxes[:, 0]

        image = TF.to_tensor(im)
        if self.normalize:
            image = TF.normalize(image, IMAGENET_MEAN, IMAGENET_STD)

        target = {
            "boxes": boxes,
            "labels": torch.tensor([a["category_id"] for a in anns], dtype=torch.int64),
            "image_id": torch.tensor(info["id"]),
            "orig_size": torch.tensor([h, w]),
            "size": torch.tensor([self.size, self.size]),
            "area": torch.tensor([a["area"] for a in anns], dtype=torch.float32),
            "iscrowd": torch.tensor([a.get("iscrowd", 0) for a in anns], dtype=torch.int64),
        }
        return image, target


def collate(batch):
    images, targets = zip(*batch)
    return torch.stack(images), list(targets)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)
