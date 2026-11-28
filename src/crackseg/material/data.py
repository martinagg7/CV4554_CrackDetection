"""Data for the material classifier: split building, dataset and transforms."""

import random
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision.transforms import v2

from crackseg.data import list_images, subset_from_name

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SPLIT_FIELDS = ["image", "folder", "source", "class", "set"]


def build_split(root, source_splits, classes: dict, max_per_class, train_frac: float,
                val_frac: float, seed: int, holdout_sources=()) -> list:
    """Assign every usable image to train / val / test / holdout.

    - Images from `holdout_sources` all go to 'holdout' (never trained on).
    - The rest of each class is capped at `max_per_class` (random, seeded) and
      split train/val/test by the given fractions.
    Returns rows with keys SPLIT_FIELDS.
    """
    source_to_class = {s: c for c, sources in classes.items() for s in sources}
    pool = defaultdict(list)
    for folder in source_splits:
        for path in list_images(root, folder):
            source = subset_from_name(path.name)
            if source in source_to_class:
                pool[source_to_class[source]].append(
                    {"image": path.name, "folder": folder, "source": source,
                     "class": source_to_class[source]})

    rng = random.Random(seed)
    rows = []
    for cls in classes:
        items = sorted(pool[cls], key=lambda r: (r["folder"], r["image"]))
        hold = [dict(r, set="holdout") for r in items if r["source"] in holdout_sources]
        rest = [r for r in items if r["source"] not in holdout_sources]
        if max_per_class is not None and len(rest) > max_per_class:
            rest = rng.sample(rest, max_per_class)
        rest = sorted(rest, key=lambda r: (r["folder"], r["image"]))
        rng.shuffle(rest)
        n_train = round(len(rest) * train_frac)
        n_val = round(len(rest) * val_frac)
        for i, r in enumerate(rest):
            r["set"] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
        rows += rest + hold
    return rows


def build_transforms(train: bool, crop: int = 224):
    """Train: random crops + augmentation that hides each dataset's 'signature'
    (image size, brightness, sharpness, compression). Eval: fixed centre crop."""
    end = [v2.ToDtype(torch.float32, scale=True), v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if train:
        return v2.Compose([
            v2.ToImage(),
            v2.RandomResizedCrop(crop, scale=(0.08, 1.0), antialias=True),
            v2.RandomHorizontalFlip(),
            v2.RandomVerticalFlip(),
            v2.RandomChoice([v2.RandomRotation((a, a)) for a in (0, 90, 180, 270)]),
            v2.ColorJitter(brightness=0.3, contrast=0.3),
            v2.RandomApply([v2.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.3),
            v2.RandomApply([v2.JPEG((40, 95))], p=0.3),
            *end,
        ])
    return v2.Compose([
        v2.ToImage(),
        v2.Resize(int(round(crop * 256 / 224)), antialias=True),
        v2.CenterCrop(crop),
        *end,
    ])


class MaterialDataset(Dataset):
    """Images of the split rows with their class index.

    color='gray': converted to grayscale and repeated on 3 channels (ResNet
    expects 3), so colour cannot be used as a shortcut.
    """

    def __init__(self, rows: list, root, class_names: list, transform, color: str = "gray"):
        if color not in ("gray", "rgb"):
            raise ValueError(f"color must be 'gray' or 'rgb', got {color!r}")
        self.rows = rows
        self.root = Path(root)
        self.index = {c: i for i, c in enumerate(class_names)}
        self.transform = transform
        self.color = color

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        img = Image.open(self.root / "images" / row["folder"] / row["image"])
        img = img.convert("L").convert("RGB") if self.color == "gray" else img.convert("RGB")
        return self.transform(img), self.index[row["class"]]


def balanced_sampler(rows: list, num_samples: int, seed: int = 0) -> WeightedRandomSampler:
    """Sampler that draws every class with the same probability (with
    replacement): small classes are repeated, each time with new augmentation."""
    counts = defaultdict(int)
    for r in rows:
        counts[r["class"]] += 1
    weights = torch.tensor([1.0 / counts[r["class"]] for r in rows], dtype=torch.double)
    gen = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(weights, num_samples=num_samples, replacement=True, generator=gen)
