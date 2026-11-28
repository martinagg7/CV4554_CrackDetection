"""OmniCrack30k file handling: subsets, materials, images and masks.

Conventions
- Reference masks in OmniCrack30k (annotations/ and centerlines/) store the
  crack as 0 (black) and the background as 255 (white).
- Inside this package every mask is a boolean array with True = crack.
- Predicted masks are written to disk as PNG with crack = 255 (white).
"""

import csv
from pathlib import Path

import cv2
import numpy as np

from crackseg.config import load_config


def subset_from_name(name: str) -> str:
    """Sub-dataset of an image, taken from its file-name prefix.

    `CRACK500_20160222_080933.png` -> `CRACK500`.
    BCL is split by the letter after the prefix: `BCL_s123.png` -> `BCL_s`.
    """
    prefix, _, rest = Path(name).name.partition("_")
    if prefix == "BCL":
        return f"BCL_{rest[:1]}"
    return prefix


def load_material_map(path) -> dict:
    """Map each subset to its material group, from configs/materials.yaml."""
    groups = load_config(path)["groups"]
    mapping = {}
    for material, subsets in groups.items():
        for subset in subsets:
            if subset in mapping:
                raise ValueError(f"Subset {subset} listed in two groups: "
                                 f"{mapping[subset]} and {material}")
            mapping[subset] = material
    return mapping


def list_images(root, split: str) -> list:
    """Sorted image paths of one split (training / validation / test)."""
    folder = Path(root) / "images" / split
    if not folder.is_dir():
        raise FileNotFoundError(f"Image folder not found: {folder}")
    return sorted(folder.glob("*.png"))


def read_image(path, channel_order: str = "rgb") -> np.ndarray:
    """Read an image as an HxWx3 uint8 array.

    Grayscale and RGBA files are converted to 3 channels by OpenCV.
    """
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)  # BGR
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    if channel_order == "rgb":
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if channel_order == "bgr":
        return img
    raise ValueError(f"channel_order must be 'rgb' or 'bgr', got {channel_order!r}")


def _read_gray(path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read mask: {path}")
    return img


def read_reference(path) -> np.ndarray:
    """Read an OmniCrack30k annotation/centerline (crack = black) as bool."""
    return _read_gray(path) < 128


def read_mask(path) -> np.ndarray:
    """Read a predicted mask written by `write_mask` (crack = white) as bool."""
    return _read_gray(path) > 127


def write_mask(path, mask: np.ndarray) -> None:
    """Write a bool mask as PNG (crack = 255).

    Written to a temporary file and renamed, so an interrupted run never
    leaves a half-written mask under the final name.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp_{path.name}")
    if not cv2.imwrite(str(tmp), mask.astype(np.uint8) * 255):
        raise IOError(f"Cannot write mask: {path}")
    tmp.replace(path)


def resize_mask(mask: np.ndarray, shape) -> np.ndarray:
    """Resize a bool mask to `shape` (H, W) with nearest-neighbour."""
    if mask.shape == tuple(shape):
        return mask
    out = cv2.resize(mask.astype(np.uint8), (shape[1], shape[0]),
                     interpolation=cv2.INTER_NEAREST)
    return out.astype(bool)


def read_sample_list(path) -> list:
    """Rows of a sample-list CSV (columns: image, subset, material)."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_rows(path, rows: list, fieldnames: list) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
