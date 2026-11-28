"""Comparison figures: original image | authors' mask | our predicted mask."""

from pathlib import Path

import cv2
import numpy as np


def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    """Bool mask -> RGB image with the crack in white on black."""
    gray = mask.astype(np.uint8) * 255
    return np.dstack([gray, gray, gray])


def add_header(panel: np.ndarray, lines: list) -> np.ndarray:
    """Add a white band with text lines above an RGB panel."""
    width = panel.shape[1]
    scale = max(0.5, width / 2400)
    thickness = max(1, int(round(scale * 1.5)))
    line_h = int(32 * scale)
    header = np.full((line_h * len(lines) + int(12 * scale), width, 3), 255, np.uint8)
    for i, text in enumerate(lines):
        cv2.putText(header, text, (int(8 * scale), line_h * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX,
                    scale * 0.8, (0, 0, 0), thickness, cv2.LINE_AA)
    return np.vstack([header, panel])


def triptych(image: np.ndarray, ref_mask: np.ndarray, pred_mask: np.ndarray,
             lines: list) -> np.ndarray:
    """[original | authors' annotation | our prediction] with a text header.

    All three must share the same height and width.
    """
    h, w = image.shape[:2]
    sep = np.full((h, max(4, w // 100), 3), 128, np.uint8)
    body = np.hstack([image, sep, mask_to_rgb(ref_mask), sep, mask_to_rgb(pred_mask)])
    titles = "Left: original image   |   Middle: authors' annotation   |   Right: our prediction"
    return add_header(body, list(lines) + [titles])


def save_rgb(path, image: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise IOError(f"Cannot write figure: {path}")
