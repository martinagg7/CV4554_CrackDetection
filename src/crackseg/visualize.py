"""Overlay figures: TP in green, FP in red, FN in blue."""

from pathlib import Path

import cv2
import numpy as np

# RGB colours
COLORS = {
    "tp": (0, 200, 0),     # crack found
    "fp": (230, 0, 0),     # predicted crack where there is none (too much)
    "fn": (0, 90, 255),    # real crack missed (too little)
}
LEGEND = "green = TP (correct)   red = FP (extra)   blue = FN (missed)"


def overlay_errors(image: np.ndarray, pred: np.ndarray, ref: np.ndarray,
                   alpha: float = 0.7) -> np.ndarray:
    """Colour TP / FP / FN pixels on top of an RGB image."""
    out = image.astype(np.float32).copy()
    regions = {"tp": pred & ref, "fp": pred & ~ref, "fn": ~pred & ref}
    for key, region in regions.items():
        out[region] = (1 - alpha) * out[region] + alpha * np.array(COLORS[key], np.float32)
    return out.clip(0, 255).astype(np.uint8)


def add_header(panel: np.ndarray, lines: list) -> np.ndarray:
    """Add a white band with text lines above an RGB panel."""
    width = panel.shape[1]
    scale = max(0.5, width / 1600)
    thickness = max(1, int(round(scale * 1.5)))
    line_h = int(32 * scale)
    header = np.full((line_h * len(lines) + int(12 * scale), width, 3), 255, np.uint8)
    for i, text in enumerate(lines):
        cv2.putText(header, text, (int(8 * scale), line_h * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX,
                    scale * 0.8, (0, 0, 0), thickness, cv2.LINE_AA)
    return np.vstack([header, panel])


def comparison_panel(image: np.ndarray, pred: np.ndarray, ref: np.ndarray,
                     lines: list) -> np.ndarray:
    """[original | TP/FP/FN overlay] side by side, with a text header."""
    sep = np.full((image.shape[0], max(4, image.shape[1] // 100), 3), 255, np.uint8)
    body = np.hstack([image, sep, overlay_errors(image, pred, ref)])
    return add_header(body, list(lines) + [LEGEND])


def save_rgb(path, image: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise IOError(f"Cannot write figure: {path}")
