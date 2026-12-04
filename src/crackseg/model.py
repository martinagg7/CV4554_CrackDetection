"""Thin wrapper around the official OmniCrack30k nnU-Net.

The network, weights and preprocessing are the authors' (package
`omnicrack30k`, https://github.com/ben-z-original/omnicrack30k). This module
only selects which folds to load and returns a boolean mask.
"""

from pathlib import Path

import numpy as np

ALL_FOLDS = (0, 1, 2, 3, 4)


def parse_model_tag(tag: str) -> tuple:
    """`fold_3` -> (3,); `ensemble` -> (0, 1, 2, 3, 4)."""
    if tag == "ensemble":
        return ALL_FOLDS
    if tag.startswith("fold_") and tag[5:].isdigit() and int(tag[5:]) in ALL_FOLDS:
        return (int(tag[5:]),)
    raise ValueError(f"Unknown model tag {tag!r}; use fold_0..fold_4 or ensemble")


class CrackSegmenter:
    """Load the nnU-Net with the given folds and predict crack masks."""

    def __init__(self, model_dir, folds):
        model_dir = Path(model_dir)
        # Check files first: the official class silently downloads the weights
        # from Google Drive when the folder is missing.
        if not (model_dir / "plans.json").is_file():
            raise FileNotFoundError(f"plans.json not found in {model_dir}")
        for fold in folds:
            ckpt = model_dir / f"fold_{fold}" / "checkpoint_final.pth"
            if not ckpt.is_file():
                raise FileNotFoundError(f"Missing checkpoint: {ckpt}")

        from omnicrack30k.inference import OmniCrack30kModel

        self.folds = tuple(folds)
        self._model = OmniCrack30kModel(planpath=model_dir, folds=self.folds,
                                        allow_tqdm=False)
        # Keep the sliding-window aggregation on the CPU: same result, much less
        # GPU memory (large images otherwise spill into shared memory and stall).
        self._model.predictor.perform_everything_on_device = False

    def predict(self, image: np.ndarray) -> tuple:
        """Segment one HxWx3 uint8 image.

        Returns (mask, prob): `mask` is bool (True = crack), `prob` is the
        float32 crack probability (softmax) per pixel.
        """
        softmax, argmax = self._model(image)
        mask = argmax.numpy().astype(bool)
        prob = softmax[1].numpy().astype(np.float32)
        return mask, prob