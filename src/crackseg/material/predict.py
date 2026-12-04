"""Material of a whole image with the trained classifier, multi-scale voting.

The classifier was trained on OmniCrack30k photos with a fixed field of view.
A new image can be much more zoomed in or out (krkCMd: 37 x 25 mm), and the
whole-image prediction then fails (krkCMd: 64% concrete). Rule used here,
fixed BEFORE looking at any external result and with no tuned parameter:

  views = the whole image + non-overlapping square tiles whose side is
          1/2, 1/4 and 1/8 of the short side (tiles < `min_tile` px skipped)
  p     = mean over views of (mean softmax of the tiles of that view)
  label = argmax p, or 'uncertain' if max p < `min_confidence`

On the existing krkCMd results (k05, absolute tiles 512/1024/2048 px) the
same equal-weight average of views gives 89% concrete vs 64% for the whole
image.
"""

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from crackseg.material.data import build_transforms
from crackseg.material.model import build_model

DEFAULT_FRACTIONS = (1 / 2, 1 / 4, 1 / 8)


class MaterialClassifier:
    def __init__(self, checkpoint, device=None):
        ckpt = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
        self.classes = list(ckpt["classes"])
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = build_model(len(self.classes), ckpt["regime"], pretrained=False)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval().to(self.device)
        self.tf = build_transforms(False, ckpt["crop"])
        self.gray = ckpt["color"] == "gray"

    @torch.no_grad()
    def _probs(self, arrays, batch=64):
        x = []
        for a in arrays:
            pil = Image.fromarray(a)
            pil = pil.convert("L").convert("RGB") if self.gray else pil.convert("RGB")
            x.append(self.tf(pil))
        out = []
        for i in range(0, len(x), batch):
            logits = self.model(torch.stack(x[i:i + batch]).to(self.device))
            out.append(torch.softmax(logits.float(), 1).cpu().numpy())
        return np.concatenate(out)

    def predict(self, image: np.ndarray, fractions=DEFAULT_FRACTIONS, min_tile: int = 224,
                min_confidence: float = 0.0) -> dict:
        """image: HxW or HxWx3 uint8 (RGB). Returns label, confidence, per-class
        probabilities and the probabilities of each view."""
        h, w = image.shape[:2]
        per_view = {"whole": self._probs([image]).mean(0)}
        short = min(h, w)
        for f in fractions:
            n = int(short * f)
            if n < min_tile:
                continue
            tiles = [image[y:y + n, x:x + n]
                     for y in range(0, h - n + 1, n) for x in range(0, w - n + 1, n)]
            per_view[f"tile_1/{round(1 / f)}"] = self._probs(tiles).mean(0)
        p = np.mean(list(per_view.values()), axis=0)
        k = int(p.argmax())
        label = self.classes[k] if p[k] >= min_confidence else "uncertain"
        return {"label": label, "confidence": float(p[k]),
                "probs": {c: float(v) for c, v in zip(self.classes, p)},
                "views": {v: {c: float(x) for c, x in zip(self.classes, pv)}
                          for v, pv in per_view.items()}}
