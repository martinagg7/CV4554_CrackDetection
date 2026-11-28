"""krkCMd step 06: one figure per scan and stage to inspect the masks.

For every mask written by k04_predict_masks.py, saves
  [original scan | mask (white = crack) | mask painted in red over the scan]
downscaled to `--width` px per panel (JPEG), in
  figures/krkcmd/masks/<series>/<series>_Image<file>_stage<k>.jpg
The masks themselves stay at full resolution (1 px = 3.96875 um); only the
figure is reduced.
"""

import argparse

import cv2
import numpy as np

from crackseg.config import load_config, resolve
from crackseg.krkcmd import open_stage
from crackseg.visualize import add_header


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/krkcmd.yaml")
    parser.add_argument("--width", type=int, default=1000, help="Width of each panel (px)")
    parser.add_argument("--quality", type=int, default=82, help="JPEG quality")
    parser.add_argument("--masks", default=None, help="Mask folder (default: outputs.masks)")
    parser.add_argument("--out", default=None, help="Figure folder (default: figures/krkcmd/masks)")
    parser.add_argument("--label", default="", help="Text added to the header, e.g. 'x2 + x4'")
    args = parser.parse_args()
    cfg = load_config(args.config)
    root, out = resolve(cfg["data_root"]), cfg["outputs"]
    mask_dir = resolve(args.masks or out["masks"])
    fig_dir = resolve(args.out) if args.out else resolve(out["figures"]) / "masks"

    masks = sorted(mask_dir.glob("*/*_stage*.png"))
    print(f"masks {len(masks)}")
    for i, mpath in enumerate(masks, 1):
        series = mpath.parent.name
        tif_stem, stage = mpath.stem.rsplit("_stage", 1)
        img = np.ascontiguousarray(open_stage(root / "images" / series / f"{tif_stem}.tif", int(stage)))
        mask = cv2.imread(str(mpath), cv2.IMREAD_GRAYSCALE) > 0
        if mask.shape != img.shape[:2]:
            raise SystemExit(f"Size mismatch {mpath.name}: mask {mask.shape} vs scan {img.shape[:2]}")

        h, w = mask.shape
        size = (args.width, round(args.width * h / w))
        small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        # Downscale the mask as a fraction of crack pixels, so thin cracks stay visible.
        frac = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA)
        mask_small = frac > 0.1
        painted = small.copy()
        painted[mask_small] = (0.3 * painted[mask_small] + 0.7 * np.array([230, 0, 0])).astype(np.uint8)
        sep = np.full((size[1], 10, 3), 128, np.uint8)
        body = np.hstack([small, sep, np.repeat((mask_small * 255).astype(np.uint8)[..., None], 3, 2),
                          sep, painted])
        fig = add_header(body, [
            f"krkCMd {series}  {tif_stem.split('_')[-1]}  stage {stage}  {args.label}  scan {w} x {h} px "
            f"(1 px = 3.97 um), shown reduced; crack = {100 * mask.mean():.2f}% of the scan",
            "Left: original scan   |   Middle: mask (white = crack)   |   Right: crack painted on the scan",
        ])
        dest = fig_dir / series / f"{mpath.stem}.jpg"
        dest.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dest), cv2.cvtColor(fig, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, args.quality])
        if i % 20 == 0 or i == len(masks):
            print(f"{i}/{len(masks)}  {dest.name}", flush=True)


if __name__ == "__main__":
    main()
