"""External images: one 4-panel figure per image.

  [original | mask (black and white) | mask over the image | width over the image]
with the predicted surface material in the title.

Uses the final models (configs/pipeline.yaml): nnU-Net fold 1 for the mask,
the ResNet-18 classifier with multi-scale voting for the material, and the
width measurement of crackseg.width (skeleton + perpendicular, sub-pixel).

Folders (defaults):
  figures/external_data/original_images/   input images
  figures/external_data/results/           <name>_result.png (4-panel figure) + summary.csv

  python scripts/x01_external_figures.py
  python scripts/x01_external_figures.py --mm-per-px 0.05   # widths in mm
  python scripts/x01_external_figures.py --scale 2          # very zoomed-in images
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from crackseg.config import load_config, resolve
from crackseg.data import read_image
from crackseg.width import measure_widths, remove_small, summarize

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def segment(model, image, scale, threshold):
    """Mask at full size; with scale > 1 the model sees a reduced image."""
    h, w = image.shape[:2]
    small = image if scale == 1 else cv2.resize(image, (round(w / scale), round(h / scale)),
                                                interpolation=cv2.INTER_AREA)
    _, prob = model.predict(small)
    if scale != 1:
        prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
    return prob >= threshold


def make_figure(path, image, mask, meas, material, mm_per_px, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h, w = mask.shape
    over = image.copy()
    over[mask] = (0.35 * over[mask] + 0.65 * np.array([230, 0, 0])).astype(np.uint8)
    faded = (0.55 * image + 0.45 * 255).astype(np.uint8)          # lighter image under the widths

    fig, ax = plt.subplots(1, 4, figsize=(22, 5.5 * h / w + 1.0))
    ax[0].imshow(image); ax[0].set_title("Original image")
    ax[1].imshow(mask, cmap="gray", vmin=0, vmax=1); ax[1].set_title("Mask (white = crack)")
    ax[2].imshow(over); ax[2].set_title("Mask over the image")
    ax[3].imshow(faded); ax[3].set_title("Width along the crack")
    if len(meas["width_px"]):
        k, unit = (mm_per_px, "mm") if mm_per_px else (1.0, "px")
        sc = ax[3].scatter(meas["x"], meas["y"], c=meas["width_px"] * k, s=3, cmap="plasma")
        fig.colorbar(sc, ax=ax[3], fraction=0.046, pad=0.02, label=f"width ({unit})")
    for a in ax:
        a.set_axis_off()
    conf = material.get("confidence")
    conf_txt = f" ({100 * conf:.0f}%)" if conf is not None else ""
    fig.suptitle(f"{name}   |   Model prediction (surface): {material['label']}{conf_txt}",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", nargs="?", default="figures/external_data/original_images",
                        help="Folder with the input images")
    parser.add_argument("--out", default="figures/external_data/results", help="Output folder")
    parser.add_argument("--config", default="configs/pipeline.yaml")
    parser.add_argument("--scale", type=float, default=1.0, help="Downscale for the model (krkCMd: 2)")
    parser.add_argument("--mm-per-px", type=float, default=None, help="Pixel size; widths in mm")
    args = parser.parse_args()
    cfg = load_config(args.config)
    folder = Path(args.folder)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in folder.iterdir()
                    if p.suffix.lower() in IMAGE_EXT and not p.stem.endswith(("_result", "_mask")))
    print(f"images: {len(images)}")

    from crackseg.material.predict import MaterialClassifier
    from crackseg.model import CrackSegmenter, parse_model_tag
    model = CrackSegmenter(resolve(cfg["model_dir"]), parse_model_tag(cfg["model"]))
    classifier = MaterialClassifier(resolve(cfg["material_checkpoint"]))
    wcfg = cfg["width"]

    rows = []
    for p in images:
        image = read_image(p, cfg["channel_order"])
        mask = remove_small(segment(model, image, args.scale, cfg["threshold"]), wcfg["min_area_px"])
        meas = measure_widths(mask, min_radius=wcfg["min_radius_px"], radius_factor=wcfg["radius_factor"],
                              max_half_width=wcfg["max_half_width_px"], min_area=0,
                              fill_unmeasured=wcfg.get("fill_unmeasured", True))
        material = classifier.predict(image, fractions=cfg.get("material_tile_fractions", (0.5, 0.25, 0.125)),
                                      min_confidence=cfg.get("min_material_confidence", 0.5))
        make_figure(out / f"{p.stem}_result.png", image, mask, meas, material, args.mm_per_px, p.stem)
        s = summarize(meas["width_px"])
        k, unit = (args.mm_per_px, "mm") if args.mm_per_px else (1.0, "px")
        rows.append({"image": p.name, "material": material["label"],
                     "material_conf": round(material["confidence"], 3) if material.get("confidence") else None,
                     "crack_pct": round(100 * float(mask.mean()), 2),
                     "width_median": round(s["median"] * k, 4) if s["n"] else None,
                     "width_p95": round(s["p95"] * k, 4) if s["n"] else None,
                     "width_max": round(s["max"] * k, 4) if s["n"] else None, "unit": unit})
        print(f"{p.name}: material={material['label']} crack={rows[-1]['crack_pct']}% "
              f"width p95={rows[-1]['width_p95']} {unit}")
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
