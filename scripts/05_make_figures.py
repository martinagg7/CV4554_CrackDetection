"""Step 05: TP/FP/FN overlay figures for one model.

For every subset, picks the worst, median and best image by mask IoU (images
with a real crack only) and saves [original | overlay] with the metrics in the
header to figures/validation/<model>/.
By default the model chosen in step 04 is used.
"""

import argparse
import json

import pandas as pd

from crackseg.config import load_config, resolve
from crackseg.data import read_image, read_mask, read_reference, resize_mask
from crackseg.metrics import metrics_from_counts
from crackseg.visualize import comparison_panel, save_rgb

COUNTS = ["n_pixels", "mask_tp", "mask_fp", "mask_fn", "cl_tp", "cl_fp", "cl_fn"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/validation.yaml")
    parser.add_argument("--model", default=None, help="Default: chosen model from step 04")
    parser.add_argument("--subsets", nargs="+", default=None, help="Default: all subsets")
    args = parser.parse_args()

    cfg = load_config(args.config)
    model = args.model
    if model is None:
        with open(resolve(cfg["outputs"]["selection"]), encoding="utf-8") as f:
            model = json.load(f)["chosen_model"]

    df = pd.read_csv(resolve(cfg["outputs"]["per_image"]))
    df = df[(df.model == model) & (df.mask_tp + df.mask_fn > 0)].copy()
    if args.subsets:
        df = df[df.subset.isin(args.subsets)]
    df["iou"] = [metrics_from_counts(r)["iou"] for r in df[COUNTS].to_dict("records")]

    root = resolve(cfg["data_root"])
    split = cfg["split"]
    out_dir = resolve(cfg["outputs"]["figures"]) / model
    pred_dir = resolve(cfg["outputs"]["predictions"]) / model

    for subset, g in df.groupby("subset"):
        g = g.sort_values("iou").reset_index(drop=True)
        picks = {"worst": 0, "median": len(g) // 2, "best": len(g) - 1}
        for label, idx in picks.items():
            if label != "worst" and idx == 0:
                continue  # subset with a single image
            row = g.iloc[idx]
            name = row["image"]
            image = read_image(root / "images" / split / name, "rgb")
            ref = read_reference(root / "annotations" / split / name)
            pred = resize_mask(read_mask(pred_dir / name), ref.shape)
            if image.shape[:2] != ref.shape:
                ref = resize_mask(ref, image.shape[:2])
                pred = resize_mask(pred, image.shape[:2])
            m = metrics_from_counts(row[COUNTS])
            lines = [
                f"{subset} ({row['material']}) | {name} | {model} | {label}",
                f"IoU {100 * m['iou']:.1f}%   Precision {100 * m['precision']:.1f}%   "
                f"Recall {100 * m['recall']:.1f}%   clIoU4px {100 * m['cliou4px']:.1f}%",
            ]
            out = out_dir / f"{subset}_{label}_{name}"
            save_rgb(out, comparison_panel(image, pred, ref, lines))
            print(out)


if __name__ == "__main__":
    main()
