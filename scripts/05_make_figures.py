"""Step 05: comparison figures for the chosen model.

For every subset, picks the worst, median and best image by clIoU4px (images
with a real crack only) and saves [original | authors' annotation | our
prediction] with the metrics in the header to figures/validation/<model>/.

Run it after choosing the fold from the tables of step 04, e.g.:
    python scripts/05_make_figures.py --model fold_2
"""

import argparse

import pandas as pd

from crackseg.config import load_config, resolve
from crackseg.data import read_image, read_mask, read_reference, resize_mask
from crackseg.metrics import metrics_from_counts
from crackseg.visualize import save_rgb, triptych

COUNTS = ["n_pixels", "mask_tp", "mask_fp", "mask_fn", "cl_tp", "cl_fp", "cl_fn"]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/validation.yaml")
    parser.add_argument("--model", required=True, help="Chosen model, e.g. fold_2")
    parser.add_argument("--subsets", nargs="+", default=None, help="Default: all subsets")
    args = parser.parse_args()

    cfg = load_config(args.config)
    df = pd.read_csv(resolve(cfg["outputs"]["per_image"]))
    if args.model not in set(df.model):
        raise SystemExit(f"No results for {args.model!r}; available: {sorted(set(df.model))}")
    df = df[(df.model == args.model) & (df.cl_tp + df.cl_fn > 0)].copy()
    if args.subsets:
        df = df[df.subset.isin(args.subsets)]
    df["cliou4px"] = [metrics_from_counts(r)["cliou4px"] for r in df[COUNTS].to_dict("records")]

    root = resolve(cfg["data_root"])
    split = cfg["split"]
    out_dir = resolve(cfg["outputs"]["figures"]) / args.model
    pred_dir = resolve(cfg["outputs"]["predictions"]) / args.model

    for subset, g in df.groupby("subset"):
        g = g.sort_values("cliou4px").reset_index(drop=True)
        picks = {"worst": 0, "median": len(g) // 2, "best": len(g) - 1}
        for label, idx in picks.items():
            if label != "worst" and idx == 0:
                continue  # subset with a single image
            row = g.iloc[idx]
            name = row["image"]
            image = read_image(root / "images" / split / name, "rgb")
            shape = image.shape[:2]
            ref = resize_mask(read_reference(root / "annotations" / split / name), shape)
            pred = resize_mask(read_mask(pred_dir / name), shape)
            m = metrics_from_counts(row[COUNTS])
            lines = [
                f"{subset} ({row['material']}) | {name} | {args.model} | {label}",
                f"clIoU4px {100 * m['cliou4px']:.1f}%   clPrecision {100 * m['cl_precision']:.1f}%   "
                f"clRecall {100 * m['cl_recall']:.1f}%",
            ]
            out = out_dir / f"{subset}_{label}_{name}"
            save_rgb(out, triptych(image, ref, pred, lines))
            print(out)


if __name__ == "__main__":
    main()
