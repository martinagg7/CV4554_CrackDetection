"""krkCMd step 07: combine the x2 and x4 masks for wide cracks.

Why: at x2 (7.94 um/px) the model handles cracks up to ~25-30 px, i.e.
~200-250 um; wider cracks look like dark blobs and come out in pieces. At x4
(15.9 um/px) wide cracks are found, but thin ones are drawn too wide.

Rule (uses only the images, never the operator's widths):
  1. In the x4 mask, the local crack width is 2 x the distance from the
     crack centre to its edge (distance transform).
  2. Where that width is larger than T, the crack is "wide": inside that
     region (the wide core grown by T/2) the x4 mask is used.
  3. Everywhere else the x2 mask is kept.

T is chosen on the CALIBRATION series only (lowest mean of the per-bin MAE
against MANwidth, all their points), then checked on the TEST series.
Widths are read along the operator's lines, as in k02.

Outputs:
  results/krkcmd/combine_widths.csv    width per point for x2, x4 and each T
  results/krkcmd/combine_summary.csv   per split, method and width bin:
                                       missed %, MAE, median AE, bias
With --write T: combined masks in results/predictions/krkcmd_combined/
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates

from crackseg.config import load_config, resolve
from crackseg.data import write_mask
from crackseg.krkcmd import PIXEL_UM, crack_run_width, line_points

BINS = ["0", "0-100", "100-250", ">250"]


def combine(m2, m4, t_um, dist=None):
    """x2 mask, with x4 used inside regions where x4 sees a crack wider than t_um."""
    if dist is None:
        dist = cv2.distanceTransform(m4.astype(np.uint8), cv2.DIST_L2, 5)
    half = t_um / 2 / PIXEL_UM
    core = (dist > half).astype(np.uint8)
    if not core.any():
        return m2
    r = int(np.ceil(half)) + 4
    region = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    return (m2 & ~region) | (m4 & region)


def widths_along(mask, rows):
    m = mask.astype(np.uint8)
    out = []
    for r in rows:
        line = (r["x1"], r["y1"], r["x2"], r["y2"])
        xs, ys = line_points(line)
        prof = map_coordinates(m, [ys, xs], order=0, mode="nearest") > 0
        step = np.hypot(line[2] - line[0], line[3] - line[1]) / (len(xs) - 1)
        out.append(round(crack_run_width(prof, step) * PIXEL_UM, 2))
    return out


def process(job):
    key, rows, dir2, dir4, ts = job
    series, fi, stage = key
    name = f"{series}/{series}_Image{fi}_stage{stage}.png"
    m2 = cv2.imread(str(dir2 / name), cv2.IMREAD_GRAYSCALE) > 0
    m4 = cv2.imread(str(dir4 / name), cv2.IMREAD_GRAYSCALE) > 0
    dist = cv2.distanceTransform(m4.astype(np.uint8), cv2.DIST_L2, 5)
    res = {"w_x2": widths_along(m2, rows), "w_x4": widths_along(m4, rows)}
    for t in ts:
        res[f"w_T{t}"] = widths_along(combine(m2, m4, t, dist), rows)
    return [{"idx": r["idx"], **{k: v[i] for k, v in res.items()}} for i, r in enumerate(rows)]


def width_bin(v):
    return "0" if v == 0 else "0-100" if v <= 100 else "100-250" if v <= 250 else ">250"


def summarize(df, methods):
    rows = []
    for split, d in df.groupby("split"):
        for m in methods:
            for b in BINS:
                x = d[d["bin"] == b]
                err = x[m] - x["man_um"]
                rows.append({"split": split, "method": m, "bin": b, "n": len(x),
                             "missed_pct": 100 * ((x[m] == 0) & (x["man_um"] > 0)).mean() if b != "0" else np.nan,
                             "mae": err.abs().mean(), "median_ae": err.abs().median(), "bias": err.mean()})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/krkcmd.yaml")
    parser.add_argument("--x4", default="results/predictions/krkcmd_x4")
    parser.add_argument("--thresholds", type=int, nargs="+", default=[150, 200, 250, 300, 350])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--write", type=int, default=None, help="Write combined masks with this T")
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = cfg["outputs"]
    dir2, dir4 = resolve(out["masks"]), resolve(args.x4)

    if args.write is not None:
        dest = resolve("results/predictions/krkcmd_combined")
        for p2 in sorted(dir2.glob("*/*.png")):
            m2 = cv2.imread(str(p2), cv2.IMREAD_GRAYSCALE) > 0
            m4 = cv2.imread(str(dir4 / p2.parent.name / p2.name), cv2.IMREAD_GRAYSCALE) > 0
            write_mask(dest / p2.parent.name / p2.name, combine(m2, m4, args.write))
        print(f"combined masks (T={args.write} um) -> {dest}")
        return

    pts = pd.read_csv(resolve(out["points"]))
    pts = pts[pts["profile_err"] <= 5].reset_index(drop=True)
    pts["idx"] = pts.index
    split_of = {s: "calibration" for s in cfg["calibration_series"]}
    split_of.update({s: "test" for s in cfg["test_series"]})
    pts["split"] = pts["series"].map(split_of)
    pts["bin"] = pts["man_um"].apply(width_bin)

    jobs = [(key, g[["idx", "x1", "y1", "x2", "y2"]].to_dict("records"), dir2, dir4, args.thresholds)
            for key, g in pts.groupby(["series", "file_image", "stage"])]
    res = []
    with ProcessPoolExecutor(args.workers) as ex:
        for i, r in enumerate(ex.map(process, jobs), 1):
            res += r
            if i % 36 == 0:
                print(f"{i}/{len(jobs)} images", flush=True)
    df = pts.merge(pd.DataFrame(res), on="idx")
    methods = ["w_x2", "w_x4"] + [f"w_T{t}" for t in args.thresholds]
    df.to_csv(resolve(out["tables_dir"]) / "combine_widths.csv", index=False)

    s = summarize(df, methods)
    s.round(2).to_csv(resolve(out["tables_dir"]) / "combine_summary.csv", index=False)
    score = s.groupby(["split", "method"])["mae"].mean().unstack(0)
    best = score["calibration"].idxmin()
    pd.set_option("display.width", 200)
    print("\nMean of per-bin MAE (um):")
    print(score.reindex(methods).round(1).to_string())
    for split in ("calibration", "test"):
        d = s[s["split"] == split]
        for col in ("missed_pct", "mae", "bias"):
            t = d.pivot(index="method", columns="bin", values=col)[BINS].reindex(methods)
            print(f"\n{split}: {col}")
            print(t.round(1).to_string())
    print(f"\nChosen on calibration: {best}")


if __name__ == "__main__":
    main()
