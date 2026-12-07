"""Step 06: width measured on the predicted mask vs on the reference annotation.

OmniCrack30k has no physical widths, but its annotations are pixel masks, so
the SAME width code (crackseg.width.measure_widths) can be run on the
reference and on the prediction and compared point by point, in pixels:

  for every measured point of the reference skeleton, the nearest measured
  point of the predicted skeleton within `tolerance_px` is its match;
  no match -> counted as missed.

This isolates the error that comes from the segmentation (the width code
itself is checked separately on synthetic cracks, tests/test_width.py).
Note: some subsets draw cracks with a fixed thickness (UAV75, TopoDS,
CrackTree260 ~1 px); their reference "width" is not a real width, so they are
reported but flagged `thin_reference` and left out of the pooled numbers.

Outputs:
  results/metrics/<split>_width_agreement.csv          per subset / material / pooled
  results/metrics/<split>_width_agreement_points.csv   matched points (sampled)
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from tqdm import tqdm

from crackseg.config import load_config, resolve
from crackseg.data import read_mask, read_reference, read_sample_list, resize_mask
from crackseg.width import measure_widths

THIN_REFERENCE = {"UAV75", "TopoDS", "CrackTree260"}
MAX_POINTS_PER_IMAGE = 200   # sampled points kept for the points CSV


def one(row, ref_root, split, pred_dir, tol):
    ref = read_reference(ref_root / "annotations" / split / row["image"])
    pred = resize_mask(read_mask(pred_dir / row["image"]), ref.shape)
    r = measure_widths(ref, max_half_width=60)
    p = measure_widths(pred, max_half_width=60)
    n_ref = len(r["width_px"])
    out = {"image": row["image"], "subset": row["subset"], "material": row["material"],
           "n_ref": n_ref, "n_matched": 0, "pts": []}
    if n_ref == 0:
        return out
    if len(p["width_px"]) == 0:
        return out
    d, j = cKDTree(np.column_stack([p["x"], p["y"]])).query(np.column_stack([r["x"], r["y"]]))
    ok = d <= tol
    out["n_matched"] = int(ok.sum())
    wr, wp = r["width_px"][ok], p["width_px"][j[ok]]
    rng = np.random.default_rng(0)
    keep = rng.choice(len(wr), min(len(wr), MAX_POINTS_PER_IMAGE), replace=False) if len(wr) else []
    out["pts"] = [(float(wr[k]), float(wp[k])) for k in keep]
    out["sum_ref"], out["sum_pred"] = float(wr.sum()), float(wp.sum())
    out["sum_abs"], out["sum_err"] = float(np.abs(wp - wr).sum()), float((wp - wr).sum())
    out["med_ref"] = float(np.median(wr)) if len(wr) else np.nan
    out["med_pred"] = float(np.median(wp)) if len(wp) else np.nan
    return out


def table(res, key):
    rows = []
    groups = {}
    for r in res:
        groups.setdefault(r[key] if key else "pooled (thick refs)", []).append(r)
    for g, rs in groups.items():
        pts = np.array([p for r in rs for p in r["pts"]]) if any(r["pts"] for r in rs) else np.empty((0, 2))
        n_ref = sum(r["n_ref"] for r in rs)
        n_m = sum(r["n_matched"] for r in rs)
        if n_m:
            mae = sum(r.get("sum_abs", 0) for r in rs) / n_m
            bias = sum(r.get("sum_err", 0) for r in rs) / n_m
            mref = sum(r.get("sum_ref", 0) for r in rs) / n_m
        else:
            mae = bias = mref = np.nan
        med = [(r["med_ref"], r["med_pred"]) for r in rs if "med_ref" in r]
        corr = np.corrcoef(np.array(med).T)[0, 1] if len(med) > 2 else np.nan
        rows.append({"group": g, "n_images": len(rs), "ref_points": n_ref,
                     "matched_pct": 100 * n_m / n_ref if n_ref else np.nan,
                     "mean_ref_width_px": mref, "mae_px": mae, "bias_px": bias,
                     "rel_mae_pct": 100 * mae / mref if mref else np.nan,
                     "point_corr": np.corrcoef(pts.T)[0, 1] if len(pts) > 2 else np.nan,
                     "image_median_corr": corr,
                     "thin_reference": g in THIN_REFERENCE})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/test.yaml")
    parser.add_argument("--model", default="fold_1")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    rows = [r for r in read_sample_list(resolve(cfg["outputs"]["sample_list"]))
            if r["material"] != "negatives"][:args.limit]
    pred_dir = resolve(cfg["outputs"]["predictions"]) / args.model
    worker = partial(one, ref_root=resolve(cfg["data_root"]), split=cfg["split"],
                     pred_dir=pred_dir, tol=cfg["tolerance_px"])
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(tqdm(ex.map(worker, rows, chunksize=8), total=len(rows)))

    thick = [r for r in res if r["subset"] not in THIN_REFERENCE]
    out = pd.DataFrame(table(thick, None) + table(res, "material") + table(res, "subset"))
    path = resolve(cfg["outputs"].get("width_agreement",
                                      f"results/metrics/{cfg['split']}_width_agreement.csv"))
    out.round(3).to_csv(path, index=False)
    pts = pd.DataFrame([(r["subset"], a, b) for r in res for a, b in r["pts"]],
                       columns=["subset", "ref_px", "pred_px"])
    pts.round(3).to_csv(path.with_name(path.stem + "_points.csv"), index=False)
    print(out.head(12).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
