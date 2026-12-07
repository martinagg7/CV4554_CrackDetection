"""krkCMd step 08: automatic crack width (skeleton + perpendicular), no operator line.

Steps k02-k07 read the width ALONG THE OPERATOR'S LINE, which already gives
the position and the direction across the crack. Here the width is measured
from the mask alone (crackseg.width.measure_widths): skeleton, local direction
by PCA, sub-pixel edges along the normal. The operator's lines are used only
afterwards, to find where to compare:

  match = skeleton point on the operator's segment (<= `match_tol_px` away),
          closest to the segment centre. None -> width 0 (crack missed).
  w_auto  = median perpendicular width of the measured skeleton points within
            `smooth_radius` of the match (fallback: 2 x distance transform).

Also reported, to separate the effect of each change:
  w_run       width along the operator line, counting mask samples (as k07)
  w_line_sub  width along the operator line, sub-pixel edges

and, per scan and stage, operator-free statistics of the whole mask
(median / p95 width over the skeleton, length, area/length) to follow the
healing without any manual input.

Outputs (results/krkcmd/):
  skeleton_widths.csv   one row per operator point
  skeleton_summary.csv  per split, method and width bin: missed %, false %, MAE, bias
  skeleton_scans.csv    per scan and stage: automatic whole-mask statistics
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

from crackseg.config import load_config, resolve
from crackseg.krkcmd import PIXEL_UM, crack_run_width, line_points
from crackseg.width import measure_widths, remove_small, skeleton_length, width_on_line

BINS = ["0", "0-100", "100-250", ">250"]
METHODS = ["w_auto", "w_line_sub", "w_run", "dlm_um", "aed_um"]


def width_bin(v):
    return "0" if v == 0 else "0-100" if v <= 100 else "100-250" if v <= 250 else ">250"


def match_lines(rows, skel_xy, meas, half, tol, smooth_r):
    """For each operator line: (w_auto_px, match distance, angle error deg, fallback flag)."""
    out = []
    mx, my, mw = meas["x"], meas["y"], meas["width_px"]
    mtree = cKDTree(np.column_stack([mx, my])) if len(mx) else None
    for r in rows:
        p0 = np.array([r["x1"], r["y1"]]); p1 = np.array([r["x2"], r["y2"]])
        d = p1 - p0; L = np.linalg.norm(d); u = d / L
        if len(skel_xy) == 0:
            out.append((0.0, np.nan, np.nan, 0)); continue
        rel = skel_xy - p0
        s = rel @ u                                   # position along the line
        dist = np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0])
        cand = np.flatnonzero((dist <= tol) & (s >= 0) & (s <= L))
        if len(cand) == 0:
            out.append((0.0, np.nan, np.nan, 0)); continue
        best = cand[np.argmin(np.abs(s[cand] - L / 2))]
        bx, by = skel_xy[best]
        local = 2.0 * half[int(by), int(bx)]
        rad = max(smooth_r, 0.5 * local)
        idx = mtree.query_ball_point([bx, by], r=rad) if mtree is not None else []
        if idx:
            w = float(np.median(mw[idx]))
            nrm = np.column_stack([meas["nx"][idx], meas["ny"][idx]])
            ang = float(np.degrees(np.arccos(np.clip(np.abs(np.median(nrm @ u)), 0, 1))))
            out.append((w, abs(s[best] - L / 2), ang, 0))
        else:
            out.append((local, abs(s[best] - L / 2), np.nan, 1))
    return out


def process(job):
    key, rows, mask_dir, p = job
    series, fi, stage = key
    mask = cv2.imread(str(mask_dir / series / f"{series}_Image{fi}_stage{stage}.png"),
                      cv2.IMREAD_GRAYSCALE) > 127
    m = remove_small(mask, p["min_area"])
    meas = measure_widths(m, min_radius=p["min_radius"], radius_factor=p["radius_factor"],
                          max_half_width=p["max_half_width"], min_area=0)
    skel = meas["skeleton"]
    sy, sx = np.nonzero(skel)
    half = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) - 0.5
    matches = match_lines(rows, np.column_stack([sx, sy]).astype(float), meas, half,
                          p["match_tol_px"], p["smooth_radius"])
    mf = m.astype(np.float32)
    res = []
    for r, (w, off, ang, fb) in zip(rows, matches):
        line = (r["x1"], r["y1"], r["x2"], r["y2"])
        xs, ys = line_points(line)
        prof = ndimage.map_coordinates(m.astype(np.uint8), [ys, xs], order=0, mode="nearest") > 0
        step = np.hypot(line[2] - line[0], line[3] - line[1]) / (len(xs) - 1)
        res.append({"idx": r["idx"],
                    "w_auto": round(w * PIXEL_UM, 2),
                    "w_line_sub": round(width_on_line(mf, line[:2], line[2:]) * PIXEL_UM, 2),
                    "w_run": round(crack_run_width(prof, step) * PIXEL_UM, 2),
                    "match_offset_px": off, "angle_err_deg": ang, "fallback": fb})
    w_um = meas["width_px"] * PIXEL_UM
    length = skeleton_length(skel)
    scan = {"series": series, "file_image": fi, "stage": stage,
            "crack_fraction": float(m.mean()),
            "length_mm": length * PIXEL_UM / 1000,
            "n_measured": int(len(w_um)),
            "auto_median_um": float(np.median(w_um)) if len(w_um) else 0.0,
            "auto_mean_um": float(np.mean(w_um)) if len(w_um) else 0.0,
            "auto_p95_um": float(np.percentile(w_um, 95)) if len(w_um) else 0.0,
            "area_over_length_um": float(m.sum() / length * PIXEL_UM) if length else 0.0}
    return res, scan


def summarize(df):
    rows = []
    for split, d in df.groupby("split"):
        for m in METHODS:
            for b in BINS + ["all cracked"]:
                x = d[d["man_um"] > 0] if b == "all cracked" else d[d["bin"] == b]
                err = x[m] - x["man_um"]
                hit = x[m] > 0
                rows.append({
                    "split": split, "method": m, "bin": b, "n": len(x),
                    "missed_pct": 100 * (~hit).mean() if b != "0" else np.nan,
                    "false_crack_pct": 100 * hit.mean() if b == "0" else np.nan,
                    "mae": err.abs().mean(), "median_ae": err.abs().median(), "bias": err.mean(),
                    "mae_detected": err[hit].abs().mean() if b != "0" else np.nan,
                    "bias_detected": err[hit].mean() if b != "0" else np.nan})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/krkcmd.yaml")
    parser.add_argument("--masks", default="results/predictions/krkcmd_combined")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="Only N images (code check)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = cfg["outputs"]
    p = cfg.get("skeleton_width", {})
    p = {"min_area": p.get("min_area", 500), "min_radius": p.get("min_radius", 6),
         "radius_factor": p.get("radius_factor", 1.5), "max_half_width": p.get("max_half_width", 150),
         "match_tol_px": p.get("match_tol_px", 3), "smooth_radius": p.get("smooth_radius", 8)}

    pts = pd.read_csv(resolve(out["points"]))
    pts = pts[pts["profile_err"] <= 5].reset_index(drop=True)
    pts["idx"] = pts.index
    split_of = {s: "calibration" for s in cfg["calibration_series"]}
    split_of.update({s: "test" for s in cfg["test_series"]})
    pts["split"] = pts["series"].map(split_of)
    pts["bin"] = pts["man_um"].apply(width_bin)

    mask_dir = resolve(args.masks)
    jobs = [(key, g[["idx", "x1", "y1", "x2", "y2"]].to_dict("records"), mask_dir, p)
            for key, g in pts.groupby(["series", "file_image", "stage"])]
    jobs = jobs[:args.limit]
    res, scans = [], []
    with ProcessPoolExecutor(args.workers) as ex:
        for i, (r, s) in enumerate(ex.map(process, jobs), 1):
            res += r
            scans.append(s)
            if i % 12 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} images", flush=True)
    df = pts.merge(pd.DataFrame(res), on="idx")
    tables = resolve(out["tables_dir"])
    df.to_csv(tables / "skeleton_widths.csv", index=False)
    s = summarize(df)
    s.round(2).to_csv(tables / "skeleton_summary.csv", index=False)
    pd.DataFrame(scans).round(4).to_csv(tables / "skeleton_scans.csv", index=False)

    view = s[s["bin"] == "all cracked"].set_index(["split", "method"])
    print(view[["n", "missed_pct", "mae", "median_ae", "bias", "mae_detected", "bias_detected"]].round(1))
    healed = s[s["bin"] == "0"].set_index(["split", "method"])["false_crack_pct"].round(1)
    print("false crack on healed points (%):\n", healed)


if __name__ == "__main__":
    main()
