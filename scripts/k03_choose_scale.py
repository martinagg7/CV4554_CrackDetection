"""krkCMd step 03: compare scale strategies against the operator (MANwidth).

Strategies (widths from k02_scale_test.py):
  A  fixed scale      w_x1, w_x2, w_x3, w_x4
  B  adaptive scale   a first pass at `--pilot` scale estimates the width;
                      the scale is then chosen by the bin of that estimate.
                      The rule (best scale per estimate bin) is LEARNT on the
                      calibration series only and then applied to the test series.
  C  fused            max of the upsampled probabilities of all scales
For reference, the authors' automatic methods DLM and AED are scored too
(they work on the grey profile, not on a segmentation).

Errors, in um, per width bin of the operator's value:
  MAE   mean |method - MAN|
  bias  mean (method - MAN)      >0: method too wide
For bin "0" (healed / no crack) the error is the width the method reports.
The overall score is the mean of the per-bin MAE (bins weighted equally).

Outputs: results/krkcmd/scale_by_bin.csv, scale_summary.csv, scale_rule.csv
"""

import argparse

import numpy as np
import pandas as pd

from crackseg.config import load_config, resolve

BIN_ORDER = ["0", "0-100", "100-250", ">250"]


def est_bin(w, edges):
    if w == 0:
        return "0"
    for lo, hi in zip(edges, edges[1:]):
        if w <= hi:
            return f"{lo}-{hi}"
    return f">{edges[-1]}"


def score(df, methods):
    rows = []
    for split, d in df.groupby("split"):
        for m in methods:
            for b in BIN_ORDER:
                x = d[d["bin"] == b]
                err = x[m] - x["man_um"]
                rows.append({"split": split, "method": m, "bin": b, "n": len(x),
                             "mae": err.abs().mean(), "bias": err.mean(),
                             "median_ae": err.abs().median()})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/krkcmd.yaml")
    parser.add_argument("--pilot", type=int, default=2, help="Scale used to estimate the width (B)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    out_dir = resolve(cfg["outputs"]["tables_dir"])
    edges = cfg["sample"]["bins_um"]
    scales = cfg["scales"]

    df = pd.read_csv(resolve(cfg["outputs"]["scale_widths"]), dtype={"bin": str})
    fixed = [f"w_x{s}" for s in scales]

    # B: learn "estimate bin -> best scale" on calibration rows only.
    df["est_bin"] = df[f"w_x{args.pilot}"].apply(lambda w: est_bin(w, edges))
    cal = df[df["split"] == "calibration"]
    rule = []
    for b in BIN_ORDER:
        x = cal[cal["est_bin"] == b]
        if len(x) == 0:
            best = f"w_x{args.pilot}"
        else:
            best = min(fixed, key=lambda m: (x[m] - x["man_um"]).abs().mean())
        rule.append({"estimate_bin": b, "n_calibration": len(x), "scale": best})
    rule = pd.DataFrame(rule)
    chosen = dict(zip(rule["estimate_bin"], rule["scale"]))
    df["w_adaptive"] = [r[chosen[r["est_bin"]]] for _, r in df.iterrows()]

    methods = fixed + ["w_adaptive", "w_fused", "dlm_um", "aed_um"]
    by_bin = score(df, methods)
    summary = (by_bin.groupby(["split", "method"])
               .agg(mean_bin_mae=("mae", "mean"), mean_abs_bias=("bias", lambda b: b.abs().mean()))
               .reset_index())
    mae_cracked = (by_bin[by_bin["bin"] != "0"].groupby(["split", "method"])["mae"].mean()
                   .rename("mean_bin_mae_cracked").reset_index())
    summary = summary.merge(mae_cracked, on=["split", "method"])

    by_bin.round(1).to_csv(out_dir / "scale_by_bin.csv", index=False)
    summary.round(1).to_csv(out_dir / "scale_summary.csv", index=False)
    rule.to_csv(out_dir / "scale_rule.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"Adaptive rule (pilot x{args.pilot}, learnt on calibration):")
    print(rule.to_string(index=False))
    for split in ("calibration", "test"):
        print(f"\n=== {split}: MAE (um) per operator width bin ===")
        t = by_bin[by_bin["split"] == split].pivot(index="method", columns="bin", values="mae")
        t = t[BIN_ORDER].reindex(methods)
        n = by_bin[(by_bin["split"] == split) & (by_bin["method"] == methods[0])].set_index("bin")["n"]
        print("n per bin:", dict(n[BIN_ORDER]))
        s = summary[summary["split"] == split].set_index("method").reindex(methods)
        t["mean (all bins)"] = s["mean_bin_mae"]
        t["mean (cracked)"] = s["mean_bin_mae_cracked"]
        print(t.round(1).to_string())
        print(f"--- {split}: bias (um, >0 = too wide) ---")
        b = by_bin[by_bin["split"] == split].pivot(index="method", columns="bin", values="bias")
        print(b[BIN_ORDER].reindex(methods).round(1).to_string())


if __name__ == "__main__":
    main()
