"""Step 04: metrics per material and subset, and fold selection.

Counts are summed within each group before computing the metrics (pooled).
`macro_mean` is the unweighted mean over the material groups that contain
cracks (negative groups excluded).

Outputs (results/metrics/):
- validation_summary.csv              long table: model x level x group
- validation_<metric>_by_material.csv one table per metric: models x materials
- validation_selection.json           chosen fold and the evidence for it
"""

import argparse
import json
import math

import pandas as pd

from crackseg.config import load_config, resolve
from crackseg.metrics import metrics_from_counts

COUNTS = ["n_pixels", "mask_tp", "mask_fp", "mask_fn", "cl_tp", "cl_fp", "cl_fn"]
METRICS = ["iou", "precision", "recall", "dice", "cliou4px", "fp_rate"]
CRACK_METRICS = ["iou", "precision", "recall", "dice", "cliou4px"]


def group_rows(df, level, column):
    rows = []
    for (model, group), g in df.groupby(["model", column], sort=False):
        rows.append({"model": model, "level": level, "group": group,
                     "n_images": len(g), **metrics_from_counts(g[COUNTS].sum())})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/validation.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    mat_cfg = load_config(cfg["materials"])
    material_order = list(mat_cfg["groups"])
    negative = set(mat_cfg.get("negative_groups", []))
    out_dir = resolve(cfg["outputs"]["tables_dir"])

    df = pd.read_csv(resolve(cfg["outputs"]["per_image"]))
    models = [m for m in cfg["models"] if m in set(df["model"])]

    rows = group_rows(df, "material", "material") + group_rows(df, "subset", "subset")
    summary = pd.DataFrame(rows)

    # Unweighted mean over material groups with cracks.
    for model in models:
        mats = summary[(summary.model == model) & (summary.level == "material")
                       & ~summary.group.isin(negative)]
        macro = {"model": model, "level": "overall", "group": "macro_mean",
                 "n_images": int(mats.n_images.sum())}
        macro.update({m: mats[m].mean() for m in CRACK_METRICS})
        macro["fp_rate"] = math.nan
        summary = pd.concat([summary, pd.DataFrame([macro])], ignore_index=True)

    # Crack metrics are meaningless on negatives (no real crack).
    summary.loc[summary.group.isin(negative), CRACK_METRICS] = math.nan

    summary["model"] = pd.Categorical(summary["model"], models, ordered=True)
    summary = summary.sort_values(["model", "level", "group"]).reset_index(drop=True)
    summary.round(4).to_csv(resolve(cfg["outputs"]["summary"]), index=False)

    # Wide tables: models x materials (+ macro_mean), one per metric.
    mats_present = [m for m in material_order if m in set(summary.group)]
    for metric in METRICS:
        sub = summary[summary.level.isin(["material", "overall"])]
        table = sub.pivot_table(index="model", columns="group", values=metric,
                                observed=True, dropna=False)
        cols = [c for c in mats_present + ["macro_mean"] if c in table.columns]
        table = (100 * table[cols]).round(2 if metric == "fp_rate" else 1)
        table.to_csv(out_dir / f"validation_{metric}_by_material.csv")
        if metric in ("iou", "precision", "recall", "cliou4px"):
            print(f"\n{metric} (%) by material")
            print(table.to_string())

    # Fold selection.
    sel = cfg["selection"]
    cand = summary[(summary.level == "material") & (summary.group == sel["group"])
                   & summary.model.astype(str).str.startswith(sel["candidates_prefix"])]
    cand = cand.sort_values(sel["metric"], ascending=False)
    if cand.empty:
        raise SystemExit(f"No candidates for group {sel['group']!r}")
    best = cand.iloc[0]
    second = cand.iloc[1] if len(cand) > 1 else None
    margin = best[sel["metric"]] - second[sel["metric"]] if second is not None else math.nan

    ens = summary[(summary.model == "ensemble") & (summary.level == "material")
                  & (summary.group == sel["group"])]
    result = {
        "chosen_model": str(best.model),
        "group": sel["group"], "metric": sel["metric"],
        "value": round(float(best[sel["metric"]]), 4),
        "precision": round(float(best.precision), 4),
        "recall": round(float(best.recall), 4),
        "n_images": int(best.n_images),
        "runner_up": None if second is None else str(second.model),
        "margin": None if second is None else round(float(margin), 4),
        "ensemble_value": None if ens.empty else round(float(ens.iloc[0][sel["metric"]]), 4),
        "ranking": [{"model": str(r.model), sel["metric"]: round(float(r[sel["metric"]]), 4)}
                    for r in cand.itertuples()],
    }
    with open(resolve(cfg["outputs"]["selection"]), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"\nSelection on {sel['group']} / {sel['metric']} ({result['n_images']} images):")
    for r in result["ranking"]:
        print(f"  {r['model']:8s} {100 * r[sel['metric']]:.1f}")
    print(f"-> chosen: {result['chosen_model']}  "
          f"(precision {100 * result['precision']:.1f}, recall {100 * result['recall']:.1f})")
    if result["ensemble_value"] is not None:
        print(f"   ensemble reference: {100 * result['ensemble_value']:.1f}")
    if second is not None and margin < 0.02:
        print(f"   WARNING: margin to {result['runner_up']} is {100 * margin:.1f} points; "
              "may be noise with this few images.")
    bias = result["precision"] - result["recall"]
    if bias > 0.05:
        print("   Bias: precision >> recall -> masks too thin, widths likely underestimated.")
    elif bias < -0.05:
        print("   Bias: recall >> precision -> masks too thick, widths likely overestimated.")


if __name__ == "__main__":
    main()
