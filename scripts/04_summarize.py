"""Step 04: metrics per material and subset for every model.

Main metrics (centerline-based, independent of annotation thickness):
clIoU4px, clPrecision, clRecall. Mask metrics (IoU, precision, recall, Dice)
are kept as informative only.

Counts are summed within each group before computing the metrics (pooled).
`macro_mean` is the unweighted mean over the material groups that contain
cracks (negative groups excluded).

The fold is NOT chosen here: these tables are the input for a manual choice.

Outputs (results/metrics/):
- validation_summary.csv              long table: model x level x group
- validation_<metric>_by_material.csv one table per metric: models x materials
- validation_<metric>_by_subset.csv   one table per metric: models x subsets
"""

import argparse
import math

import pandas as pd

from crackseg.config import load_config, resolve
from crackseg.metrics import metrics_from_counts

COUNTS = ["n_pixels", "mask_tp", "mask_fp", "mask_fn", "cl_tp", "cl_fp", "cl_fn"]
MAIN_METRICS = ["cliou4px", "cl_precision", "cl_recall"]
INFO_METRICS = ["iou", "precision", "recall", "dice"]
CRACK_METRICS = MAIN_METRICS + INFO_METRICS
ALL_METRICS = CRACK_METRICS + ["fp_rate"]


def group_rows(df, level, column):
    rows = []
    for (model, group), g in df.groupby(["model", column], sort=False):
        rows.append({"model": model, "level": level, "group": group,
                     "n_images": len(g), **metrics_from_counts(g[COUNTS].sum())})
    return rows


def wide_table(summary, levels, metric, columns):
    sub = summary[summary.level.isin(levels)]
    table = sub.pivot_table(index="model", columns="group", values=metric,
                            observed=True, dropna=False)
    cols = [c for c in columns if c in table.columns]
    return (100 * table[cols]).round(2 if metric == "fp_rate" else 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/validation.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    mat_cfg = load_config(cfg["materials"])
    material_order = list(mat_cfg["groups"])
    subset_order = [s for subsets in mat_cfg["groups"].values() for s in subsets]
    negative = set(mat_cfg.get("negative_groups", []))
    negative_subsets = {s for g in negative for s in mat_cfg["groups"][g]}
    out_dir = resolve(cfg["outputs"]["tables_dir"])

    df = pd.read_csv(resolve(cfg["outputs"]["per_image"]))
    models = [m for m in cfg["models"] if m in set(df["model"])]

    summary = pd.DataFrame(group_rows(df, "material", "material")
                           + group_rows(df, "subset", "subset"))

    # Crack metrics are meaningless on negatives (no real crack).
    summary.loc[summary.group.isin(negative | negative_subsets), CRACK_METRICS] = math.nan

    # Unweighted mean over material groups with cracks.
    macro_rows = []
    for model in models:
        mats = summary[(summary.model == model) & (summary.level == "material")
                       & ~summary.group.isin(negative)]
        macro = {"model": model, "level": "overall", "group": "macro_mean",
                 "n_images": int(mats.n_images.sum()), "fp_rate": math.nan}
        macro.update({m: mats[m].mean() for m in CRACK_METRICS})
        macro_rows.append(macro)
    summary = pd.concat([summary, pd.DataFrame(macro_rows)], ignore_index=True)

    summary = summary[["model", "level", "group", "n_images"] + ALL_METRICS]
    summary["model"] = pd.Categorical(summary["model"], models, ordered=True)
    summary = summary.sort_values(["model", "level", "group"]).reset_index(drop=True)
    summary.round(4).to_csv(resolve(cfg["outputs"]["summary"]), index=False)

    for metric in ALL_METRICS:
        by_mat = wide_table(summary, ["material", "overall"], metric,
                            material_order + ["macro_mean"])
        by_mat.to_csv(out_dir / f"{cfg['split']}_{metric}_by_material.csv")
        wide_table(summary, ["subset"], metric, subset_order).to_csv(
            out_dir / f"{cfg['split']}_{metric}_by_subset.csv")
        if metric in MAIN_METRICS:
            print(f"\n{metric} (%) by material")
            print(by_mat.to_string())

    # Images per material, to judge how reliable each column is.
    counts = summary[(summary.level == "material") & (summary.model == models[0])]
    print("\nImages per material:",
          ", ".join(f"{r.group} {r.n_images}" for r in counts.itertuples()))

    # Rankings as decision aid (no automatic choice).
    folds = [m for m in models if m.startswith("fold_")]
    for group, level in (("concrete", "material"), ("macro_mean", "overall")):
        sub = summary[(summary.level == level) & (summary.group == group)
                      & summary.model.isin(folds)].sort_values("cliou4px", ascending=False)
        if sub.empty:
            continue
        print(f"\nFolds ranked by cliou4px on {group}:")
        for r in sub.itertuples():
            print(f"  {r.model:8s} clIoU {100 * r.cliou4px:5.1f}   "
                  f"clPrecision {100 * r.cl_precision:5.1f}   clRecall {100 * r.cl_recall:5.1f}")

    print(f"\nTables written to {out_dir}")


if __name__ == "__main__":
    main()
