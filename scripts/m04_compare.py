"""Material step 04: compare all evaluated runs side by side.

Reads results/material/runs/*/summary.json and writes
results/material/comparison.csv with, per run: test accuracy, macro-F1,
accuracy per class and holdout accuracy.
"""

import argparse
import json

import pandas as pd

from crackseg.config import load_config, resolve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/material.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    rows = []
    for path in sorted(resolve(cfg["outputs"]["runs_dir"]).glob("*/summary.json")):
        s = json.loads(path.read_text(encoding="utf-8"))
        row = {"run": s["run"], "regime": s["regime"], "color": s["color"],
               "best_epoch": s["best_epoch"], "test_accuracy": s["test_accuracy"],
               "test_macro_f1": s["test_macro_f1"]}
        row.update({f"acc_{c}": v for c, v in s["test_per_class_accuracy"].items()})
        for source, h in s.get("holdout", {}).items():
            row[f"holdout_{source}"] = h["accuracy"]
        rows.append(row)
    if not rows:
        raise SystemExit("No evaluated runs found; run m03_evaluate.py first.")

    df = pd.DataFrame(rows).sort_values("test_macro_f1", ascending=False)
    df.to_csv(resolve(cfg["outputs"]["comparison"]), index=False)
    pct = df.copy()
    num = pct.select_dtypes("number").columns.drop("best_epoch")
    pct[num] = (100 * pct[num]).round(1)
    print(pct.to_string(index=False))


if __name__ == "__main__":
    main()
