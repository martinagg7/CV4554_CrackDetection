"""Material step 01: assign images to train / val / test / holdout.

Output: results/material/split.csv (image, folder, source, class, set).
The holdout set holds every image of `split.holdout_sources` (leave-one-
dataset-out check); those images are never used for training.
"""

import argparse
from collections import Counter

from crackseg.config import load_config, resolve
from crackseg.data import write_rows
from crackseg.material.data import SPLIT_FIELDS, build_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/material.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    s = cfg["split"]
    rows = build_split(resolve(cfg["data_root"]), cfg["source_splits"], cfg["classes"],
                       s["max_per_class"], s["train"], s["val"], s["seed"],
                       tuple(s.get("holdout_sources") or ()))

    counts = Counter((r["class"], r["set"]) for r in rows)
    sets = ["train", "val", "test", "holdout"]
    print(f"{'class':10s}" + "".join(f"{x:>9s}" for x in sets))
    for cls in cfg["classes"]:
        print(f"{cls:10s}" + "".join(f"{counts[(cls, x)]:9d}" for x in sets))

    out = resolve(cfg["outputs"]["split_csv"])
    write_rows(out, rows, SPLIT_FIELDS)
    print(f"\n{len(rows)} images -> {out}")


if __name__ == "__main__":
    main()
