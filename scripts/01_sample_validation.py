"""Step 01: choose the fixed list of validation images used to compare folds.

Every image of small subsets is kept; large subsets are capped at
`sample.max_per_subset` images drawn at random with a fixed seed, so every
fold is evaluated on exactly the same images.

Output: results/splits/validation_sample.csv (image, subset, material).
"""

import argparse
import random
from collections import defaultdict

from crackseg.config import load_config, resolve
from crackseg.data import list_images, load_material_map, subset_from_name, write_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/validation.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    materials = load_material_map(cfg["materials"])
    images = list_images(resolve(cfg["data_root"]), cfg["split"])

    by_subset = defaultdict(list)
    for path in images:
        by_subset[subset_from_name(path.name)].append(path.name)

    unknown = sorted(set(by_subset) - set(materials))
    if unknown:
        raise SystemExit(f"Subsets missing in {cfg['materials']}: {unknown}")

    cap = cfg["sample"]["max_per_subset"]
    rng = random.Random(cfg["sample"]["seed"])
    rows = []
    print(f"{'subset':14s} {'material':12s} {'available':>9s} {'selected':>9s}")
    for subset in sorted(by_subset):
        names = sorted(by_subset[subset])
        chosen = names if cap is None or len(names) <= cap else sorted(rng.sample(names, cap))
        rows += [{"image": n, "subset": subset, "material": materials[subset]} for n in chosen]
        print(f"{subset:14s} {materials[subset]:12s} {len(names):9d} {len(chosen):9d}")

    out = resolve(cfg["outputs"]["sample_list"])
    write_rows(out, rows, ["image", "subset", "material"])
    print(f"\n{len(rows)} of {len(images)} images -> {out}")


if __name__ == "__main__":
    main()
