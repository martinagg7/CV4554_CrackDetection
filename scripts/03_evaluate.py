"""Step 03: compare predicted masks with the OmniCrack30k references.

For every model and image it stores pixel counts (not percentages):
- mask_tp/fp/fn: predicted mask vs annotations/ (full crack, no tolerance)
- cl_tp/fp/fn:   skeleton of the prediction vs centerlines/ (tolerance 4 px)
- n_pixels:      image size, used for the false-positive rate on negatives

Output: results/metrics/validation_per_image.csv (one row per model x image).
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

from tqdm import tqdm

from crackseg.config import load_config, resolve
from crackseg.data import read_mask, read_reference, read_sample_list, resize_mask, write_rows
from crackseg.metrics import evaluate_masks

FIELDS = ["model", "image", "subset", "material", "n_pixels",
          "mask_tp", "mask_fp", "mask_fn", "cl_tp", "cl_fp", "cl_fn"]


def evaluate_one(task, ref_root, split, tolerance):
    model, row, pred_path = task
    annotation = read_reference(ref_root / "annotations" / split / row["image"])
    centerline = read_reference(ref_root / "centerlines" / split / row["image"])
    if centerline.shape != annotation.shape:
        raise ValueError(f"annotation/centerline shapes differ for {row['image']}")
    # Some subsets (e.g. Stone331) ship references at another size than the image.
    pred = resize_mask(read_mask(pred_path), annotation.shape)
    counts = evaluate_masks(pred, annotation, centerline, tolerance)
    return {"model": model, "image": row["image"], "subset": row["subset"],
            "material": row["material"], **counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/validation.yaml")
    parser.add_argument("--models", nargs="+", default=None,
                        help="Models to evaluate (default: all in config)")
    parser.add_argument("--workers", type=int, default=4, help="Parallel CPU processes")
    args = parser.parse_args()

    cfg = load_config(args.config)
    models = args.models or cfg["models"]
    rows = read_sample_list(resolve(cfg["outputs"]["sample_list"]))
    pred_root = resolve(cfg["outputs"]["predictions"])

    tasks, missing = [], {}
    for model in models:
        for row in rows:
            path = pred_root / model / row["image"]
            if path.exists():
                tasks.append((model, row, path))
            else:
                missing[model] = missing.get(model, 0) + 1
    if missing:
        raise SystemExit(f"Missing predictions (run 02_predict.py first): {missing}")

    worker = partial(evaluate_one, ref_root=resolve(cfg["data_root"]),
                     split=cfg["split"], tolerance=cfg["tolerance_px"])
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(tqdm(pool.map(worker, tasks, chunksize=8), total=len(tasks)))

    results.sort(key=lambda r: (r["model"], r["image"]))
    out = resolve(cfg["outputs"]["per_image"])
    write_rows(out, results, FIELDS)
    print(f"{len(results)} rows -> {out}")


if __name__ == "__main__":
    main()
