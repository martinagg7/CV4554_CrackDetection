"""Step 02: predict crack masks for the sampled validation images.

Runs each model (fold_0 .. fold_4 and the 5-fold ensemble) and writes one PNG
mask per image (crack = white) to results/predictions/validation/<model>/.
Existing masks are skipped, so the script can be stopped and resumed.
Prediction time per model is appended to results/metrics/validation_timing.csv.
"""

import argparse
import csv
import time

from tqdm import tqdm

from crackseg.config import load_config, resolve
from crackseg.data import read_image, read_sample_list, write_mask
from crackseg.model import CrackSegmenter, parse_model_tag


def append_timing(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/validation.yaml")
    parser.add_argument("--models", nargs="+", default=None,
                        help="Subset of models to run, e.g. fold_0 ensemble (default: all in config)")
    parser.add_argument("--overwrite", action="store_true", help="Recompute existing masks")
    args = parser.parse_args()

    cfg = load_config(args.config)
    models = args.models or cfg["models"]
    image_dir = resolve(cfg["data_root"]) / "images" / cfg["split"]
    rows = read_sample_list(resolve(cfg["outputs"]["sample_list"]))
    pred_root = resolve(cfg["outputs"]["predictions"])

    for tag in models:
        folds = parse_model_tag(tag)
        out_dir = pred_root / tag
        todo = [r for r in rows if args.overwrite or not (out_dir / r["image"]).exists()]
        print(f"[{tag}] folds={folds}  {len(rows) - len(todo)} done, {len(todo)} to predict")
        if not todo:
            continue

        segmenter = CrackSegmenter(resolve(cfg["model_dir"]), folds)
        start = time.perf_counter()
        for row in tqdm(todo, desc=tag):
            image = read_image(image_dir / row["image"], cfg["channel_order"])
            mask, _ = segmenter.predict(image)
            write_mask(out_dir / row["image"], mask)
        seconds = time.perf_counter() - start

        append_timing(resolve(cfg["outputs"]["timing"]), {
            "model": tag, "n_images": len(todo), "seconds": round(seconds, 1),
            "seconds_per_image": round(seconds / len(todo), 3),
        })
        print(f"[{tag}] {seconds / 60:.1f} min ({seconds / len(todo):.2f} s/image)")
        del segmenter


if __name__ == "__main__":
    main()
