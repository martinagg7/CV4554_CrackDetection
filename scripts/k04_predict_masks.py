"""krkCMd step 04: crack masks for every image and stage at the chosen scale.

Each stage (TIF page) is downscaled by `mask_scale` (configs/krkcmd.yaml,
chosen with k03_choose_scale.py), segmented with the chosen fold, and the
crack probability is upsampled back to the ORIGINAL size before
thresholding. The masks therefore have 1 px = 3.96875 um, like the scans.

Masks are named after the TIF FILE (not the table's image number, which
differs for 12 images; use the `file_image` column of points.csv):
  results/predictions/krkcmd/<series>/<series>_Image<file>_stage<k>.png
(crack = 255; not versioned). Resumable: existing masks are skipped.
Timing per mask: results/krkcmd/masks_timing.csv
"""

import argparse
import csv
import time

import cv2
import numpy as np

from crackseg.config import load_config, resolve
from crackseg.data import write_mask, write_rows
from crackseg.krkcmd import open_stage
from crackseg.model import CrackSegmenter, parse_model_tag


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/krkcmd.yaml")
    parser.add_argument("--limit", type=int, default=None, help="Only N masks (code check)")
    parser.add_argument("--scale", type=int, default=None,
                        help="Override mask_scale (e.g. 4 for the wide-crack pass)")
    parser.add_argument("--out", default=None, help="Override the output folder")
    args = parser.parse_args()
    cfg = load_config(args.config)
    root, out = resolve(cfg["data_root"]), cfg["outputs"]
    scale, thr = args.scale or cfg["mask_scale"], cfg["threshold"]
    mask_dir = resolve(args.out or out["masks"])

    jobs = []
    for tif in sorted((root / "images").glob("*/*.tif")):
        for stage in range(1, 7):
            jobs.append((tif, stage, mask_dir / tif.parent.name / f"{tif.stem}_stage{stage}.png"))
    todo = [j for j in jobs if not j[2].exists()]
    print(f"masks {len(jobs)}  done {len(jobs) - len(todo)}  to do {len(todo)}  scale x{scale}")
    todo = todo[:args.limit]

    timing_path = mask_dir / "masks_timing.csv" if args.out else resolve(out["masks_timing"])
    if not timing_path.exists():
        write_rows(timing_path, [], ["mask", "seconds", "crack_fraction"])
    model = CrackSegmenter(resolve(cfg["model_dir"]), parse_model_tag(cfg["model"]))
    t_start = time.perf_counter()
    for i, (tif, stage, path) in enumerate(todo, 1):
        t0 = time.perf_counter()
        img = np.ascontiguousarray(open_stage(tif, stage))
        h, w = img.shape[:2]
        small = cv2.resize(img, (round(w / scale), round(h / scale)), interpolation=cv2.INTER_AREA)
        del img
        _, prob = model.predict(small)
        mask = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR) >= thr
        write_mask(path, mask)
        sec = time.perf_counter() - t0
        with open(timing_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([path.name, round(sec, 1), round(float(mask.mean()), 5)])
        el = time.perf_counter() - t_start
        print(f"{i}/{len(todo)}  {path.name}  {sec:.0f}s  ETA {(len(todo) - i) * el / i / 60:.0f} min",
              flush=True)


if __name__ == "__main__":
    main()
