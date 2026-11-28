"""krkCMd step 02: segment a sample of points at several scales.

krkCMd cracks are much wider in pixels than OmniCrack30k cracks (the scan
has 3.97 um per pixel), so each crop is DOWNSCALED by each factor in
`scales` before segmentation. The crack probability is then upsampled back
to full resolution and read along the operator's measuring line (the same
line the operator used, perpendicular to the crack). The width is the length
of the crack run crossing the centre of the line, in um.

This is a PROVISIONAL width read-out, used only to compare scales against
the operator (MANwidth). The final width measurement (skeleton +
perpendicular) is phase 3.

Sample: `sample.per_bin` (point, stage) pairs per width bin, drawn
separately from the calibration series and the test series. Rows whose
grey profile did not match the table (profile_err > 5) are excluded.

Outputs:
  results/krkcmd/scale_sample.csv   the sampled rows
  results/krkcmd/scale_widths.csv   width per scale (+ max-fused) per row;
                                    resumable, rows already done are skipped
  figures/krkcmd/scales/*.png       crop | prediction at each scale (a few rows)
"""

import argparse
import csv
import random
import time

import cv2
import numpy as np

from crackseg.config import load_config, resolve
from crackseg.data import read_sample_list, write_rows
from crackseg.krkcmd import PIXEL_UM, crack_run_width, line_points, open_stage, sample_along, tif_path
from crackseg.model import CrackSegmenter, parse_model_tag
from crackseg.visualize import add_header, save_rgb

PROFILE_OK = 5.0


def width_bin(man_um: float, edges) -> str:
    if man_um == 0:
        return "0"
    for lo, hi in zip(edges, edges[1:]):
        if man_um <= hi:
            return f"{lo}-{hi}"
    return f">{edges[-1]}"


def bin_names(edges) -> list:
    return ["0"] + [f"{lo}-{hi}" for lo, hi in zip(edges, edges[1:])] + [f">{edges[-1]}"]


def draw_sample(points, cfg) -> list:
    s = cfg["sample"]
    rng = random.Random(s["seed"])
    split_of = {x: "calibration" for x in cfg["calibration_series"]}
    split_of.update({x: "test" for x in cfg["test_series"]})
    groups = {}
    for r in points:
        if float(r["profile_err"]) > PROFILE_OK or r["series"] not in split_of:
            continue
        b = width_bin(float(r["man_um"]), s["bins_um"])
        groups.setdefault((split_of[r["series"]], b), []).append(r)
    sample = []
    for split in ("calibration", "test"):
        for b in bin_names(s["bins_um"]):
            rows = groups.get((split, b), [])
            for r in rng.sample(rows, min(s["per_bin"], len(rows))):
                sample.append({**r, "split": split, "bin": b})
    return sample


def row_id(r) -> str:
    return f"{r['series']}|{r['image']}|{r['gridline']}|{r['stage']}"


def crop_around(img, cx, cy, size):
    """Square crop of `size` px centred on (cx, cy), shifted to stay inside."""
    h, w = img.shape[:2]
    x0 = int(np.clip(round(cx - size / 2), 0, w - size))
    y0 = int(np.clip(round(cy - size / 2), 0, h - size))
    return np.ascontiguousarray(img[y0:y0 + size, x0:x0 + size]), x0, y0


def overlay(crop, mask, line_xy):
    out = crop.copy()
    out[mask] = (0.45 * out[mask] + 0.55 * np.array([200, 0, 0])).astype(np.uint8)
    (xa, ya), (xb, yb) = line_xy
    cv2.line(out, (int(xa), int(ya)), (int(xb), int(yb)), (0, 160, 255), 2, cv2.LINE_AA)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/krkcmd.yaml")
    parser.add_argument("--limit", type=int, default=None, help="Only the first N rows (code check)")
    parser.add_argument("--figures-per-bin", type=int, default=2)
    args = parser.parse_args()
    cfg = load_config(args.config)
    root, out = resolve(cfg["data_root"]), cfg["outputs"]
    scales, size, thr = cfg["scales"], cfg["crop_px"], cfg["threshold"]

    sample_path = resolve(out["scale_sample"])
    if not sample_path.exists():
        points = read_sample_list(resolve(out["points"]))
        sample = draw_sample(points, cfg)
        write_rows(sample_path, sample, list(sample[0]))
    sample = read_sample_list(sample_path)[:args.limit]

    widths_path = resolve(out["scale_widths"])
    fields = (["series", "image", "gridline", "stage", "split", "bin", "man_um", "dlm_um", "aed_um"]
              + [f"w_x{s}" for s in scales] + ["w_fused"] + [f"sec_x{s}" for s in scales])
    done = {row_id(r) for r in read_sample_list(widths_path)} if widths_path.exists() else set()
    if not done:
        write_rows(widths_path, [], fields)
    todo = [r for r in sample if row_id(r) not in done]
    print(f"sample {len(sample)}  done {len(sample) - len(todo)}  to do {len(todo)}")

    model = CrackSegmenter(resolve(cfg["model_dir"]), parse_model_tag(cfg["model"]))
    fig_dir = resolve(out["figures"]) / "scales"
    figs_left = {}
    t_start = time.perf_counter()
    for i, r in enumerate(todo, 1):
        img = open_stage(tif_path(root, r["series"], int(r["file_image"])), int(r["stage"]))
        line = tuple(float(r[c]) for c in ("x1", "y1", "x2", "y2"))
        crop, x0, y0 = crop_around(img, (line[0] + line[2]) / 2, (line[1] + line[3]) / 2, size)
        xs, ys = line_points(line)
        xs, ys = xs - x0, ys - y0
        step_px = np.hypot(line[2] - line[0], line[3] - line[1]) / (len(xs) - 1)

        res = {k: r[k] for k in fields[:9]}
        probs = []
        for s in scales:
            t0 = time.perf_counter()
            small = crop if s == 1 else cv2.resize(crop, (size // s, size // s),
                                                   interpolation=cv2.INTER_AREA)
            _, prob = model.predict(small)
            prob = prob if s == 1 else cv2.resize(prob, (size, size), interpolation=cv2.INTER_LINEAR)
            probs.append(prob)
            profile = sample_along(prob, xs, ys)
            res[f"w_x{s}"] = round(crack_run_width(profile >= thr, step_px) * PIXEL_UM, 2)
            res[f"sec_x{s}"] = round(time.perf_counter() - t0, 2)
        fused = sample_along(np.maximum.reduce(probs), xs, ys)
        res["w_fused"] = round(crack_run_width(fused >= thr, step_px) * PIXEL_UM, 2)
        with open(widths_path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fields).writerow(res)

        key = (r["split"], r["bin"])
        if r["split"] == "calibration" and figs_left.setdefault(key, args.figures_per_bin) > 0:
            figs_left[key] -= 1
            ends = ((xs[0], ys[0]), (xs[-1], ys[-1]))
            panels = [add_header(crop.copy(), [f"crop {size}px", f"MAN {float(r['man_um']):.0f} um"])]
            panels += [add_header(overlay(crop, p >= thr, ends),
                                  [f"x{s}", f"width {res[f'w_x{s}']:.0f} um"])
                       for s, p in zip(scales, probs)]
            name = f"{r['bin']}_{r['series']}_Image{r['image']}_{r['gridline']}_s{r['stage']}.png"
            small_panels = [cv2.resize(p, (p.shape[1] // 2, p.shape[0] // 2),
                                       interpolation=cv2.INTER_AREA) for p in panels]
            save_rgb(fig_dir / name.replace(">", "gt"), np.hstack(small_panels))

        if i % 20 == 0 or i == len(todo):
            el = time.perf_counter() - t_start
            print(f"{i}/{len(todo)}  {el / i:.1f} s/row  ETA {(len(todo) - i) * el / i / 60:.1f} min",
                  flush=True)


if __name__ == "__main__":
    main()
