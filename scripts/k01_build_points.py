"""krkCMd step 01: one table with every measuring point and its line.

Joins krkCMd_table.csv (widths per point and stage) with the ImageJ line ROIs
(where each point is) and checks the join:
  * every table row has a line and every line has table rows;
  * the line midpoint matches the point name "<y>-<x>";
  * for EVERY row, the grey profile read from the image along the line is
    compared with the table's x1..x501 (column `profile_err`, mean absolute
    difference in grey levels). A small value proves that the line, the TIF
    and the page (stage) are the right ones. Rows with profile_err > 5 are
    not used to calibrate.

Output: results/krkcmd/points.csv, one row per (point, stage), with the line
end points and the operator (MAN) and authors' automatic (DLM, AED) widths.
"""

import argparse
import csv

import numpy as np

from crackseg.config import load_config, resolve
from crackseg.data import write_rows
from crackseg.krkcmd import (PROFILE_SAMPLES, line_points, load_roi_lines, open_stage,
                             roi_zip_path, sample_along, tif_path)

FIELDS = ["series", "image", "file_image", "gridline", "stage", "x1", "y1", "x2", "y2",
          "man_um", "dlm_um", "aed_um", "profile_err"]
PROFILE_OK = 5.0


def match_roi_zips(root, table):
    """{(series, table image): (file image, ROI lines)}.

    In 12 of the 36 images the files are numbered differently from the table
    (e.g. the points of table Image2 are in ROI_..._Image3.zip, and the grey
    profiles of the table match CMd_..._Image3.tif, not Image2.tif). Each
    table image is paired with the ROI zip of the same series holding exactly
    the same point names, and the TIF with that same number is used; the
    profile check confirms it.
    """
    names = {}
    for t in table:
        names.setdefault((t["Series"], int(t["Image"])), set()).add(t["Gridline"])
    zips = {key: load_roi_lines(roi_zip_path(root, *key)) for key in names}
    out = {}
    for key, wanted in names.items():
        hits = [z for z in zips if z[0] == key[0] and set(zips[z]) == wanted]
        if len(hits) != 1:
            raise SystemExit(f"{key}: {len(hits)} ROI zips match its point names")
        if hits[0] != key:
            print(f"table {key[0]} Image{key[1]} -> files Image{hits[0][1]}")
        out[key] = (hits[0][1], zips[hits[0]])
    return out


def profile_error(img, line, reference) -> float:
    xs, ys = line_points(line)
    x0, y0 = max(int(xs.min()) - 2, 0), max(int(ys.min()) - 2, 0)
    win = img[y0:int(ys.max()) + 3, x0:int(xs.max()) + 3].astype(np.float32).mean(axis=2)
    return float(np.abs(sample_along(win, xs - x0, ys - y0) - reference).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/krkcmd.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    root = resolve(cfg["data_root"])

    with open(root / "krkCMd_table.csv", newline="", encoding="utf-8") as f:
        table = list(csv.DictReader(f))

    lines_by_image = match_roi_zips(root, table)
    rows, open_key, img = [], None, None
    for t in table:
        key = (t["Series"], int(t["Image"]))
        file_image, lines = lines_by_image[key]
        line = lines.get(t["Gridline"])
        if line is None:
            raise SystemExit(f"No ROI line for {key} {t['Gridline']}")
        stage = int(t["Stage"])
        if open_key != (key[0], file_image, stage):
            open_key = (key[0], file_image, stage)
            img = open_stage(tif_path(root, key[0], file_image), stage)
        reference = np.array([float(t[f"x{i}"]) for i in range(1, PROFILE_SAMPLES + 1)])
        rows.append({"series": key[0], "image": key[1], "file_image": file_image,
                     "gridline": t["Gridline"], "stage": stage,
                     "x1": line[0], "y1": line[1], "x2": line[2], "y2": line[3],
                     "man_um": float(t["MANwidth"]), "dlm_um": float(t["DLMwidth"]),
                     "aed_um": float(t["AEDwidth"]),
                     "profile_err": round(profile_error(img, line, reference), 3)})

    used = {(r["series"], r["image"], r["gridline"]) for r in rows}
    unused = sum(1 for key, (_, lines) in lines_by_image.items() for g in lines
                 if (*key, g) not in used)
    mid_err = [max(abs((r["y1"] + r["y2"]) / 2 - int(r["gridline"].split("-")[0])),
                   abs((r["x1"] + r["x2"]) / 2 - int(r["gridline"].split("-")[1])))
               for r in rows]
    errs = np.array([r["profile_err"] for r in rows])

    write_rows(resolve(cfg["outputs"]["points"]), rows, FIELDS)
    print(f"rows {len(rows)}  points {len(used)}  images {len(lines_by_image)}  "
          f"ROI lines without table rows {unused}")
    print(f"line midpoint vs name: {sum(m > 2 for m in mid_err) // 6} points off by > 2 px "
          f"(max {max(mid_err):.0f} px)")
    print(f"profile error (grey levels): median {np.median(errs):.2f}  "
          f"p99 {np.percentile(errs, 99):.2f}  rows > {PROFILE_OK:g}: {(errs > PROFILE_OK).sum()}")
    print(f"-> {resolve(cfg['outputs']['points'])}")


if __name__ == "__main__":
    main()
