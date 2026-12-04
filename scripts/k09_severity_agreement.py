"""krkCMd step 09: severity from our masks vs severity from the operator's widths.

For every scan and stage (216 images):
  ours      severity of the image with the full pipeline rules
            (configs/severity.yaml, material = concrete): automatic width
            along the skeleton, graded by local width, worst stretch wins.
  operator  the same thresholds applied to the WIDEST operator measurement of
            that image (MANwidth, profile_err <= 5 as in k07/k08).

Caveat: the operator measures only on a grid of lines (~90-150 points per
scan), so a wider stretch between two lines is invisible to him. A higher
grade from us is therefore not always an error.

Outputs (results/krkcmd/):
  severity_per_image.csv   one row per image: both grades, widths, split
  severity_agreement.csv   confusion table operator x ours, per split and overall
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import cv2
import numpy as np
import pandas as pd

from crackseg.config import load_config, resolve
from crackseg.krkcmd import PIXEL_UM
from crackseg.severity import SeverityRules, grade_cracks, overall
from crackseg.width import measure_widths, remove_small

MATERIAL = "concrete"


def one(key, mask_dir, sev_cfg, wcfg):
    series, fi, stage = key
    rules = SeverityRules(sev_cfg)
    mm = PIXEL_UM / 1000
    mask = cv2.imread(str(mask_dir / series / f"{series}_Image{fi}_stage{stage}.png"),
                      cv2.IMREAD_GRAYSCALE) > 127
    mask = remove_small(mask, wcfg["min_area_px"])
    meas = measure_widths(mask, min_radius=wcfg["min_radius_px"], radius_factor=wcfg["radius_factor"],
                          max_half_width=wcfg["max_half_width_px"], min_area=0,
                          fill_unmeasured=wcfg.get("fill_unmeasured", True))
    cracks = grade_cracks(mask, meas, mm, MATERIAL, rules)
    length = {}
    for c in cracks:
        for lv, v in c["length_by_severity_mm"].items():
            length[lv] = length.get(lv, 0.0) + v
    return {"series": series, "file_image": fi, "stage": stage,
            "ours": overall(cracks, rules, MATERIAL), "n_cracks": len(cracks),
            **{f"ours_{lv}_mm": round(v, 3) for lv, v in length.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/krkcmd.yaml")
    parser.add_argument("--pipeline", default="configs/pipeline.yaml")
    parser.add_argument("--masks", default="results/predictions/krkcmd_combined")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cfg = load_config(args.config)
    pcfg = load_config(args.pipeline)
    sev_cfg = load_config(pcfg["severity"])
    rules = SeverityRules(sev_cfg)
    out = cfg["outputs"]

    pts = pd.read_csv(resolve(out["points"]))
    pts = pts[pts["profile_err"] <= 5]
    op = (pts.groupby(["series", "file_image", "stage"])["man_um"]
          .agg(op_max_um="max", op_mean_um="mean").reset_index())
    op["operator"] = [rules.grade(v / 1000, MATERIAL) for v in op["op_max_um"]]
    split_of = {s: "calibration" for s in cfg["calibration_series"]}
    split_of.update({s: "test" for s in cfg["test_series"]})
    op["split"] = op["series"].map(split_of)

    keys = list(op[["series", "file_image", "stage"]].itertuples(index=False, name=None))
    worker = partial(one, mask_dir=resolve(args.masks), sev_cfg=sev_cfg, wcfg=pcfg["width"])
    res = []
    with ProcessPoolExecutor(args.workers) as ex:
        for i, r in enumerate(ex.map(worker, keys), 1):
            res.append(r)
            if i % 24 == 0 or i == len(keys):
                print(f"{i}/{len(keys)} images", flush=True)

    df = op.merge(pd.DataFrame(res), on=["series", "file_image", "stage"]).fillna(0)
    df["agree"] = df["operator"] == df["ours"]
    tables = resolve(out["tables_dir"])
    df.round(2).to_csv(tables / "severity_per_image.csv", index=False)

    order = [lv for lv in rules.order if lv in set(df["operator"]) | set(df["ours"])] + ["none"]
    rows = []
    for split, d in list(df.groupby("split")) + [("all", df)]:
        tab = pd.crosstab(d["operator"], d["ours"]).reindex(index=order, columns=order, fill_value=0)
        tab = tab.loc[tab.sum(axis=1) > 0, tab.sum(axis=0) > 0]
        tab.insert(0, "split", split)
        rows.append(tab.reset_index().rename(columns={"operator": "operator \\ ours"}))
        print(f"\n{split}: agreement {100 * d['agree'].mean():.1f}% of {len(d)} images")
        print(tab.drop(columns="split").to_string())
    pd.concat(rows).to_csv(tables / "severity_agreement.csv", index=False)


if __name__ == "__main__":
    main()
