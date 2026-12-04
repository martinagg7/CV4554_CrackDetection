"""End-to-end: image -> crack mask -> width -> material -> severity.

  python scripts/run_pipeline.py photo.jpg --mm-per-px 0.05
  python scripts/run_pipeline.py folder/ --mm-per-px 0.05 --scale 2 --out results/pipeline
  python scripts/run_pipeline.py scan.png --mask mask.png --mm-per-px 0.00397 --material concrete

Steps
  1. Segmentation: nnU-Net (configs/pipeline.yaml, fold 1). With --scale k the
     image is downscaled k times for the model and the crack probability is
     brought back to full size before thresholding (as for krkCMd: use it when
     cracks are much wider than ~20 px). --mask skips the model.
  2. Width: skeleton + perpendicular sub-pixel width (crackseg.width).
  3. Material: ResNet-18 with multi-scale voting (crackseg.material.predict),
     or --material to set it by hand. Low confidence -> 'uncertain'.
  4. Severity: thresholds of configs/severity.yaml per material, per crack
     (connected component); the image gets the worst crack's grade.
     Without --mm-per-px only pixel widths are given and nothing is graded.

Outputs in --out, per image <name>:
  <name>_mask.png      crack = white, full size
  <name>_widths.csv    x, y, width (px and mm) at every measured skeleton point
  <name>_report.json   material, per-crack widths and severity, overall grade
  <name>_figure.png    image | mask coloured by severity | width along the skeleton
and summary.csv with one row per image.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from crackseg.config import load_config, resolve
from crackseg.data import read_image, read_mask, write_mask
from crackseg.severity import SeverityRules, grade_cracks, overall
from crackseg.width import measure_widths, remove_small, summarize

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
SEVERITY_COLORS = {"minor": (46, 160, 67), "moderate": (240, 180, 0), "severe": (220, 50, 32),
                   "evaluation_required": (150, 0, 200)}


def segment(model, image, scale, threshold):
    h, w = image.shape[:2]
    small = image if scale == 1 else cv2.resize(image, (round(w / scale), round(h / scale)),
                                                interpolation=cv2.INTER_AREA)
    _, prob = model.predict(small)
    if scale != 1:
        prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
    return prob >= threshold


def make_figure(path, image, mask, meas, cracks, rules, material, mm_per_px, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import ndimage

    h, w = mask.shape
    f = max(1, int(np.ceil(max(h, w) / 2000)))          # keep figures light
    img = image[::f, ::f]
    over = np.stack([img] * 3, -1) if img.ndim == 2 else img.copy()
    if cracks and rules is not None:
        from crackseg.severity import local_levels
        lab, _ = ndimage.label(mask, structure=np.ones((3, 3)))
        lab = lab[::f, ::f]
        over[lab > 0] = (150, 150, 150)               # not graded (too short): grey
        _, names, _ = rules.rule_for(material)
        if rules.mode == "local":
            # every crack pixel takes the level of the nearest measured skeleton point
            _, lvl = local_levels(meas, mm_per_px, material, rules)
            seeds = np.zeros(lab.shape, bool)
            py = np.clip((meas["y"] / f).astype(int), 0, lab.shape[0] - 1)
            px = np.clip((meas["x"] / f).astype(int), 0, lab.shape[1] - 1)
            seeds[py, px] = True
            level_img = np.full(lab.shape, -1, int)
            level_img[py, px] = lvl
            _, (iy, ix) = ndimage.distance_transform_edt(~seeds, return_indices=True)
            nearest = level_img[iy, ix]
            graded = np.isin(lab, [c["crack_id"] for c in cracks])
            for i, name in enumerate(names):
                over[graded & (nearest == i)] = SEVERITY_COLORS.get(name, (0, 0, 255))
        else:
            for c in cracks:
                over[lab == c["crack_id"]] = SEVERITY_COLORS.get(c["severity"], (0, 0, 255))
    else:
        over[mask[::f, ::f]] = (0, 120, 255)
    fig, ax = plt.subplots(1, 3, figsize=(18, 6 * h / w + 0.8))
    ax[0].imshow(img, cmap="gray"); ax[0].set_title("Image")
    ax[1].imshow(over)
    ax[1].set_title(("Severity by local width" if rules is not None and rules.mode == "local"
                     else "Cracks coloured by severity") if cracks else "Mask")
    if cracks:
        from matplotlib.patches import Patch
        used = sorted({lv for c in cracks for lv in c["length_by_severity_mm"]}, key=rules.rank)
        handles = [Patch(color=np.array(SEVERITY_COLORS[u]) / 255, label=u.replace("_", " ")) for u in used]
        handles.append(Patch(color=(150 / 255,) * 3, label="not graded (< %g mm)" % rules.min_length_mm))
        ax[1].legend(handles=handles, loc="lower right", fontsize=8, framealpha=0.85)
    ax[2].imshow(np.where(mask[::f, ::f], 200, 255).astype(np.uint8), cmap="gray", vmin=0, vmax=255)
    if len(meas["width_px"]):
        k, unit = (mm_per_px, "mm") if mm_per_px else (1.0, "px")
        sc = ax[2].scatter(meas["x"] / f, meas["y"] / f, c=meas["width_px"] * k, s=2, cmap="plasma")
        fig.colorbar(sc, ax=ax[2], fraction=0.046, pad=0.02, label=f"width ({unit})")
    ax[2].set_title("Width along the skeleton")
    for a in ax:
        a.set_axis_off()
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", help="Images or folders")
    parser.add_argument("--config", default="configs/pipeline.yaml")
    parser.add_argument("--out", default="results/pipeline")
    parser.add_argument("--mm-per-px", type=float, default=None, help="Pixel size in mm")
    parser.add_argument("--scale", type=float, default=1, help="Downscale factor for the model")
    parser.add_argument("--mask", default=None, help="Use this mask instead of the model (1 image)")
    parser.add_argument("--material", default=None, help="Set the material instead of classifying")
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)

    paths = []
    for p in map(Path, args.inputs):
        paths += sorted(q for q in p.iterdir() if q.suffix.lower() in IMAGE_EXT) if p.is_dir() else [p]
    if args.mask and len(paths) != 1:
        raise SystemExit("--mask works with a single image")

    model = None
    if not args.mask:
        from crackseg.model import CrackSegmenter, parse_model_tag
        model = CrackSegmenter(resolve(cfg["model_dir"]), parse_model_tag(cfg["model"]))
    classifier = None
    if not args.material and cfg.get("material_checkpoint"):
        from crackseg.material.predict import MaterialClassifier
        classifier = MaterialClassifier(resolve(cfg["material_checkpoint"]))
    rules = SeverityRules(load_config(cfg["severity"])) if args.mm_per_px else None
    wcfg = cfg["width"]

    summary = []
    for path in paths:
        t0 = time.perf_counter()
        image = read_image(path, cfg["channel_order"])
        mask = read_mask(args.mask) if args.mask else segment(model, image, args.scale, cfg["threshold"])
        if mask.shape != image.shape[:2]:
            raise SystemExit(f"mask {mask.shape} and image {image.shape[:2]} differ")
        mask = remove_small(mask, wcfg["min_area_px"])
        meas = measure_widths(mask, min_radius=wcfg["min_radius_px"],
                              radius_factor=wcfg["radius_factor"],
                              max_half_width=wcfg["max_half_width_px"], min_area=0,
                              fill_unmeasured=wcfg.get("fill_unmeasured", True))

        if args.material:
            mat = {"label": args.material, "confidence": None, "source": "manual"}
        elif classifier is not None:
            mat = classifier.predict(image, fractions=cfg.get("material_tile_fractions", (0.5, 0.25, 0.125)),
                                     min_confidence=rules.min_conf if rules else 0.0)
            mat["source"] = "classifier"
        else:
            mat = {"label": "uncertain", "confidence": None, "source": "none"}

        cracks, grade = [], None
        if rules is not None:
            cracks = grade_cracks(mask, meas, args.mm_per_px, mat["label"], rules)
            grade = overall(cracks, rules, mat["label"])

        name = path.stem
        write_mask(out / f"{name}_mask.png", mask)
        wdf = pd.DataFrame({"x": meas["x"], "y": meas["y"], "width_px": np.round(meas["width_px"], 3),
                            "method": np.where(meas["measured"], "normal", "inscribed_circle")})
        if args.mm_per_px:
            wdf["width_mm"] = np.round(meas["width_px"] * args.mm_per_px, 5)
        wdf.to_csv(out / f"{name}_widths.csv", index=False)
        s = summarize(meas["width_px"])
        report = {"image": str(path), "shape": list(mask.shape), "scale": args.scale,
                  "mm_per_px": args.mm_per_px, "crack_fraction": float(mask.mean()),
                  "width_px": s, "material": mat, "severity": grade,
                  "severity_provisional": bool(rules.placeholder) if rules else None,
                  "cracks": cracks, "seconds": round(time.perf_counter() - t0, 1)}
        (out / f"{name}_report.json").write_text(json.dumps(report, indent=2, default=float))
        if not args.no_figure:
            title = (f"{name} | material: {mat['label']}"
                     + (f" ({mat['confidence']:.2f})" if mat.get("confidence") else "")
                     + (f" | severity: {grade}" + (" (PROVISIONAL)" if rules.placeholder else "")
                        if rules else ""))
            make_figure(out / f"{name}_figure.png", image, mask, meas, cracks, rules,
                        mat["label"], args.mm_per_px, title)
        k = args.mm_per_px or 1.0
        summary.append({"image": name, "material": mat["label"], "material_conf": mat.get("confidence"),
                        "n_cracks": len(cracks), "severity": grade,
                        "width_median": s["median"] * k, "width_p95": s["p95"] * k,
                        "width_max": s["max"] * k, "unit": "mm" if args.mm_per_px else "px"})
        print(f"{name}: material={mat['label']} cracks={len(cracks)} severity={grade} "
              f"p95={s['p95'] * k:.3f}{'mm' if args.mm_per_px else 'px'} ({report['seconds']}s)",
              flush=True)
    # merge with an existing summary (one row per image, the newest run wins)
    path = out / "summary.csv"
    df = pd.DataFrame(summary)
    if path.exists():
        old = pd.read_csv(path)
        df = pd.concat([old[~old["image"].isin(df["image"])], df], ignore_index=True)
    df.sort_values("image").round(4).to_csv(path, index=False)


if __name__ == "__main__":
    main()
