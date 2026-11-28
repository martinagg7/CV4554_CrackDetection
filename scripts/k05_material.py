"""krkCMd step 05: external test of the material classifier.

Every krkCMd specimen is concrete, so this is a test on a dataset the
classifier never saw (different source, camera and scale). The ideal answer
is "concrete" everywhere.

The classifier was trained on OmniCrack30k photos that show decimetres to
metres of surface, while one krkCMd scan shows ~37 x 25 mm. So the stage-1
page of each scan is classified at several "views" (field of view per input):
  whole       the whole scan (37 x 25 mm), like the classifier's eval transform
  tile_<N>    non-overlapping N x N px tiles (N x 3.97 um wide), each resized
              to the classifier input; one prediction per tile, majority vote
Grey conversion and the eval transform are the same as in training.

Outputs:
  results/krkcmd/material_tiles.csv    one row per image, view and tile
  results/krkcmd/material_summary.csv  per view: share of tiles and of images
                                       (majority vote) predicted as each class
"""

import argparse

import numpy as np
import pandas as pd
import torch
from PIL import Image

from crackseg.config import load_config, resolve
from crackseg.krkcmd import PIXEL_UM, open_stage
from crackseg.material.data import build_transforms
from crackseg.material.model import build_model


def views(img, tile_sizes):
    """Yield (view, tile index, RGB array) for the whole image and each tiling."""
    yield "whole", 0, img
    h, w = img.shape[:2]
    for n in tile_sizes:
        k = 0
        for y in range(0, h - n + 1, n):
            for x in range(0, w - n + 1, n):
                yield f"tile_{n}", k, img[y:y + n, x:x + n]
                k += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/krkcmd.yaml")
    parser.add_argument("--material-config", default="configs/material.yaml")
    parser.add_argument("--run", default="finetune_gray")
    parser.add_argument("--tiles", type=int, nargs="+", default=[512, 1024, 2048])
    args = parser.parse_args()
    cfg, mcfg = load_config(args.config), load_config(args.material_config)
    root, out_dir = resolve(cfg["data_root"]), resolve(cfg["outputs"]["tables_dir"])

    ckpt = torch.load(resolve(mcfg["outputs"]["weights_dir"]) / args.run / "best.pt",
                      map_location="cpu", weights_only=False)
    classes = ckpt["classes"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(len(classes), ckpt["regime"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(device)
    tf = build_transforms(False, ckpt["crop"])
    gray = ckpt["color"] == "gray"

    rows = []
    for tif in sorted((root / "images").glob("*/*.tif")):
        img = np.ascontiguousarray(open_stage(tif, 1))
        batch, meta = [], []
        for view, k, arr in views(img, args.tiles):
            pil = Image.fromarray(arr)
            pil = pil.convert("L").convert("RGB") if gray else pil
            batch.append(tf(pil))
            meta.append((view, k))
        probs = []
        with torch.no_grad():
            for i in range(0, len(batch), 64):
                x = torch.stack(batch[i:i + 64]).to(device)
                probs.append(torch.softmax(model(x).float(), 1).cpu().numpy())
        probs = np.concatenate(probs)
        for (view, k), p in zip(meta, probs):
            rows.append({"series": tif.parent.name, "file": tif.stem, "view": view, "tile": k,
                         "pred": classes[int(p.argmax())],
                         **{f"p_{c}": round(float(v), 4) for c, v in zip(classes, p)}})
        print(f"{tif.stem}: " + "  ".join(
            f"{v}={np.mean([r['pred'] == 'concrete' for r in rows if r['file'] == tif.stem and r['view'] == v]):.0%}"
            for v in ["whole"] + [f"tile_{n}" for n in args.tiles]), flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "material_tiles.csv", index=False)
    order = ["whole"] + [f"tile_{n}" for n in args.tiles]
    summary = []
    for view in order:
        d = df[df["view"] == view]
        votes = d.groupby("file")["pred"].agg(lambda s: s.value_counts().idxmax())
        n = int(view.split("_")[1]) if view != "whole" else None
        row = {"view": view,
               "field_of_view_mm": f"{n * PIXEL_UM / 1000:.1f}" if n else "37.5 x 25.0",
               "n_tiles": len(d), "n_images": d["file"].nunique()}
        row.update({f"tiles_{c}": round((d["pred"] == c).mean(), 3) for c in classes})
        row.update({f"images_{c}": round((votes == c).mean(), 3) for c in classes})
        summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(out_dir / "material_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
