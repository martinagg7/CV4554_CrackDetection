# CV4554_CrackDetection

Measuring crack width in physical units (µm / mm) from segmentation masks.

Segmentation models tell *where* a crack is (in pixels), not *how wide* it is.
This project converts the mask of a pretrained nnU-Net (OmniCrack30k) into a
calibrated width and validates it against manual reference measurements
(krkCMd) and synthetic cracks of known width.

## Phases

1. **Check the segmentation model** – pretrained OmniCrack30k nnU-Net on its own
   validation/test data; choose one fold.
2. **Apply it to krkCMd** – concrete scans with known pixel size (3.96875 µm).
3. **Measure width** – skeleton + perpendicular width (OpenCV / scikit-image),
   convert to µm, compare with the operator reference.
4. **Validate calibration** – synthetic cracks of known width with an ArUco marker.

## Repository layout

```
src/crackseg/     reusable code (data loading, model wrapper, metrics, plots)
scripts/          runnable steps, numbered in execution order
configs/          paths and parameters (YAML)
data/             datasets – NOT versioned, see data/README.md
models/           model weights – NOT versioned
results/          metrics CSVs (versioned); predictions/ only keeps the final
                  krkCMd masks (krkcmd/, krkcmd_combined/)
figures/          figures for the report (krkCMd inspection figures NOT versioned)
docs/             notes; third-party PDFs are NOT versioned
```

## Environment

```bash
conda env create -f environment.yml
conda activate crack-detection
pip install --no-deps -e ../omnicrack30k   # official code, cloned next to this repo
pip install -e .                           # this project (package crackseg)
```

See the comments in `environment.yml` (GPU / PyTorch notes).

## Phase 1: fold selection on OmniCrack30k validation

```bash
python scripts/01_sample_validation.py   # fixed image list (seed 42, ≤100 per subset)
python scripts/02_predict.py             # masks for fold_0..fold_4 (GPU)
python scripts/03_evaluate.py            # TP/FP/FN per image vs annotations and centerlines
python scripts/04_summarize.py           # clIoU4px / clPrecision / clRecall per material and subset
# -> choose the fold manually from the tables in results/metrics/
python scripts/05_make_figures.py --model fold_X   # original | authors' mask | our mask
```

All steps read `configs/validation.yaml`. Chosen model: **fold_1** (best
clIoU4px on concrete, 68.1%, and best mean across materials, 59.0%).

## Phase 2: apply the model to krkCMd

krkCMd scans are 6400 dpi (1 px = 3.96875 µm), so cracks are tens to hundreds
of pixels wide. Each scan is downscaled x2 for the model and the crack
probability is resized back to full resolution, so masks match the scans
pixel by pixel. Settings in `configs/krkcmd.yaml`.

```bash
python scripts/k01_build_points.py       # join krkCMd_table.csv with the ROI lines -> results/krkcmd/points.csv
python scripts/k02_scale_test.py         # segment a sample at x1..x4, read widths on the operator lines
python scripts/k03_choose_scale.py       # compare scales vs MANwidth (calibration vs test series) -> x2
python scripts/k04_predict_masks.py      # 216 full-size masks at x2 -> results/predictions/krkcmd/
python scripts/k04_predict_masks.py --scale 4 --out results/predictions/krkcmd_x4
python scripts/k07_combine_scales.py     # x2 + x4 for cracks wider than T, T chosen on calibration
python scripts/k07_combine_scales.py --write 300   # -> results/predictions/krkcmd_combined/
python scripts/k06_mask_figures.py       # original | mask | painted crack, one figure per scan and stage
python scripts/k05_material.py           # material classifier on the krkCMd scans
```

Mask names follow the TIF file (`<series>_Image<N>_stage<k>.png`); in 12 scans
the file number differs from the table's image number, see `file_image` in
`points.csv`. Width read-outs in k02/k03/k07 are a provisional check of the
masks; the width measurement itself is phase 3.

## Extra: surface-material classifier

ResNet-18 (ImageNet) classifying 6 materials (asphalt, concrete, steel, masonry,
stone, ceramic) from OmniCrack30k sub-datasets. Settings in `configs/material.yaml`.

```bash
python scripts/m01_build_split.py                            # train/val/test + GAPS384 holdout
python scripts/m02_train.py --regime head --color gray       # only the last layer
python scripts/m02_train.py --regime finetune --color gray   # whole network
python scripts/m03_evaluate.py --run head_gray               # per-class accuracy, F1, confusion matrix
python scripts/m03_evaluate.py --run finetune_gray
python scripts/m04_compare.py                                # all runs side by side
```
