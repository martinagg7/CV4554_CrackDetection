# Crack width in concrete, from pixels to micrometres

ECE 4554/5554 Computer Vision project. A pretrained segmentation network tells
*where* a crack is; this project turns its mask into a crack **width in
micrometres** and checks it against manual measurements on real concrete
specimens.

| Step | What | Status |
|---|---|---|
| Phase 1 | Choose one model (fold) of the pretrained OmniCrack30k nnU-Net | Done: **fold 1** |
| Phase 2 | Apply it to krkCMd (concrete scans with a known pixel size) | Done: 216 full-size masks |
| Phase 3 | Measure the width (skeleton + perpendicular) and compare with the operator | In progress |
| Phase 4 | Synthetic cracks of known width with an ArUco marker | Not started |
| Extra | Classify the surface material (6 classes) | Done |

## Tools

| Tool | Version | Used for |
|---|---|---|
| Python | 3.12 | everything |
| PyTorch / torchvision | 2.11 / 0.26 (CUDA 12.8) | inference and training on GPU (NVIDIA RTX 5060) |
| nnU-Net v2 | 2.5.2 | segmentation network of OmniCrack30k |
| [omnicrack30k](https://github.com/ben-z-original/omnicrack30k) | official repo | pretrained weights and inference code |
| ResNet-18 (torchvision, ImageNet weights) | | material classifier |
| OpenCV, scikit-image, SciPy | | image resizing, skeletons, distance transforms, line profiles |
| tifffile | | reading the 6-page krkCMd TIF scans without loading them whole |
| NumPy, pandas, matplotlib | | tables, metrics, figures |
| conda | | environment (`environment.yml`) |

## Datasets

### OmniCrack30k (training data of the segmentation model)

Benz & Rodehorst, *OmniCrack30k: A Benchmark for Crack Segmentation and the
Reasonable Effectiveness of Transfer Learning*, CVPR Workshops 2024.

- About **30,000 images** from more than 20 public crack datasets (22,158
  training, 3,277 validation, 4,582 test), with pixel annotations.
- Many materials: concrete (S2DS, UAV75), asphalt (CFD, CRACK500, GAPS384…),
  steel, masonry, ceramic, stone, and mixed or "in the wild" scenes.
- The authors trained an **nnU-Net with 5-fold cross-validation**: 5 complete
  models (`fold_0`…`fold_4`). We use their weights unchanged.

Example predictions of fold 1 on the validation split:

![OmniCrack30k examples](figures/readme/omnicrack_examples.jpg)

### krkCMd (real concrete with manual width measurements)

Jakubowski & Tomczak, *Dataset for developing deep learning models to assess
crack width and self-healing progress in concrete*, Scientific Data 12, 165
(2025). Data: [Zenodo 14568863](https://zenodo.org/records/14568863), CC-BY-4.0.

- Laboratory study of **self-healing concrete**: specimens were cracked, left to
  heal, and the **same area was scanned 6 times** (6 stages, aligned pixel by
  pixel, stored as one 6-page TIF).
- **36 scans** in 4 series × 6 stages = **216 images** of 9,448 × ~6,300 px
  (about 37 × 25 mm), scanned at 6,400 dpi: **1 px = 3.97 µm**.
- An operator measured the crack width by hand at 3,183 points in every stage:
  **19,098 reference widths** (MANwidth), along lines perpendicular to the crack.
  The authors' automatic methods (DLMwidth, AEDwidth) are given too.

![The same point in the 6 stages](figures/readme/krkcmd_stages.jpg)

Only the crack changes between stages: it narrows and fills with white crystals.

Download and folder layout: see [data/README.md](data/README.md).

## Phase 1: choosing the model

Each fold was run on a fixed sample of the OmniCrack30k validation split (up to
100 images per sub-dataset, 1,045 images, never used to train any fold).
Because each dataset draws cracks with a different thickness (1 px in UAV75,
~25 px in CRACK500), masks are compared on their **centreline** with a 4 px
tolerance: **clIoU4px** = TP / (TP + FP + FN), plus clPrecision and clRecall.

clIoU4px per material (%):

| Fold | Concrete | Asphalt | Steel | Masonry | Ceramic | In the wild | Mixed | Mean |
|---|---|---|---|---|---|---|---|---|
| fold_0 | 67.7 | 59.0 | 65.7 | 27.3 | 46.8 | 35.4 | 83.4 | 55.0 |
| **fold_1** | **68.1** | 60.1 | 66.4 | **40.2** | **57.6** | **37.6** | 83.4 | **59.0** |
| fold_2 | 65.2 | 60.1 | 66.3 | 29.8 | 50.9 | 36.3 | 83.5 | 56.0 |
| fold_3 | 67.5 | 60.2 | 66.7 | 29.0 | 44.0 | 36.5 | 83.5 | 55.4 |
| fold_4 | 67.5 | 59.8 | 67.6 | 31.2 | 52.6 | 35.9 | 83.4 | 56.9 |

**Fold 1** was chosen: best on concrete (the material of krkCMd), by a small
margin, and clearly best on the mean across materials.

## Phase 2: the model on krkCMd

### The zoom problem

The model learned cracks a few pixels wide. krkCMd is far more zoomed in: with
the same number of pixels, a krkCMd crop shows only 4 × 4 mm and the crack is a
black band about 100 px wide.

![OmniCrack30k vs krkCMd](figures/readme/zoom_comparison.jpg)

### Pipeline: shrink for the model, measure at full size

```
scan 9448 x 6305 px (3.97 um/px)
  -> downscale x2           4724 x 3152 px (7.94 um/px)
  -> nnU-Net fold 1         crack probability per pixel
  -> resize probability x2  9448 x 6305 px (3.97 um/px)
  -> threshold 0.5          mask, same size as the scan
```

The probability (not the black-and-white mask) is resized, so the crack edge
stays smooth. The mask matches the scan pixel by pixel, so widths are measured
at 3.97 µm per pixel; each edge keeps an uncertainty of about ±8 µm.

**Why x2.** The same crack at four reductions: at x1 the model marks only
pieces of the crack; from x2 on, the whole crack.

![Same crack at x1, x2, x3, x4](figures/readme/krkcmd_scales.jpg)

The scale was chosen against the operator: a sample of 320 points was segmented
at x1–x4 and the width read on the operator's lines. x2 had the lowest error and
is significantly better than x1 and x4 (bootstrap). Calibration and test use
different series, because the same crack appears in all 6 stages.

**x2 + x4 for very wide cracks.** Cracks wider than ~250 µm (over 30 px at x2)
still come out with gaps at x2. A second pass at x4 sees them whole, so a second
set of masks uses x4 wherever the x4 mask shows a crack wider than 300 µm
(threshold chosen on the calibration series) and x2 everywhere else. On the test
series this halves the missed wide cracks (11% → 6%) at a cost of ~5 µm on thin
cracks. Both sets are kept:

| Masks | Folder | Files |
|---|---|---|
| x2 | `results/predictions/krkcmd/<series>/` | 216 PNG, white = crack |
| x2 + x4 | `results/predictions/krkcmd_combined/<series>/` | 216 PNG, white = crack |

Mask names follow the TIF file: `<series>_Image<N>_stage<k>.png`. In 12 scans
the file number differs from the image number of the krkCMd table; the column
`file_image` of `results/krkcmd/points.csv` links them.

Example (x2 + x4 masks), scan CMd_0.28_2mths Image6, stage 1 and stage 6:

![Original, mask and painted crack, stage 1](figures/readme/krkcmd_masks_stage1.jpg)
![Original, mask and painted crack, stage 6](figures/readme/krkcmd_masks_stage6.jpg)

### The masks follow the healing

If the cracks heal, the masks should show less crack in the later stages. For
each scan, the mean width at its operator points was computed in every stage
and expressed as % of stage 1 (operator: MANwidth; model: crack pixels crossed
by the operator's line × 3.97 µm).

![Mean width per stage](figures/readme/healing_width.png)

Mean width as % of stage 1, per series (median of its scans):

| Series (scans) | Method | Stage 1 | Stage 2 | Stage 3 | Stage 4 | Stage 5 | Stage 6 |
|---|---|---|---|---|---|---|---|
| CMd_0.23_2mths (8) | Operator | 100 | 82 | 81 | 71 | 70 | 74 |
| | Model x2 | 100 | 63 | 63 | 61 | 60 | 58 |
| | Model x2 + x4 | 100 | 69 | 66 | 71 | 69 | 68 |
| CMd_0.23_20mths (8) | Operator | 100 | 94 | 79 | 69 | 74 | 73 |
| | Model x2 | 100 | 88 | 78 | 64 | 60 | 65 |
| | Model x2 + x4 | 100 | 91 | 78 | 60 | 52 | 64 |
| CMd_0.28_2mths (16) | Operator | 100 | 55 | 43 | 49 | 35 | 45 |
| | Model x2 | 100 | 42 | 39 | 37 | 32 | 36 |
| | Model x2 + x4 | 100 | 45 | 39 | 41 | 39 | 41 |
| CMd_0.28_20mths (4) | Operator | 100 | 86 | 87 | 85 | 87 | 85 |
| | Model x2 | 100 | 100 | 98 | 96 | 94 | 89 |
| | Model x2 + x4 | 100 | 104 | 97 | 94 | 94 | 88 |
| **All 36 scans** | **Operator** | 100 | 79 | 69 | 63 | 63 | **70** |
| | **Model x2** | 100 | 66 | 62 | 57 | 52 | **48** |
| | **Model x2 + x4** | 100 | 68 | 63 | 57 | 56 | **58** |

- With both sets of masks, the crack is narrower in stage 6 than in stage 1 in
  **36 of 36 scans** (operator: 33 of 36), without the model ever being trained
  on krkCMd.
- The series that heals most (CMd_0.28_2mths) and the one that barely changes
  (CMd_0.28_20mths) are the same for the operator and for the model.
- The model exaggerates the closing somewhat; the x2 + x4 masks stay closer to
  the operator (stage-by-stage correlation 0.83 vs 0.77 for x2).

## Extra: surface-material classifier

ResNet-18 pretrained on ImageNet, 6 classes (asphalt, concrete, steel, masonry,
stone, ceramic), labels from the OmniCrack30k sub-dataset of each image,
grayscale input and strong augmentation against dataset shortcuts, balanced
sampler, 70/15/15 split per material, GAPS384 held out entirely.

| Model | Test accuracy | Test macro-F1 | GAPS384 (held out) called asphalt |
|---|---|---|---|
| Last layer only | 94.9% | 92.6% | 93.5% |
| **Full fine-tuning** (final) | **98.4%** | **97.8%** | 93.8% |

On krkCMd (all concrete, never seen) the final model says concrete in 23 of 36
scans (64%), mostly confusing it with asphalt: its training concrete is smooth
cast walls, while krkCMd shows the aggregate very close up, a granular texture
it only saw in asphalt. Details: `results/material/`, `results/krkcmd/material_summary.csv`.

## Repository layout

```
src/crackseg/      reusable code: data, model wrapper, metrics, plots, krkcmd.py, material/
scripts/           runnable steps: 01-05 phase 1, m01-m04 classifier, k01-k07 krkCMd
configs/           paths and parameters (YAML)
results/           metrics CSVs; predictions/ keeps only the final krkCMd masks
figures/           figures for the report (krkCMd inspection figures NOT versioned)
data/              datasets – NOT versioned, see data/README.md
models/            all model weights – NOT versioned
final_models/      the two final models only – NOT versioned, shared separately
docs/              notes; third-party PDFs are NOT versioned
```

## Environment

```bash
conda env create -f environment.yml
conda activate crack-detection
pip install --no-deps -e ../omnicrack30k   # official code, cloned next to this repo
pip install -e .                           # this project (package crackseg)
```

See the comments in `environment.yml` (GPU / PyTorch notes). The weights are not
in git: the nnU-Net weights come from the official repo; the two final models
are shared as `final_models/` (see its README).

## How to run

### Phase 1: fold selection on OmniCrack30k validation (`configs/validation.yaml`)

```bash
python scripts/01_sample_validation.py   # fixed image list (seed 42, ≤100 per subset)
python scripts/02_predict.py             # masks for fold_0..fold_4 (GPU)
python scripts/03_evaluate.py            # TP/FP/FN per image vs annotations and centerlines
python scripts/04_summarize.py           # clIoU4px / clPrecision / clRecall per material and subset
python scripts/05_make_figures.py --model fold_1   # original | authors' mask | our mask
```

### Phase 2: krkCMd (`configs/krkcmd.yaml`)

```bash
python scripts/k01_build_points.py       # join krkCMd_table.csv with the ROI lines -> results/krkcmd/points.csv
python scripts/k02_scale_test.py         # segment a sample at x1..x4, read widths on the operator lines
python scripts/k03_choose_scale.py       # compare scales vs MANwidth (calibration vs test series) -> x2
python scripts/k04_predict_masks.py      # 216 full-size masks at x2 -> results/predictions/krkcmd/
python scripts/k04_predict_masks.py --scale 4 --out results/predictions/krkcmd_x4
python scripts/k07_combine_scales.py               # choose T for x2 + x4 on the calibration series
python scripts/k07_combine_scales.py --write 300   # -> results/predictions/krkcmd_combined/
python scripts/k06_mask_figures.py       # original | mask | painted crack, per scan and stage
python scripts/k05_material.py           # material classifier on the krkCMd scans
```

Width read-outs in k02, k03 and k07 are a provisional check of the masks; the
width measurement itself is phase 3.

### Extra: material classifier (`configs/material.yaml`)

```bash
python scripts/m01_build_split.py                            # train/val/test + GAPS384 holdout
python scripts/m02_train.py --regime head --color gray       # only the last layer
python scripts/m02_train.py --regime finetune --color gray   # whole network
python scripts/m03_evaluate.py --run head_gray               # per-class accuracy, F1, confusion matrix
python scripts/m03_evaluate.py --run finetune_gray
python scripts/m04_compare.py                                # all runs side by side
```
