# Crack width in concrete, from pixels to micrometres

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)
![nnU-Net](https://img.shields.io/badge/nnU--Net-v2.5.2-2F6DB5)
![OmniCrack30k](https://img.shields.io/badge/OmniCrack30k-pretrained-6A5ACD)
![ResNet-18](https://img.shields.io/badge/ResNet--18-torchvision-EE4C2C)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![scikit-image](https://img.shields.io/badge/scikit--image-F7931E)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C)
![CUDA](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white)
![conda](https://img.shields.io/badge/conda-44A833?logo=anaconda&logoColor=white)

## Overview

ECE 4554/5554 Computer Vision project. A segmentation network tells *where* a
crack is, in pixels; this project turns that mask into a crack **width in
micrometres** and checks it against manual measurements on real concrete.

- **Segmentation:** the pretrained nnU-Net of OmniCrack30k; fold 1 was chosen
  on its validation split with a centreline metric (clIoU4px).
- **Real concrete:** applied to krkCMd, laboratory scans of self-healing concrete
  with a known pixel size (3.97 µm) and 19,098 widths measured by an operator.
  The scans are downscaled x2 for the model (x2 + x4 for very wide cracks) and
  the masks are brought back to full size; they follow the healing of the
  cracks stage by stage.
- **Width measurement:** skeleton + perpendicular sub-pixel width on the masks,
  fully automatic (63 µm mean error against the operator on the test series),
  and severity graded by local width.
- **Extra:** a ResNet-18 that classifies the surface material (6 classes), so
  that severity thresholds can depend on the material.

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

## Choosing the segmentation model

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

## Applying the model to krkCMd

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

- With both sets of masks, the crack is narrower in stage 6 than in stage 1 in
  **36 of 36 scans** (operator: 33 of 36), without the model ever being trained
  on krkCMd.
- The model exaggerates the closing somewhat; the x2 + x4 masks stay closer to
  the operator (stage-by-stage correlation 0.83 vs 0.77 for x2).

## Measuring the width

The width is measured on the mask alone, at every point of the crack, without
the operator's lines (`src/crackseg/width.py`):

1. **Clean** the mask (remove small blobs).
2. **Skeleton:** thin the mask to a 1-pixel centre line.
3. **Local direction:** PCA of the skeleton points around each point gives the
   crack direction; the normal is perpendicular to it.
4. **Sub-pixel edges:** sample the mask along the normal every 0.25 px; the two
   edges are where the profile crosses 0.5, and the width is the distance
   between them.
5. **Micrometres:** width in px × 3.96875 µm (krkCMd, 6,400 dpi).

![Skeleton, normals and the width between the two edges](figures/readme/width_method.png)

On synthetic cracks of known width (2–40 px, any angle, curved, tapered,
branched) the mean error is **0.23 px**.

**krkCMd test series** (5,304 points with a crack, x2 + x4 masks), error against
the operator:

| Method | Uses the operator's line | MAE (µm) | Median error (µm) | Cracks missed |
|---|---|---|---|---|
| Constant baseline (always 151 µm) | no | 137.6 | 107.2 | 0% |
| **Ours, automatic** | **no** | **63.1** | **37.9** | **2.6%** |
| Ours, on the operator's line | yes | 54.5 | 32.8 | 2.3% |
| AEDwidth (krkCMd authors, analytic) | yes | 51.1 | 31.8 | 1.0% |
| DLMwidth (krkCMd authors, CNN trained on krkCMd) | yes | 19.5 | 10.2 | 0.0% |

The automatic width needs no reference line, so it works on any image; read on
the operator's line, the same method comes close to the authors' analytic
method.

**Severity.** Each stretch of crack is graded by its local width with the
material's thresholds (concrete: ≤ 0.3 mm minor, 0.3–0.6 mm moderate,
> 0.6 mm severe; `configs/severity.yaml`). On the 216 krkCMd images the grade
matches the one given by the operator's widest measurement in 62% of the
images.

![Severity by local width and width along the skeleton](figures/readme/width_severity_scan.jpg)

The full system runs on any image: `scripts/run_pipeline.py` (mask, material,
widths, severity, JSON report and figure).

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
src/crackseg/      reusable code: data, model wrapper, metrics, plots, krkcmd.py, width.py, severity.py, material/
scripts/           runnable steps: 01-05 model choice, m01-m04 classifier, k01-k07 krkCMd, run_pipeline.py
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
