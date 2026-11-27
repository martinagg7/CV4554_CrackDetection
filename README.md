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
tests/            unit tests (pytest)
data/             datasets – NOT versioned, see data/README.md
models/           model weights – NOT versioned
results/          metrics CSVs (versioned); predictions/ is NOT versioned
figures/          figures for the report
docs/             notes; third-party PDFs are NOT versioned
```

## Phase 1: fold selection on OmniCrack30k validation

```bash
python scripts/01_sample_validation.py   # fixed image list (seed 42, ≤100 per subset)
python scripts/02_predict.py             # masks for fold_0..fold_4 and the ensemble (GPU)
python scripts/03_evaluate.py            # TP/FP/FN per image vs annotations and centerlines
python scripts/04_summarize.py           # metrics per material/subset, fold selection
python scripts/05_make_figures.py        # TP/FP/FN overlays for the chosen fold
```

All steps read `configs/validation.yaml`.
