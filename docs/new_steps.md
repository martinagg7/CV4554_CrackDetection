# New steps: automatic width, test split, material voting, severity, pipeline

All commands from the repository root, environment `crack-detection` active.
Nothing here changes the existing results; new files only, plus a 2-line change
in `scripts/04_summarize.py` (table names use the split instead of a fixed
`validation_`, so the validation tables keep their names).

## 1. Width code check (CPU, ~40 s)

```bash
python tests/test_width.py
```
Synthetic cracks of known width (2-40 px, any angle, curved, tapered,
branched). Expected: `ALL: ... MAE=0.23 px  p95=0.64 px` and `ok`.
(`tests/` is in .gitignore; use `git add -f tests/test_width.py` to version it.)

## 2. krkCMd: automatic width, no operator line (CPU, ~25 min with 2 workers)

```bash
python scripts/k08_skeleton_width.py --workers 4
```
Uses the versioned masks `results/predictions/krkcmd_combined/`. Outputs
`results/krkcmd/skeleton_widths.csv`, `skeleton_summary.csv`,
`skeleton_scans.csv`. Already run once; the CSVs are included.

Result, points with a crack (MANwidth > 0), x2 + x4 masks, error vs operator in µm:

| Split | Method | Uses operator line | Missed | MAE | Median AE | Bias (detected) |
|---|---|---|---|---|---|---|
| calibration | w_run (k07) | yes | 17.4% | 51.2 | 19.9 | +22.4 |
| calibration | w_line_sub | yes | 11.0% | 42.9 | 19.5 | +19.8 |
| calibration | **w_auto** | **no** | 11.9% | 47.7 | 21.8 | +3.3 |
| test | w_run (k07) | yes | 7.8% | 63.6 | 35.7 | +47.7 |
| test | w_line_sub | yes | 2.3% | 54.5 | 32.8 | +45.3 |
| test | **w_auto** | **no** | 2.6% | 63.1 | 37.9 | +14.1 |
| test | DLMwidth (trained on krkCMd) | n/a | 0.0% | 19.5 | 10.2 | -8.0 |

- The fully automatic width (no operator line) is as accurate as reading the
  width on the operator's line (test MAE 63.1 vs 63.6 µm), misses fewer
  cracks (2.6% vs 7.8%) and is much less biased (+14 vs +48 µm).
- Sub-pixel edges alone (w_line_sub vs w_run) lower the test MAE by ~9 µm.
- Our direction differs from the operator's line by 6.3° (median).
- 16.5% of matches had no measured skeleton point nearby (branch or end
  point) and use 2 x distance transform instead (`fallback` column).
- Healed points (MANwidth = 0): the mask still shows a crack at 38% of them,
  with a median width of ~78 µm (DLMwidth gives ~6 µm there): the model
  draws the healed scar as crack.
- Whole-mask statistics (`skeleton_scans.csv`) do NOT follow the healing well
  (stage 6 = 95% of stage 1 vs 70% for the operator; r = 0.39): when a crack
  partly closes, the closed parts disappear from the mask and the remaining
  parts are the wide ones. Healing must be tracked at fixed points, as in k07.

## 3. OmniCrack30k test split, chosen fold only (GPU)

```bash
python scripts/01_sample_validation.py --config configs/test.yaml   # list of all 4,582 test images
python scripts/02_predict.py         --config configs/test.yaml --models fold_1
python scripts/03_evaluate.py        --config configs/test.yaml --models fold_1
python scripts/04_summarize.py       --config configs/test.yaml
python scripts/05_make_figures.py    --config configs/test.yaml --model fold_1
python scripts/06_width_agreement.py --config configs/test.yaml --model fold_1
```
Optional reference: add `ensemble` to `--models` in 02 and 03 (~5x slower).
Step 06 compares the width measured on the predicted mask with the width
measured on the reference annotation, point by point, in pixels
(`results/metrics/test_width_agreement.csv`).

## 4. Material classifier with multi-scale voting (GPU or CPU)

`crackseg.material.predict.MaterialClassifier` averages the softmax of the
whole image and of tiles of 1/2, 1/4 and 1/8 of the short side. The rule has
no tuned parameter. With the existing k05 tiles the same averaging gives 89%
concrete on krkCMd (whole image: 64%). Confidence below
`min_material_confidence` (configs/severity.yaml) -> `uncertain`.

## 5. Severity

`configs/severity.yaml` holds the team table (2026-12-02), in mm, upper
bounds inclusive (concrete: <= 0.3 minor, 0.3-0.6 moderate, > 0.6 severe;
asphalt 6 / 19; masonry 5 / 15; stone 1 / 5; ceramic 0.2 / 1; steel: any
crack -> evaluation_required). Material `uncertain` -> the lowest threshold of
each boundary among the 3-level materials: 0.2 / 0.6 mm.

Grading (`grading: local`, default): every stretch of crack is graded by its
LOCAL width (median over 0.5 mm of skeleton, `local_window_mm`); a crack takes
the level of its worst stretch and the image the level of its worst crack. The
report gives the length of crack at each level. Near crack ends, where no
normal can be fitted, the width is the diameter of the largest inscribed
circle (not at junctions, where that circle is wider than the crack).
Fragments shorter than `min_length_mm` (1 mm) are not graded.
`grading: per_crack` grades each connected crack on the p95 of its widths.
Check: `python tests/test_severity.py`.

### krkCMd: our severity vs the operator (`scripts/k09_severity_agreement.py`)

```bash
python scripts/k09_severity_agreement.py --workers 2      # CPU, ~10 min
```
Our grade of each of the 216 images (masks x2+x4, concrete) vs the same
thresholds applied to the widest operator measurement of that image.
Outputs `results/krkcmd/severity_per_image.csv`, `severity_agreement.csv`.

| Split | Images | Same grade |
|---|---|---|
| calibration | 144 | 64.6% |
| test | 72 | 56.9% |
| all | 216 | 62.0% |

All images (rows: operator, columns: ours):

| | minor | moderate | severe | none |
|---|---|---|---|---|
| minor | 47 | 24 | 5 | 7 |
| moderate | 4 | 79 | 24 | 0 |
| severe | 1 | 17 | 8 | 0 |

- Disagreements are mostly one level UP (moderate -> severe): consistent with
  the positive width bias when a crack is detected (+14 µm on test, k08).
- The operator measures only on a grid of lines (~90-150 points per scan); a
  wider stretch between lines is invisible to him, so some of our 'severe'
  grades may be real.
- 'none': no crack left in the mask (healed or missed) where the operator
  still measures a thin crack.
- Known failure: a compact non-crack blob segmented as crack at the scan edge
  (CMd_0.28_20mths Image1 stage 4) is graded 'severe' and sets the grade of
  the whole image.

## 6. End-to-end pipeline

```bash
python scripts/run_pipeline.py photo.jpg --mm-per-px 0.05
python scripts/run_pipeline.py folder/ --mm-per-px 0.05 --out results/pipeline
python scripts/run_pipeline.py big.png --scale 2 --mm-per-px 0.00397     # very zoomed-in images
python scripts/run_pipeline.py img.png --mask mask.png --material concrete --mm-per-px 0.1
python scripts/run_pipeline.py scan.png --mask mask.png --material concrete --mm-per-px 0.00397   # krkCMd, real scale
```
The figure has three panels: the image, the cracks coloured by severity
(local width; grey = not graded), and the width along the skeleton.
Per image: mask, widths CSV, JSON report (material, cracks, widths, severity),
and a 3-panel figure. `summary.csv` collects all images.
Weights expected at `models/nnUNetTrainer__nnUNetPlans__2d/` and
`models/material/finetune_gray/best.pt` (paths in `configs/pipeline.yaml`).
