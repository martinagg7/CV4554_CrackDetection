"""Segmentation metrics computed from pixel counts.

Two comparisons are made for each image:

- centerline (MAIN): skeleton of the predicted mask vs. reference centerline,
              with a positional tolerance (4 px in the paper)
              -> clIoU, clPrecision, clRecall.
              Independent of how thick each sub-dataset drew its annotations
              (from ~1 px in UAV75/TopoDS/CrackTree260 to ~25 px in CRACK500),
              so it is comparable across all materials and folds.
- mask (informative only): predicted mask vs. annotation, no tolerance
              -> IoU, precision, recall, Dice. Depends on annotation thickness.

Per-image results are stored as counts (TP, FP, FN). Group metrics are computed
by summing counts over the group first (pooled), as the official
OmniCrack30k evaluation does, so large images weigh more than small ones.
"""

import math

import cv2
import numpy as np
from skimage.morphology import disk, thin


def confusion_counts(pred: np.ndarray, ref: np.ndarray) -> tuple:
    """(TP, FP, FN) pixel counts between two boolean masks of equal shape."""
    pred = pred.astype(bool)
    ref = ref.astype(bool)
    if pred.shape != ref.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs ref {ref.shape}")
    tp = int(np.count_nonzero(pred & ref))
    fp = int(np.count_nonzero(pred & ~ref))
    fn = int(np.count_nonzero(~pred & ref))
    return tp, fp, fn


def skeletonize(mask: np.ndarray) -> np.ndarray:
    """1-px skeleton of a mask (same `thin` as the official OmniCrack30k code)."""
    return thin(mask.astype(bool))


def centerline_maps(pred_skel: np.ndarray, ref_skel: np.ndarray,
                    tolerance: int = 4) -> dict:
    """Boolean maps of TP / FP / FN between two skeletons with a tolerance.

    Equivalent to `apply_tolerance` in the official evaluation.py:
    - tp: reference pixels with a predicted pixel within `tolerance` px.
    - fn: reference pixels without a predicted pixel within `tolerance` px.
    - fp: predicted pixels without a reference pixel within `tolerance` px.
    """
    pred_skel = pred_skel.astype(bool)
    ref_skel = ref_skel.astype(bool)
    if pred_skel.shape != ref_skel.shape:
        raise ValueError(f"Shape mismatch: pred {pred_skel.shape} vs ref {ref_skel.shape}")
    kernel = disk(tolerance).astype(np.uint8)
    pred_dil = cv2.dilate(pred_skel.astype(np.uint8), kernel).astype(bool)
    ref_dil = cv2.dilate(ref_skel.astype(np.uint8), kernel).astype(bool)
    return {"tp": ref_skel & pred_dil,
            "fp": pred_skel & ~ref_dil,
            "fn": ref_skel & ~pred_dil}


def centerline_counts(pred_skel: np.ndarray, ref_skel: np.ndarray,
                      tolerance: int = 4) -> tuple:
    """(TP, FP, FN) counts of `centerline_maps`. clIoU = TP / (TP + FP + FN)."""
    maps = centerline_maps(pred_skel, ref_skel, tolerance)
    return tuple(int(np.count_nonzero(maps[k])) for k in ("tp", "fp", "fn"))


def _div(num: float, den: float) -> float:
    return num / den if den > 0 else math.nan


def iou(tp, fp, fn) -> float:
    """Intersection over union: TP / (TP + FP + FN)."""
    return _div(tp, tp + fp + fn)


def precision(tp, fp) -> float:
    """Of the pixels predicted as crack, the fraction that is crack."""
    return _div(tp, tp + fp)


def recall(tp, fn) -> float:
    """Of the real crack pixels, the fraction that was found."""
    return _div(tp, tp + fn)


def dice(tp, fp, fn) -> float:
    """Dice / F1: 2TP / (2TP + FP + FN)."""
    return _div(2 * tp, 2 * tp + fp + fn)


def evaluate_masks(pred: np.ndarray, annotation: np.ndarray,
                   centerline: np.ndarray, tolerance: int = 4) -> dict:
    """All per-image counts for one prediction.

    `pred`, `annotation` and `centerline` are boolean (True = crack) and must
    share the same shape.
    """
    m_tp, m_fp, m_fn = confusion_counts(pred, annotation)
    c_tp, c_fp, c_fn = centerline_counts(skeletonize(pred), centerline, tolerance)
    return {
        "n_pixels": int(pred.size),
        "mask_tp": m_tp, "mask_fp": m_fp, "mask_fn": m_fn,
        "cl_tp": c_tp, "cl_fp": c_fp, "cl_fn": c_fn,
    }


def metrics_from_counts(c: dict) -> dict:
    """Metrics from (possibly summed) counts with the keys of `evaluate_masks`.

    Main (centerline, thickness-independent): cliou4px, cl_precision, cl_recall.
    Informative (mask): iou, precision, recall, dice, fp_rate.
    """
    return {
        "cliou4px": iou(c["cl_tp"], c["cl_fp"], c["cl_fn"]),
        "cl_precision": precision(c["cl_tp"], c["cl_fp"]),
        "cl_recall": recall(c["cl_tp"], c["cl_fn"]),
        "iou": iou(c["mask_tp"], c["mask_fp"], c["mask_fn"]),
        "precision": precision(c["mask_tp"], c["mask_fp"]),
        "recall": recall(c["mask_tp"], c["mask_fn"]),
        "dice": dice(c["mask_tp"], c["mask_fp"], c["mask_fn"]),
        "fp_rate": _div(c["mask_fp"], c["n_pixels"]),
    }
