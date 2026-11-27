import math

import numpy as np
import pytest

from crackseg.metrics import (
    centerline_counts,
    confusion_counts,
    dice,
    evaluate_masks,
    iou,
    metrics_from_counts,
    precision,
    recall,
)


def test_confusion_counts_small_example():
    ref = np.zeros((5, 5), bool)
    ref[2, :] = True                      # 5-px horizontal crack
    pred = np.zeros((5, 5), bool)
    pred[2, 1:] = True                    # finds 4 of 5 pixels
    pred[0, 0] = True                     # plus 1 invented pixel
    assert confusion_counts(pred, ref) == (4, 1, 1)


def test_metric_formulas_match_worked_example():
    # Example from the project discussion: TP 90, FP 30, FN 10.
    tp, fp, fn = 90, 30, 10
    assert iou(tp, fp, fn) == pytest.approx(90 / 130)
    assert precision(tp, fp) == pytest.approx(0.75)
    assert recall(tp, fn) == pytest.approx(0.90)
    assert dice(tp, fp, fn) == pytest.approx(180 / 220)


def test_empty_masks_give_nan_not_error():
    assert math.isnan(iou(0, 0, 0))
    assert math.isnan(precision(0, 0))
    assert math.isnan(recall(0, 0))


def test_centerline_tolerance():
    ref = np.zeros((20, 20), bool)
    ref[10, 2:18] = True                  # horizontal skeleton
    pred = np.zeros((20, 20), bool)
    pred[12, 2:18] = True                 # same line shifted 2 px down

    tp, fp, fn = centerline_counts(pred, ref, tolerance=4)
    assert (tp, fp, fn) == (16, 0, 0)     # within tolerance -> all correct

    tp, fp, fn = centerline_counts(pred, ref, tolerance=1)
    assert (tp, fp, fn) == (0, 16, 16)    # outside tolerance -> all wrong


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        confusion_counts(np.zeros((3, 3), bool), np.zeros((4, 4), bool))


def test_evaluate_masks_perfect_prediction():
    ann = np.zeros((15, 15), bool)
    ann[6:9, 2:13] = True                 # 3-px wide crack
    cl = np.zeros((15, 15), bool)
    cl[7, 2:13] = True                    # its centerline
    counts = evaluate_masks(ann.copy(), ann, cl, tolerance=4)
    m = metrics_from_counts(counts)
    assert m["iou"] == 1.0
    assert m["precision"] == 1.0 and m["recall"] == 1.0
    assert m["cliou4px"] == 1.0
    assert m["fp_rate"] == 0.0


def test_too_thick_prediction_lowers_precision_not_recall():
    ann = np.zeros((15, 15), bool)
    ann[7, 2:13] = True                   # 1-px crack
    pred = np.zeros((15, 15), bool)
    pred[6:9, 2:13] = True                # predicted 3 px wide
    m = metrics_from_counts(evaluate_masks(pred, ann, ann, tolerance=4))
    assert m["recall"] == 1.0
    assert m["precision"] == pytest.approx(1 / 3)
