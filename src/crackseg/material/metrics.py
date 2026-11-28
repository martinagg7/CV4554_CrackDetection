"""Classification metrics: confusion matrix, per-class accuracy, F1.

Definitions (for class c):
- accuracy per class (= recall): of the images that ARE c, fraction predicted c.
- precision: of the images PREDICTED c, fraction that are c.
- F1: harmonic mean of precision and recall, 2PR / (P + R).
- macro F1: unweighted mean of the per-class F1, so small classes (ceramic)
  count as much as large ones (steel).
"""

import math

import numpy as np


def confusion_matrix(y_true, y_pred, n_classes: int) -> np.ndarray:
    """cm[i, j] = number of images of true class i predicted as class j."""
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true, int), np.asarray(y_pred, int)), 1)
    return cm


def _div(a, b):
    return a / b if b > 0 else math.nan


def per_class_metrics(cm: np.ndarray, class_names: list) -> list:
    """One dict per class: support, accuracy (recall), precision, f1."""
    rows = []
    for i, name in enumerate(class_names):
        tp = int(cm[i, i])
        support = int(cm[i].sum())
        predicted = int(cm[:, i].sum())
        rec = _div(tp, support)
        prec = _div(tp, predicted)
        f1 = _div(2 * prec * rec, prec + rec) if not (math.isnan(prec) or math.isnan(rec)) else math.nan
        if support > 0 and tp == 0:
            f1 = 0.0
        rows.append({"class": name, "support": support, "accuracy": rec,
                     "precision": prec, "f1": f1})
    return rows


def summarize(cm: np.ndarray, class_names: list) -> dict:
    """Overall accuracy and macro F1 (over classes present in the data)."""
    rows = per_class_metrics(cm, class_names)
    f1s = [r["f1"] for r in rows if r["support"] > 0]
    return {
        "n_images": int(cm.sum()),
        "accuracy": _div(int(np.trace(cm)), int(cm.sum())),
        "macro_f1": float(np.nanmean(f1s)) if f1s else math.nan,
        "per_class": rows,
    }


def normalize_rows(cm: np.ndarray) -> np.ndarray:
    """Each row divided by its total: fraction of class i predicted as j."""
    totals = cm.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(totals > 0, cm / totals, np.nan)
