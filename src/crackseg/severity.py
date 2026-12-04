"""Severity of cracks from their width and the surface material.

Thresholds live in configs/severity.yaml (nothing is hard-coded here), so they
can be changed without touching code. Upper bounds are inclusive: w <= t1 is
the first level, t1 < w <= t2 the second, and so on.

Two grading modes (`grading` in severity.yaml):
  local     (default) every stretch of crack gets the level of its LOCAL width:
            median width of the skeleton points within `local_window_mm`
            (smooths single-point noise). A crack's level = its worst stretch;
            the length of crack at each level is reported too.
  per_crack one level per connected component, from a width statistic of the
            whole component (`statistic`, p95 by default).
"""

import warnings

import numpy as np
from scipy import ndimage

from crackseg.width import skeleton_length


class SeverityRules:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.placeholder = bool(cfg.get("placeholder", False))
        self.statistic = cfg.get("statistic", "p95")
        self.mode = cfg.get("grading", "local")
        self.window_mm = float(cfg.get("local_window_mm", 0.5))
        if self.mode not in ("local", "per_crack"):
            raise ValueError("grading must be 'local' or 'per_crack'")
        self.min_length_mm = float(cfg.get("min_length_mm", 0.0))
        self.min_conf = float(cfg.get("min_material_confidence", 0.0))
        self.materials = cfg["materials"]
        self.order = list(cfg.get("severity_order", []))
        for name, m in self.materials.items():
            t, lab = m["thresholds_mm"], m["labels"]
            if len(lab) != len(t) + 1:
                raise ValueError(f"{name}: need len(labels) = len(thresholds) + 1")
            if list(t) != sorted(t):
                raise ValueError(f"{name}: thresholds must increase")
        if self.placeholder:
            warnings.warn("configs/severity.yaml has placeholder: true -> severity is PROVISIONAL",
                          stacklevel=2)

    def rule_for(self, material: str) -> tuple:
        """(thresholds_mm, labels, rule name) used for `material`."""
        if material in self.materials:
            m = self.materials[material]
            return list(m["thresholds_mm"]), list(m["labels"]), material
        fb = self.cfg.get("fallback", "conservative")
        if fb != "conservative":
            m = self.materials[fb]
            return list(m["thresholds_mm"]), list(m["labels"]), f"fallback:{fb}"
        # materials sharing the most common label scale (e.g. steel's single
        # 'evaluation_required' level is left out)
        scales = [tuple(m["labels"]) for m in self.materials.values() if m["thresholds_mm"]]
        labels = max(set(scales), key=scales.count)
        same = [m["thresholds_mm"] for m in self.materials.values() if tuple(m["labels"]) == labels]
        t = np.min(same, axis=0)
        return [float(x) for x in t], list(labels), "fallback:conservative"

    def grade(self, width_mm: float, material: str) -> str:
        t, labels, _ = self.rule_for(material)
        return labels[int(np.searchsorted(t, width_mm, side="left"))]

    def rank(self, label: str) -> int:
        return self.order.index(label) if label in self.order else len(self.order)


def _stat(w: np.ndarray, name: str) -> float:
    if name == "max":
        return float(w.max())
    if name == "p95":
        return float(np.percentile(w, 95))
    if name == "median":
        return float(np.median(w))
    if name == "mean":
        return float(w.mean())
    raise ValueError(f"unknown statistic {name!r}")


def local_levels(meas: dict, mm_per_px: float, material: str, rules: SeverityRules) -> tuple:
    """Smoothed local width (mm) and level index of every measured skeleton point."""
    from scipy.spatial import cKDTree
    w = np.asarray(meas["width_px"], float) * mm_per_px
    if len(w) == 0:
        return w, np.zeros(0, int)
    r = max(rules.window_mm / 2 / mm_per_px, 3.0)
    pts = np.column_stack([meas["x"], meas["y"]]).astype(float)
    idx = cKDTree(pts).query_ball_point(pts, r=r)
    smooth = np.array([np.median(w[i]) for i in idx])
    t, _, _ = rules.rule_for(material)
    return smooth, np.searchsorted(t, smooth, side="left").astype(int)


def grade_cracks(mask: np.ndarray, meas: dict, mm_per_px: float, material: str,
                 rules: SeverityRules) -> list:
    """One dict per crack (connected component with measured points).

    mask: the cleaned mask used for `meas` (output of crackseg.width.measure_widths).
    """
    labels, n = ndimage.label(mask.astype(bool), structure=np.ones((3, 3)))
    if n == 0 or len(meas["width_px"]) == 0:
        return []
    comp = labels[meas["y"].astype(int), meas["x"].astype(int)]
    slices = ndimage.find_objects(labels)
    thresholds, names, rule = rules.rule_for(material)
    _, lvl = local_levels(meas, mm_per_px, material, rules)
    out = []
    for k in range(1, n + 1):
        w = meas["width_px"][comp == k]
        if len(w) == 0:
            continue
        sl = slices[k - 1]
        own = labels[sl] == k
        length_mm = skeleton_length(meas["skeleton"][sl] & own) * mm_per_px
        if length_mm < rules.min_length_mm:
            continue
        ys, xs = np.nonzero(own)
        ys, xs = ys + sl[0].start, xs + sl[1].start
        stat_mm = _stat(w, rules.statistic) * mm_per_px
        own_lvl = lvl[comp == k]
        if rules.mode == "local":
            sev = names[int(own_lvl.max())]
        else:
            sev = names[int(np.searchsorted(thresholds, stat_mm, side="left"))]
        per_level = {names[i]: round(float((own_lvl == i).mean()) * length_mm, 3)
                     for i in range(len(names)) if (own_lvl == i).any()}
        out.append({
            "crack_id": k, "material": material, "rule": rule,
            "length_mm": round(length_mm, 3), "n_points": int(len(w)),
            "width_median_mm": round(float(np.median(w)) * mm_per_px, 4),
            "width_p95_mm": round(float(np.percentile(w, 95)) * mm_per_px, 4),
            "width_max_mm": round(float(w.max()) * mm_per_px, 4),
            f"graded_on_{rules.statistic}_mm": round(stat_mm, 4),
            "severity": sev, "grading": rules.mode,
            "length_by_severity_mm": per_level,
            "provisional": rules.placeholder,
            "bbox_xywh": [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1),
                          int(ys.max() - ys.min() + 1)],
        })
    return out


def overall(cracks: list, rules: SeverityRules, material: str) -> str:
    """Worst severity among the cracks ('none' if there are none)."""
    if not cracks:
        return "none"
    return max((c["severity"] for c in cracks), key=rules.rank)
