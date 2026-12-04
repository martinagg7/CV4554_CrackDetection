"""Crack width from a binary mask: skeleton + perpendicular profile.

No reference line is needed: the direction of the crack is estimated from the
mask itself, so the same code runs on any image (krkCMd, OmniCrack30k, a phone
photo).

Pipeline
  1. Remove small blobs and take the 1-px skeleton of the mask.
  2. At every skeleton point, estimate the local crack direction by PCA of the
     skeleton points around it. The radius grows with the local width (distance
     transform), so wide cracks are not judged on a few noisy pixels.
  3. Sample the mask along the normal with bilinear interpolation and find the
     two edges where the profile crosses 0.5 (sub-pixel). Width = distance
     between the edges.
  4. Points closer than one local width to a skeleton end point or branch
     point are skipped, because the direction is not defined there.

All widths are in pixels; multiply by the pixel size to get micrometres.
Validated on analytic synthetic cracks (tests/test_width.py): mean absolute
error ~0.2 px for widths 2-20 px and any orientation.
"""

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

_NEIGHBOURS_8 = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]])


def remove_small(mask: np.ndarray, min_area: int = 20) -> np.ndarray:
    """Drop connected components (8-connectivity) smaller than `min_area` px."""
    m = mask.astype(bool)
    if min_area <= 1 or not m.any():
        return m
    labels, n = ndimage.label(m, structure=np.ones((3, 3)))
    if n == 0:
        return m
    size = np.bincount(labels.ravel())
    size[0] = 0
    return size[labels] >= min_area


def skeleton(mask: np.ndarray) -> np.ndarray:
    return skeletonize(mask.astype(bool))


def special_points(skel: np.ndarray) -> np.ndarray:
    """End points (1 neighbour) and branch points (3+ neighbours) of a skeleton."""
    n = ndimage.convolve(skel.astype(np.uint8), _NEIGHBOURS_8, mode="constant")
    return skel & ((n == 1) | (n >= 3))


def skeleton_length(skel: np.ndarray) -> float:
    """Length in px: straight steps count 1, diagonal steps sqrt(2)."""
    s = skel.astype(bool)
    straight = (s[:, :-1] & s[:, 1:]).sum() + (s[:-1, :] & s[1:, :]).sum()
    diag = (s[:-1, :-1] & s[1:, 1:]).sum() + (s[:-1, 1:] & s[1:, :-1]).sum()
    # a diagonal step already covered by two straight steps is not counted twice
    covered = (s[:-1, :-1] & s[1:, 1:] & (s[:-1, 1:] | s[1:, :-1])).sum() + \
              (s[:-1, 1:] & s[1:, :-1] & (s[:-1, :-1] | s[1:, 1:])).sum()
    return float(straight + np.sqrt(2) * (diag - covered))


def area_over_length(mask: np.ndarray) -> float:
    """Baseline mean width: mask area / skeleton length (px)."""
    L = skeleton_length(skeleton(mask))
    return float(mask.sum() / L) if L > 0 else float("nan")


def _crossings(profiles: np.ndarray, t: np.ndarray, centre: int) -> tuple:
    """Sub-pixel positions where each profile first drops below 0.5, walking
    from `centre` to the left and to the right. NaN if no edge is found."""
    inside = profiles >= 0.5
    n, m = profiles.shape
    rows = np.arange(n)

    def side(direction):
        if direction > 0:
            seg = inside[:, centre:]
            out = np.argmax(~seg, axis=1)          # first outside sample
            found = (~seg).any(axis=1)
            i_out = centre + out
            i_in = i_out - 1
        else:
            seg = inside[:, :centre + 1][:, ::-1]
            out = np.argmax(~seg, axis=1)
            found = (~seg).any(axis=1)
            i_out = centre - out
            i_in = i_out + 1
        i_out = np.clip(i_out, 0, m - 1)
        i_in = np.clip(i_in, 0, m - 1)
        a, b = profiles[rows, i_in], profiles[rows, i_out]
        frac = np.where(a != b, (a - 0.5) / np.where(a != b, a - b, 1), 0.0)
        pos = t[i_in] + frac * (t[i_out] - t[i_in])
        return np.where(found, pos, np.nan)

    return side(-1), side(+1)


def measure_widths(mask: np.ndarray, min_radius: float = 6.0, radius_factor: float = 1.5,
                   max_half_width: float = 100.0, step: float = 0.25,
                   min_area: int = 20, chunk: int = 4096,
                   fill_unmeasured: bool = False) -> dict:
    """Perpendicular width at every usable skeleton point of `mask`.

    min_radius:     smallest neighbourhood (px) used to estimate the direction.
    radius_factor:  neighbourhood = max(min_radius, radius_factor * local width).
    max_half_width: how far (px) each edge is searched from the skeleton.
    step:           sampling step (px) along the normal.

    fill_unmeasured: also return the skeleton points that cannot be measured
                    along a normal (near end points, short blobs; NOT near
                    branch points, where the circle is wider than the crack),
                    with width = 2 x distance to the edge (diameter of the
                    largest inscribed circle; no direction needed). Their
                    normal is NaN and `measured` is False. Used for grading,
                    so that a wide spot near an end is not missed.

    Returns arrays x, y, width_px, nx, ny (unit normal), measured (bool) and
    the skeleton (full size, bool).
    """
    full = remove_small(mask, min_area)
    empty = {k: np.array([]) for k in ("x", "y", "width_px", "nx", "ny")}
    empty["measured"] = np.array([], bool)
    rows, cols = np.flatnonzero(full.any(1)), np.flatnonzero(full.any(0))
    if len(rows) == 0:
        return {**empty, "skeleton": np.zeros(full.shape, bool)}
    # work inside the bounding box of the cracks (+ margin): same result, much faster
    pad = int(np.ceil(max_half_width)) + 2
    y0, y1 = max(rows[0] - pad, 0), min(rows[-1] + pad + 1, full.shape[0])
    x0, x1 = max(cols[0] - pad, 0), min(cols[-1] + pad + 1, full.shape[1])
    m = full[y0:y1, x0:x1]
    skel = skeleton(m)
    skel_full = np.zeros(full.shape, bool)
    skel_full[y0:y1, x0:x1] = skel
    if skel.sum() < 3:
        return {**empty, "skeleton": skel_full}

    # local width from the distance transform, only needed on the skeleton.
    # cv2 gives the distance to the nearest background pixel CENTRE; -0.5 makes
    # it the distance to the edge, so 2 x half ~ width.
    half = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) - 0.5
    ys, xs = np.nonzero(skel)
    local_w = 2.0 * half[ys, xs]
    radius = np.maximum(min_radius, radius_factor * local_w)

    # skip points close to end / branch points (distance relative to local radius)
    special = special_points(skel)
    near_branch = np.zeros(len(xs), bool)
    if special.any():
        sy, sx = np.nonzero(special)
        d_special, j = cKDTree(np.column_stack([sx, sy])).query(np.column_stack([xs, ys]))
        keep = d_special > np.maximum(min_radius, local_w)
        nb = ndimage.convolve(skel.astype(np.uint8), _NEIGHBOURS_8, mode="constant")
        near_branch = ~keep & (nb[sy[j], sx[j]] >= 3)
    else:
        keep = np.ones(len(xs), bool)

    tree = cKDTree(np.column_stack([xs, ys]).astype(float))
    xs_k, ys_k, r_k = xs[keep], ys[keep], radius[keep]
    if len(xs_k) == 0:
        res = {**empty, "skeleton": skel_full}
        return (_fill(res, xs[~near_branch], ys[~near_branch], local_w[~near_branch], x0, y0)
                if fill_unmeasured else res)

    # direction by PCA of the skeleton neighbours (vectorised per chunk)
    normals = np.full((len(xs_k), 2), np.nan)
    neighbours = tree.query_ball_point(np.column_stack([xs_k, ys_k]), r=r_k)
    for i, idx in enumerate(neighbours):
        if len(idx) < 3:
            continue
        p = tree.data[idx] - (xs_k[i], ys_k[i])
        cxx, cyy, cxy = (p[:, 0] ** 2).sum(), (p[:, 1] ** 2).sum(), (p[:, 0] * p[:, 1]).sum()
        # principal direction of a 2x2 symmetric matrix, closed form
        theta = 0.5 * np.arctan2(2 * cxy, cxx - cyy)
        normals[i] = (-np.sin(theta), np.cos(theta))
    ok = ~np.isnan(normals[:, 0])
    xs_k, ys_k, normals = xs_k[ok], ys_k[ok], normals[ok]

    mf = m.astype(np.float32)
    t = np.arange(-max_half_width, max_half_width + step / 2, step)
    centre = int(np.argmin(np.abs(t)))
    widths = np.empty(len(xs_k))
    for s in range(0, len(xs_k), chunk):
        x, y = xs_k[s:s + chunk, None], ys_k[s:s + chunk, None]
        nx, ny = normals[s:s + chunk, 0:1], normals[s:s + chunk, 1:2]
        prof = ndimage.map_coordinates(mf, [y + t * ny, x + t * nx], order=1,
                                       mode="constant", cval=0.0)
        a, b = _crossings(prof, t, centre)
        widths[s:s + chunk] = b - a
    good = np.isfinite(widths)
    res = {"x": xs_k[good] + x0, "y": ys_k[good] + y0, "width_px": widths[good],
           "nx": normals[good, 0], "ny": normals[good, 1],
           "measured": np.ones(int(good.sum()), bool), "skeleton": skel_full}
    if fill_unmeasured:
        # junctions are left out: there the inscribed circle is wider than the crack
        res = _fill(res, xs[~near_branch], ys[~near_branch], local_w[~near_branch], x0, y0)
    return res


def _fill(res, xs, ys, local_w, x0, y0):
    """Add the unmeasured skeleton points with width = 2 x distance transform."""
    done = set(zip((res["x"] - x0).tolist(), (res["y"] - y0).tolist()))
    miss = np.array([(x, y) not in done for x, y in zip(xs.tolist(), ys.tolist())], bool)
    if not miss.any():
        return res
    n = int(miss.sum())
    return {"x": np.concatenate([res["x"], xs[miss] + x0]),
            "y": np.concatenate([res["y"], ys[miss] + y0]),
            "width_px": np.concatenate([res["width_px"], np.maximum(local_w[miss], 1.0)]),
            "nx": np.concatenate([res["nx"], np.full(n, np.nan)]),
            "ny": np.concatenate([res["ny"], np.full(n, np.nan)]),
            "measured": np.concatenate([res["measured"], np.zeros(n, bool)]),
            "skeleton": res["skeleton"]}


def width_on_line(mask_f: np.ndarray, p0, p1, step: float = 0.1) -> float:
    """Sub-pixel width of the crack run closest to the middle of segment p0->p1.

    p0, p1 are (x, y). Returns 0 if the segment crosses no crack. Used to
    compare with references measured on given lines (krkCMd operator lines).
    """
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    t = np.arange(0, L + step / 2, step)
    d = (p1 - p0) / L
    if mask_f.dtype != np.float32:
        mask_f = mask_f.astype(np.float32)
    prof = ndimage.map_coordinates(mask_f, [p0[1] + t * d[1], p0[0] + t * d[0]],
                                   order=1, mode="constant", cval=0.0)
    inside = np.flatnonzero(prof >= 0.5)
    if len(inside) == 0:
        return 0.0
    c = int(inside[np.argmin(np.abs(t[inside] - L / 2))])
    a, b = _crossings(prof[None, :], t, c)
    return float(b[0] - a[0]) if np.isfinite(a[0]) and np.isfinite(b[0]) else 0.0


def summarize(width: np.ndarray) -> dict:
    w = np.asarray(width, float)
    w = w[np.isfinite(w)]
    if len(w) == 0:
        return {"n": 0, "mean": np.nan, "median": np.nan, "p95": np.nan, "max": np.nan}
    return {"n": int(len(w)), "mean": float(w.mean()), "median": float(np.median(w)),
            "p95": float(np.percentile(w, 95)), "max": float(w.max())}
