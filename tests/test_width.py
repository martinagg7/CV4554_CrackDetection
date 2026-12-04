"""Check crackseg.width on analytic synthetic cracks of known width.

A pixel is crack if its centre is closer than width/2 to the centre line, so
the true width is known exactly everywhere. Run: python tests/test_width.py
(also works with pytest).
"""

import numpy as np
from scipy.spatial import cKDTree

from crackseg.width import area_over_length, measure_widths, width_on_line

N = 400
OFFSET = 0.25   # keeps edges off pixel centres


def _grid():
    yy, xx = np.mgrid[0:N, 0:N]
    return np.column_stack([xx.ravel() + 0.0, yy.ravel() + 0.0])


def mask_from_curve(curve, widths):
    curve = curve + OFFSET
    d, idx = cKDTree(curve).query(_grid())
    return (d <= widths[idx] / 2).reshape(N, N)


def line(w, angle):
    a = np.deg2rad(angle)
    s = np.linspace(-N, N, 8000)
    c = np.column_stack([N / 2 + s * np.cos(a), N / 2 + s * np.sin(a)])
    return mask_from_curve(c, np.full(len(c), float(w))), lambda x, y: np.full(len(x), float(w))


def sine(w):
    x = np.linspace(-20, N + 20, 6000)
    c = np.column_stack([x, N / 2 + 60 * np.sin(2 * np.pi * x / 250)])
    return mask_from_curve(c, np.full(len(c), float(w))), lambda x, y: np.full(len(x), float(w))


def tapered(w0, w1):
    s = np.linspace(0, 1, 4000)
    c = np.column_stack([30 + s * (N - 60), 60 + s * (N - 120)])
    w = w0 + s * (w1 - w0)
    tree = cKDTree(c + OFFSET)
    return mask_from_curve(c, w), lambda x, y: w[tree.query(np.column_stack([x, y]))[1]]


def branched(w):
    t = np.linspace(0, 1, 2000)
    c = np.vstack([np.column_stack([N / 2 + 0 * t, 20 + t * 180]),
                   np.column_stack([N / 2 + t * 150, 200 + t * 170]),
                   np.column_stack([N / 2 - t * 150, 200 + t * 170])])
    return mask_from_curve(c, np.full(len(c), float(w))), lambda x, y: np.full(len(x), float(w))


def cases():
    for w in (2, 3, 5, 8, 12, 20, 40):
        for ang in (0, 30, 45, 75):
            yield f"line w={w} ang={ang}", *line(w, ang)
    for w in (3, 6, 10):
        yield f"sine w={w}", *sine(w)
    yield "tapered 2->14", *tapered(2, 14)
    yield "tapered 4->25", *tapered(4, 25)
    for w in (4, 9):
        yield f"branched w={w}", *branched(w)


def run():
    all_err = []
    print(f"{'case':<22}{'n':>6}{'MAE px':>9}{'bias':>8}{'p95':>8}{'A/L':>8}")
    for name, mask, truth in cases():
        r = measure_widths(mask)
        err = r["width_px"] - truth(r["x"], r["y"])
        all_err.append(err)
        print(f"{name:<22}{len(err):>6}{np.abs(err).mean():>9.2f}{err.mean():>8.2f}"
              f"{np.percentile(np.abs(err), 95):>8.2f}{area_over_length(mask):>8.2f}")
    e = np.concatenate(all_err)
    print(f"ALL: n={len(e)}  MAE={np.abs(e).mean():.3f} px  p95={np.percentile(np.abs(e), 95):.3f} px")
    return e


def test_widths():
    e = run()
    assert np.abs(e).mean() < 0.4
    assert np.percentile(np.abs(e), 95) < 1.0


def test_width_on_line():
    m, _ = line(10, 45)
    a = np.deg2rad(45 + 90)
    c = np.array([N / 2, N / 2]) + OFFSET
    d = np.array([np.cos(a), np.sin(a)]) * 30
    w = width_on_line(m, c - d, c + d)
    assert abs(w - 10) < 1.0, w
    assert width_on_line(m, (5, 300), (40, 300)) == 0.0


if __name__ == "__main__":
    test_widths()
    test_width_on_line()
    print("ok")
