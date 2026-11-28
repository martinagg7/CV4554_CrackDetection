"""Reading krkCMd (Jakubowski & Tomczak, Zenodo 10.5281/zenodo.14568863).

Facts checked against the data (not assumed):
  * Each `<series>_Image<N>.tif` holds 6 uncompressed RGB pages of
    9448x6305 px; page k-1 is loading/healing stage k.
  * Each `ROI_<series without CMd_>_Image<N>.zip` holds ImageJ line ROIs,
    one per measuring point, named "<y>-<x>" (midpoint of the line). The same
    lines are used for all 6 stages. The authors' ImageJ macro rotates each
    500 px line to be perpendicular to the crack.
  * Columns x1..x501 of krkCMd_table.csv are the mean of R, G, B sampled at
    501 evenly spaced points from the line's start to its end (bilinear).
  * MANwidth is always a whole number of pixels x 3.96875 um (6400 dpi), i.e.
    the operator counted crack pixels along that profile.
"""

import struct
import zipfile
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import map_coordinates

PIXEL_UM = 25.4 / 6400 * 1000   # 3.96875 um per pixel (6400 dpi scan)
PROFILE_SAMPLES = 501


def tif_path(root, series: str, image: int) -> Path:
    return Path(root) / "images" / series / f"{series}_Image{image}.tif"


def roi_zip_path(root, series: str, image: int) -> Path:
    short = series.removeprefix("CMd_")
    return Path(root) / "images" / series / f"ROI_{short}_Image{image}.zip"


def read_roi_line(data: bytes) -> tuple:
    """(x1, y1, x2, y2) of an ImageJ line ROI (.roi bytes)."""
    if data[:4] != b"Iout" or data[6] != 3:
        raise ValueError("Not an ImageJ line ROI")
    return struct.unpack(">4f", data[18:34])


def load_roi_lines(zip_path) -> dict:
    """{name without .roi: (x1, y1, x2, y2)} for every ROI in the zip."""
    with zipfile.ZipFile(zip_path) as z:
        return {Path(n).stem: read_roi_line(z.read(n))
                for n in z.namelist() if n.endswith(".roi")}


def open_stage(path, stage: int) -> np.ndarray:
    """Memory-mapped HxWx3 uint8 array of one stage (1..6); nothing is loaded
    until it is sliced."""
    with tifffile.TiffFile(path) as tif:
        return tif.pages[stage - 1].asarray(out="memmap")


def line_points(line, n: int = PROFILE_SAMPLES) -> tuple:
    """x and y coordinates of n evenly spaced points from start to end."""
    x1, y1, x2, y2 = line
    t = np.linspace(0.0, 1.0, n)
    return x1 + (x2 - x1) * t, y1 + (y2 - y1) * t


def sample_along(values: np.ndarray, xs, ys) -> np.ndarray:
    """Bilinear samples of a 2-D array at (xs, ys) in its own pixel frame."""
    return map_coordinates(values.astype(np.float32), [ys, xs], order=1, mode="nearest")


def crack_run_width(is_crack: np.ndarray, step_px: float, max_offset: int = 20) -> float:
    """Width (px) of the crack crossing the middle of a profile.

    `is_crack` is a bool profile along the measuring line. The run of crack
    samples that contains the centre is used; if none does, the run closest
    to the centre within `max_offset` samples. No run -> 0 (no crack).
    """
    centre = len(is_crack) // 2
    padded = np.concatenate([[False], is_crack, [False]]).astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    starts, ends = edges[::2], edges[1::2]          # run = [start, end)
    if len(starts) == 0:
        return 0.0
    dist = np.where((starts <= centre) & (centre < ends), 0,
                    np.minimum(np.abs(starts - centre), np.abs(ends - 1 - centre)))
    best = int(np.argmin(dist))
    if dist[best] > max_offset:
        return 0.0
    return float(ends[best] - starts[best]) * step_px
