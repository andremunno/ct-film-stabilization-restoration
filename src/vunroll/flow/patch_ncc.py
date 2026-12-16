"""Patch-based normalised cross-correlation (NCC) motion estimate.

The background is cut into patches; each patch of the smoothed frame I0 is
searched in I1 within a radius. Strongly changing content (characters) and
textureless patches are skipped, and only clear correlation peaks are kept.
Independent of the dense flow, so the two can be checked against each other.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter


def filter_excluded(rows, excluded, radius):
    """Keep NCC rows whose complete patch/search footprint avoids the mask.

    Coordinates use (dy, dx, y, x). Clipping prevents Python's negative slice
    indices from silently producing an empty footprint near an image edge.
    """
    rows = np.asarray(rows).reshape(-1, 4)
    mask = np.asarray(excluded, dtype=bool)
    if mask.ndim != 2 or radius < 0:
        raise ValueError("expected a 2D exclusion mask and nonnegative radius")
    h, w = mask.shape
    keep = []
    for _, _, y, x in rows:
        y, x = int(y), int(x)
        keep.append(
            0 <= y < h
            and 0 <= x < w
            and not mask[
                max(0, y - radius) : min(h, y + radius + 1), max(0, x - radius) : min(w, x + radius + 1)
            ].any()
        )
    return rows[np.asarray(keep, dtype=bool)]


def _subpix(c, i):
    if 0 < i < len(c) - 1:
        den = c[i - 1] - 2 * c[i] + c[i + 1]
        return i + (0.5 * (c[i - 1] - c[i + 1]) / den if den != 0 else 0.0)
    return float(i)


def patch_shifts(I0, I1, P, R, step, sig, chg_thr=0.25, peak=0.8):
    """Shifts (dy, dx) of background patches from I0 to I1, in input pixels."""
    A, B = gaussian_filter(I0, sig), gaussian_filter(I1, sig)
    chg = binary_dilation(np.abs(B - A) > chg_thr, iterations=max(2, int(round(P / 12))))
    H, W = A.shape
    out = []
    for y in range(R + P // 2, H - R - P // 2, step):
        for x in range(R + P // 2, W - R - P // 2, step):
            y0, x0 = y - P // 2, x - P // 2
            if chg[y0 : y0 + P, x0 : x0 + P].mean() > 0.05:
                continue
            tpl = A[y0 : y0 + P, x0 : x0 + P]
            if tpl.std() < 0.03:
                continue
            c = cv2.matchTemplate(B[y0 - R : y0 + P + R, x0 - R : x0 + P + R], tpl, cv2.TM_CCOEFF_NORMED)
            iy, ix = np.unravel_index(np.argmax(c), c.shape)
            if c[iy, ix] < peak or iy in (0, 2 * R) or ix in (0, 2 * R):
                continue
            out.append((_subpix(c[:, ix], iy) - R, _subpix(c[iy, :], ix) - R, y, x))
    return np.array(out).reshape(-1, 4)


def median_shift(I0, I1, P=96, R=24, step=64, sig=4.0, min_patches=10):
    """Robust global (dy, dx) of the background, or None if too few patches."""
    v = patch_shifts(I0, I1, P, R, step, sig)
    if len(v) < min_patches:
        return None
    return np.median(v[:, :2], 0)
