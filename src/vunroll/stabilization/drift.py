"""Long-range drift: how far the background of each frame sits from its shot reference.

Consecutive-pair metrics cannot see slow drift (0.3 px per frame passes unnoticed,
but adds up to tens of pixels over a shot). Here every frame is compared with one
reference frame of its shot by matching large patches with a wide search.
Needs no character mask: the median over patches ignores a moving minority.
Sizes are fractions of the frame diagonal, so the metric reads the same on any roll.
"""

import cv2
import numpy as np


def to_u8(image, valid):
    lo, hi = np.percentile(image[valid], [1, 99])
    return (np.clip((image - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def patch_shifts(ref, img, valid, patch=0.08, search=0.04, step=0.05, min_peak=0.6, min_std=6.0):
    """Displacements (dy, dx) of ref patches found in img; patch/search/step are diagonal fractions."""
    h, w = ref.shape
    diag = np.hypot(h, w)
    P, S, st = int(patch * diag), int(search * diag), int(step * diag)
    out = []
    for y in range(S, h - P - S, st):
        for x in range(S, w - P - S, st):
            if not valid[y - S : y + P + S, x - S : x + P + S].all():
                continue
            t = ref[y : y + P, x : x + P]
            if t.std() < min_std:
                continue
            r = cv2.matchTemplate(img[y - S : y + P + S, x - S : x + P + S], t, cv2.TM_CCOEFF_NORMED)
            _, peak, _, (px, py) = cv2.minMaxLoc(r)
            if peak >= min_peak and 0 < px < 2 * S and 0 < py < 2 * S:  # not on the search border
                out.append((py - S, px - S))
    return np.array(out, float).reshape(-1, 2)


def shot_drift(view, start, stop, step=4, reference=None, min_patches=5):
    """Median background displacement of frames start..stop-1 from a reference frame.

    view(k) -> (image, valid) of output frame k. Returns rows (k, n_patches, dy, dx);
    dy, dx are NaN where fewer than min_patches matched.
    """
    ref_k = (start + stop - 1) // 2 if reference is None else reference
    ref_img, ref_valid = view(ref_k)
    ref = to_u8(ref_img, ref_valid)
    rows = []
    for k in range(start, stop, step):
        img, valid = view(k)
        d = patch_shifts(ref, to_u8(img, valid), ref_valid & valid)
        dy, dx = np.median(d, axis=0) if len(d) >= min_patches else (np.nan, np.nan)
        rows.append((k, len(d), float(dy), float(dx)))
    return rows


def summarize(rows):
    """Peak-to-peak and RMS of the drift trajectory around its mean (px)."""
    d = np.array([(dy, dx) for _, _, dy, dx in rows if np.isfinite(dy)])
    if len(d) < 2:
        return {"frames": len(d)}
    r = np.hypot(*(d - d.mean(0)).T)
    return {
        "frames": len(d),
        "rms": float(np.sqrt((r**2).mean())),
        "max": float(r.max()),
        "ptp_y": float(np.ptp(d[:, 0])),
        "ptp_x": float(np.ptp(d[:, 1])),
    }
