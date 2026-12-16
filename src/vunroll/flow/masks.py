"""Explicit mask of moving characters between two consecutive frames.

The learned confidence was fitted on synthetic pairs whose moving objects are
flat dark blobs; on real frames it calls the characters reliable. For
stabilisation the characters must be excluded anyway (their motion is scene
motion, not film instability), so a simple, explicit rule is safer:

    a pixel is "character" if it belongs to a *large dark region* (in either
    frame) that *changes* substantially between the two frames,

then the mask is dilated to cover outlines and the background they uncover.

Why each condition:

* **dark**: the characters are black on a light background; the printed
  border and the frame lines are dark too, but they do not change.
* **large**: removes dust, scratches and small dark details of the set.
* **changes after global motion compensation**: the global shift between the
  frames (residual jitter, which moves the printed border, the film edge and
  the set together) is estimated as the median shift of background patches
  (patch NCC, which skips strongly changing content) and removed first.
  Whole-frame phase correlation was tried and is pulled by the characters
  and by the vertical stripes (estimates of 10-18 px instead of 1-6 px).
  What still changes is content that moves *relative to the background*. A
  dark region is kept if a sizeable fraction of it changes. (Measuring only
  the region's interior does not work: a uniformly black character that moves
  also changes only along its outline.) "Sizeable" is measured as changed
  area / perimeter, an apparent displacement in px that does not depend on
  the region's size: a uniform blob shifted by t px scores about t/π·2, a
  static region with residual jitter scores ~1 px or less.

* **not peripheral**: dark regions lying mostly in the outer band of the frame
  (printed border, film edge, perforation side) are dropped. Rigid
  compensation leaves the non-rigid residual, strongest at the edges, so
  those bands still "change"; for stabilisation they are the reference to
  keep, not content to exclude. A character standing mostly at the very edge
  of the picture can be missed.

The temporal difference is computed after removing its low-frequency part
(global or slow brightness drift between frames), otherwise a frame that is
darker overall makes every dark region look "changed".

Thresholds are in the units of the exported frames (positive image in [0, 1],
full-resolution CT-frame pixels). ``scale`` rescales the pixel-size parameters
for downsampled frames.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, binary_opening, gaussian_filter, label
from scipy.ndimage import shift as nd_shift

from vunroll.flow.patch_ncc import median_shift


@dataclass
class CharacterMaskParams:
    smooth: float = 3.0  # px, Gaussian smoothing before thresholding
    dark: float = 0.20  # intensity below which a pixel is "dark" (the characters: ~0.05-0.15)
    min_area: int = 1500  # px², smallest dark region considered
    change: float = 0.15  # |ΔI| (smoothed) counted as "changed"
    min_disp: float = 2.5  # px, changed area / perimeter to call a region moving
    compensate: bool = True  # remove the global shift before measuring change
    edge_band: float = 0.07  # outer band, as a fraction of frame height / width
    max_edge_frac: float = 0.5  # drop regions with more than this fraction in the band
    drift_sigma: float = 40.0  # px, low-frequency brightness drift removed from ΔI
    dilate: int = 15  # px, final dilation (outlines, uncovered background)
    scale: float = 1.0  # pixel-size factor for downsampled frames


def _dark_regions(S: np.ndarray, p: CharacterMaskParams) -> tuple[np.ndarray, int]:
    dark = S < p.dark
    r = max(1, int(round(2 * p.scale)))
    dark = binary_opening(dark, iterations=r)
    return label(dark)


def character_mask(
    I0: np.ndarray, I1: np.ndarray, p: CharacterMaskParams | None = None, return_debug: bool = False
):
    """Boolean mask (on the I0 grid) of moving dark content in either frame."""
    p = p or CharacterMaskParams()
    sm = p.smooth * p.scale
    S0 = gaussian_filter(I0.astype(np.float32), sm)
    S1 = gaussian_filter(I1.astype(np.float32), sm)
    shift_ = np.zeros(2)
    if p.compensate:
        est = median_shift(
            I0.astype(np.float32),
            I1.astype(np.float32),
            P=int(96 * p.scale),
            R=int(24 * p.scale),
            step=int(64 * p.scale),
            sig=4.0 * p.scale,
        )
        if est is not None:
            shift_ = est
            S1 = nd_shift(S1, -shift_, order=1, mode="nearest")
    d = S1 - S0
    d = d - gaussian_filter(d, p.drift_sigma * p.scale)  # remove brightness drift
    changed = np.abs(d) > p.change
    min_area = p.min_area * p.scale**2

    H, W = I0.shape
    by, bx = int(p.edge_band * H), int(p.edge_band * W)
    periphery = np.ones((H, W), bool)
    periphery[by : H - by, bx : W - bx] = False

    mask = np.zeros(I0.shape, bool)
    kept, dropped = [], []
    for S in (S0, S1):
        lab, n = _dark_regions(S, p)
        if n == 0:
            continue
        idx = np.arange(1, n + 1)
        area = np.bincount(lab.ravel(), minlength=n + 1)[1:]
        chg = np.bincount(lab.ravel(), weights=changed.ravel(), minlength=n + 1)[1:]
        perim = np.bincount(
            lab.ravel(), weights=(lab > 0).ravel() & ~binary_erosion(lab > 0).ravel(), minlength=n + 1
        )[1:]
        disp = chg / np.maximum(perim, 1)
        edge = np.bincount(lab.ravel(), weights=periphery.ravel(), minlength=n + 1)[1:]
        central = edge / np.maximum(area, 1) <= p.max_edge_frac
        keep = idx[(area >= min_area) & (disp >= p.min_disp * p.scale) & central]
        kept.append(len(keep))
        dropped.append(int(((area >= min_area) & (disp < p.min_disp * p.scale)).sum()))
        mask |= np.isin(lab, keep)
    mask = binary_dilation(mask, iterations=max(1, int(round(p.dilate * p.scale))))
    if return_debug:
        return mask, {
            "regions_kept": kept,
            "large_static_dark_regions": dropped,
            "global_shift": [float(v) for v in shift_],
        }
    return mask
