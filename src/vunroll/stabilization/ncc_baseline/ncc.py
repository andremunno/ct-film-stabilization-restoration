"""Background NCC affine stabilisation, using (y, x) homogeneous coordinates.

Pair transforms map raw frame n coordinates to raw frame n+1 coordinates.
Warp transforms map output coordinates to input coordinates (backward sampling).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter1d

from vunroll.flow.patch_ncc import filter_excluded, patch_shifts


@dataclass(frozen=True)
class NCCConfig:
    patch_size: int = 96
    search_radius: int = 24
    step: int = 64
    sigma: float = 4.0
    change_threshold: float = 0.25
    peak: float = 0.8
    min_patches: int = 10
    ransac_threshold: float = 3.0
    min_inlier_fraction: float = 0.4
    min_span_fraction: float = 0.2
    max_linear_deviation: float = 0.05
    max_corner_displacement: float = 64.0

    def __post_init__(self):
        if min(self.patch_size, self.search_radius, self.step) < 1 or self.min_patches < 3:
            raise ValueError("positive patch/search/step and min_patches >= 3 required")
        if self.sigma < 0 or self.ransac_threshold <= 0:
            raise ValueError("sigma must be nonnegative and RANSAC threshold positive")
        if not (0 < self.min_inlier_fraction <= 1 and 0 <= self.min_span_fraction <= 1):
            raise ValueError("invalid support fractions")
        if self.max_linear_deviation <= 0 or self.max_corner_displacement <= 0:
            raise ValueError("motion limits must be positive")


@dataclass
class PairEstimate:
    transform: np.ndarray
    status: str
    inliers: np.ndarray
    residuals: np.ndarray
    patches: np.ndarray

    @property
    def valid(self):
        return self.status in ("affine", "translation")


def fit_affine(shifts, shape, config=None):
    """Robust source-to-next affine from (dy, dx, y, x) NCC rows.

    Spatially degenerate support falls back to median translation. Failed or
    implausible estimates return identity and must break the trajectory.
    """
    cfg = config or NCCConfig()
    v = np.asarray(shifts, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 4 or not np.isfinite(v).all():
        raise ValueError("shifts must be finite (N,4) dy,dx,y,x rows")
    h, w = shape
    if min(h, w) < 2:
        raise ValueError("image shape must have both dimensions >= 2")
    transform = np.eye(3)
    inliers = np.zeros(len(v), bool)
    residuals = np.full(len(v), np.nan)
    if len(v) < cfg.min_patches:
        return PairEstimate(transform, "insufficient", inliers, residuals, v)
    src = np.ascontiguousarray(v[:, 2:])
    dst = np.ascontiguousarray(v[:, 2:] + v[:, :2])
    # OpenCV treats the first coordinate as x; the algebra is unchanged in yx.
    affine, support = cv2.estimateAffine2D(
        src,
        dst,
        method=cv2.RANSAC,
        ransacReprojThreshold=cfg.ransac_threshold,
        maxIters=2000,
        confidence=0.99,
        refineIters=10,
    )
    status = "translation"
    if affine is not None and support is not None:
        selected = support.ravel().astype(bool)
        pts = src[selected]
        good = len(pts) >= cfg.min_patches and selected.mean() >= cfg.min_inlier_fraction
        if good:
            spans = np.ptp(pts, axis=0) / np.array([h, w])
            design = np.column_stack([(pts - np.array([h, w]) / 2) / np.array([h, w]), np.ones(len(pts))])
            good = np.min(spans) >= cfg.min_span_fraction and np.linalg.matrix_rank(design) == 3
        if good:
            transform[:2] = affine
            status = "affine"
    if status == "translation":
        transform[:2, 2] = np.median(v[:, :2], axis=0)
    predicted = src @ transform[:2, :2].T + transform[:2, 2]
    residuals = np.linalg.norm(predicted - dst, axis=1)
    inliers = residuals <= cfg.ransac_threshold
    if inliers.sum() < cfg.min_patches or inliers.mean() < cfg.min_inlier_fraction:
        return PairEstimate(np.eye(3), "insufficient", inliers, residuals, v)
    if status == "translation":
        transform[:2, 2] = np.median(v[inliers, :2], axis=0)
        residuals = np.linalg.norm(v[:, :2] - transform[:2, 2], axis=1)
        inliers = residuals <= cfg.ransac_threshold
    if inliers.sum() < cfg.min_patches or inliers.mean() < cfg.min_inlier_fraction:
        return PairEstimate(np.eye(3), "insufficient", inliers, residuals, v)
    corners = np.array([[0, 0], [0, w - 1], [h - 1, 0], [h - 1, w - 1]], float)
    displacement = corners @ (transform[:2, :2] - np.eye(2)).T + transform[:2, 2]
    if (
        np.linalg.norm(transform[:2, :2] - np.eye(2), ord=2) > cfg.max_linear_deviation
        or np.max(np.linalg.norm(displacement, axis=1)) > cfg.max_corner_displacement
        or np.linalg.det(transform[:2, :2]) <= 0
    ):
        return PairEstimate(np.eye(3), "implausible", inliers, residuals, v)
    return PairEstimate(transform, status, inliers, residuals, v)


def estimate_pair(I0, I1, config=None, exclude_mask=None):
    """Estimate affine background motion; exclude_mask=True forbids a patch.

    The optional mask is in reference-frame coordinates and full resolution.
    The underlying NCC also rejects strongly changing/textureless patches.
    """
    cfg = config or NCCConfig()
    a, b = np.asarray(I0, np.float32), np.asarray(I1, np.float32)
    if a.ndim != 2 or a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("frames must be equal-shaped finite 2D images")
    v = patch_shifts(
        a, b, cfg.patch_size, cfg.search_radius, cfg.step, cfg.sigma, cfg.change_threshold, cfg.peak
    )
    if exclude_mask is not None:
        mask = np.asarray(exclude_mask, bool)
        if mask.shape != a.shape:
            raise ValueError("exclude_mask must match the full-resolution image")
        # Reject patches overlapping moving content, including their search area.
        radius = cfg.patch_size // 2 + cfg.search_radius
        v = filter_excluded(v, mask, radius)
    return fit_affine(v, a.shape, cfg)


def _continuous_corrections(corrections, valid, cuts):
    """Align segment coordinate systems, without altering internal motion.

    Right-multiply each segment by one constant affine H, chosen so its first
    correction equals the preceding segment's last correction. Internal
    stabilized pair maps change only by coordinate conjugation H^-1 M H.
    A final common scene rebase centers the viewport. No rejected motion is
    measured/interpolated, and no scene cut is bridged.
    """
    result = corrections.copy()
    starts = [0] + sorted(i + 1 for i in cuts)
    for start, end in zip(starts, starts[1:] + [len(result)]):
        rejected = [i + 1 for i in range(start, end - 1) if not valid[i]]
        if not rejected:
            continue
        for first, stop in zip(rejected, rejected[1:] + [end]):
            alignment = np.linalg.solve(corrections[first], result[first - 1])
            result[first:stop] = corrections[first:stop] @ alignment
            result[first] = result[first - 1]  # make equality exact, even at roundoff
        center = result[start:end].mean(axis=0)
        if np.linalg.det(center[:2, :2]) <= 1e-8:
            center = result[(start + end) // 2]  # invertible scene coordinate anchor
        result[start:end] = result[start:end] @ np.linalg.inv(center)
    if np.any(np.linalg.det(result[:, :2, :2]) <= 1e-8):
        raise ValueError("continuous corrections are singular; reduce smoothing or split the scene")
    return result


def build_trajectory(
    pair_transforms,
    sigma=5.0,
    cuts_after=(),
    valid=None,
    rejected_pair_handling="continuous",
    target_mode="smoothed",
):
    """Compose affine paths and return target paths and backward corrections.

    A cut after n, or invalid pair n, starts a new trajectory at frame n+1.
    In "smoothed" mode, sigma is in frames; sigma=0 leaves the sequence
    unchanged, and positive sigma suppresses jitter while retaining slow
    motion. "locked" uses an identity target within each reliable segment,
    fully compensating accepted affine motion without temporal filtering;
    sigma has no effect in that mode. Corrections are then
    aligned by constant segment coordinate transforms to be equal across
    rejected links. This avoids correction-induced jumps but
    does not estimate or remove unknown raw motion at those links. No scene
    cut is bridged. "split" reproduces the original independent-segment policy.
    """
    pairs = np.asarray(pair_transforms, dtype=np.float64)
    if pairs.size == 0:
        pairs = np.empty((0, 3, 3))
    if pairs.ndim != 3 or pairs.shape[1:] != (3, 3) or not np.isfinite(pairs).all():
        raise ValueError("pair_transforms must have shape (N-1,3,3) and be finite")
    if sigma < 0 or not np.isfinite(sigma):
        raise ValueError("sigma must be finite and nonnegative")
    if target_mode not in ("smoothed", "locked"):
        raise ValueError("target_mode must be 'smoothed' or 'locked'")
    if rejected_pair_handling not in ("continuous", "split"):
        raise ValueError("rejected_pair_handling must be 'continuous' or 'split'")
    if len(pairs) and (
        not np.allclose(pairs[:, 2], [0, 0, 1]) or np.any(np.linalg.det(pairs[:, :2, :2]) <= 0)
    ):
        raise ValueError("pair transforms must be orientation-preserving homogeneous affines")
    valid = np.ones(len(pairs), bool) if valid is None else np.asarray(valid, bool)
    if valid.shape != (len(pairs),):
        raise ValueError("valid must have one entry per pair")
    cuts = set(int(i) for i in cuts_after)
    if any(i < 0 or i >= len(pairs) for i in cuts):
        raise ValueError("cut index outside pair range")
    starts = [0] + [i + 1 for i in range(len(pairs)) if i in cuts or not valid[i]]
    paths = np.repeat(np.eye(3)[None], len(pairs) + 1, axis=0)
    smooth = paths.copy()
    for start, end in zip(starts, starts[1:] + [len(paths)]):
        for i in range(start + 1, end):
            paths[i] = pairs[i - 1] @ paths[i - 1]
        if target_mode == "smoothed":
            smooth[start:end] = paths[start:end]
            if sigma > 0 and end - start > 1:
                smooth[start:end, :2] = gaussian_filter1d(paths[start:end, :2], sigma, axis=0, mode="nearest")
    if np.any(np.linalg.det(smooth[:, :2, :2]) <= 1e-8):
        raise ValueError("smoothed affine trajectory is singular; reduce smoothing or split the scene")
    corrections = paths @ np.linalg.inv(smooth)
    if rejected_pair_handling == "continuous" and (target_mode == "locked" or sigma > 0):
        corrections = _continuous_corrections(corrections, valid, cuts)
        # Keep the return-value identity corrections @ smooth == paths exact.
        smooth = np.linalg.solve(corrections, paths)
    return paths, smooth, corrections


def warp_frame(image, output_to_input, order=1):
    """Sample a frame once; return float32 pixels and in-bounds validity mask.

    No crop or invented border content: samples outside the input are zero and
    flagged invalid. All transformations use (y, x), never OpenCV (x, y).
    """
    a = np.asarray(image, np.float32)
    m = np.asarray(output_to_input, np.float64)
    if a.ndim != 2 or m.shape != (3, 3) or not np.isfinite(m).all() or not np.allclose(m[2], [0, 0, 1]):
        raise ValueError("expected 2D image and finite homogeneous affine")
    if order not in (0, 1, 3):
        raise ValueError("interpolation order must be 0, 1 or 3")
    out = affine_transform(
        a, m[:2, :2], m[:2, 2], output_shape=a.shape, order=order, mode="constant", cval=0.0
    )
    yy, xx = np.indices(a.shape, dtype=np.float64)
    y = m[0, 0] * yy + m[0, 1] * xx + m[0, 2]
    x = m[1, 0] * yy + m[1, 1] * xx + m[1, 2]
    valid = (y >= 0) & (y <= a.shape[0] - 1) & (x >= 0) & (x <= a.shape[1] - 1)
    return out.astype(np.float32), valid
