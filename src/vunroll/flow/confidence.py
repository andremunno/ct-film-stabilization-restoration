"""Per-pixel confidence indicators for a dense flow field.

Convention as in ``vunroll.flow.classical``: ``flow`` is (2, H, W) = (dy, dx)
on the grid of ``I0`` with I0(y, x) ≈ I1(y + dy, x + dx).

Every indicator is returned as an *uncertainty* (larger = less reliable), so
they can be compared and combined directly. They answer different questions:

``fb``          forward-backward round trip error (px). Catches occlusions and
                random errors; blind to errors the method makes the same way in
                both directions (regularisation filling a flat area).
``tensor_dy``,  predicted standard deviation of each flow component from the
``tensor_dx``   local structure tensor J = G_ρ * [∇I ∇Iᵀ]. A vertical line
                constrains dx but not dy: tensor_dy is large there. This is the
                aperture problem, per direction.
``tensor_min``  1 / sqrt(smallest eigenvalue of J): low texture in some direction.
``residual``    photometric error after warping I1 back with the flow, on the
                pre-processed images (brightness drift removed). A wrong flow
                leaves a residual where there is texture to compare.
``change``      local magnitude of the temporal difference |I1 - I0| (smoothed
                frames): large on characters and other moving content.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, sobel

from vunroll.flow.classical import fb_consistency, preprocess


def warp_back(I1: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """I1 sampled at x + flow(x): equals I0 where the flow is right."""
    H, W = I1.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    return map_coordinates(I1, [yy + flow[0], xx + flow[1]], order=1, mode="nearest")


def structure_tensor(img: np.ndarray, rho: float = 6.0):
    """Smoothed structure tensor components (Jyy, Jxy, Jxx)."""
    gy, gx = sobel(img, 0) / 8.0, sobel(img, 1) / 8.0
    return (gaussian_filter(gy * gy, rho), gaussian_filter(gy * gx, rho), gaussian_filter(gx * gx, rho))


def indicators(
    I0: np.ndarray,
    I1: np.ndarray,
    fw: np.ndarray,
    bw: np.ndarray | None = None,
    sigma: float = 2.0,
    st: bool = True,
    st_weight: float = 0.2,
    rho: float = 6.0,
) -> dict[str, np.ndarray]:
    """All uncertainty maps for the forward flow ``fw`` (I0 -> I1).

    ``sigma``/``st``/``st_weight`` should match the flow's own pre-processing,
    so that the tensor and the residual see the image the flow saw.
    """
    P0 = preprocess(I0, sigma, st, st_weight)
    P1 = preprocess(I1, sigma, st, st_weight)
    out: dict[str, np.ndarray] = {}

    if bw is not None:
        _, err = fb_consistency(fw, bw)
        out["fb"] = np.sqrt(err).astype(np.float32)

    Jyy, Jxy, Jxx = structure_tensor(P0, rho)
    det = Jyy * Jxx - Jxy**2
    tr = Jyy + Jxx
    eps = (1e-3 * np.median(tr)) ** 2 + 1e-12
    # inverse tensor ~ covariance of the flow estimate (Lucas-Kanade view)
    out["tensor_dy"] = np.sqrt(Jxx / (det + eps)).astype(np.float32)
    out["tensor_dx"] = np.sqrt(Jyy / (det + eps)).astype(np.float32)
    lam_min = 0.5 * (tr - np.sqrt((Jyy - Jxx) ** 2 + 4 * Jxy**2))
    out["tensor_min"] = (1.0 / np.sqrt(np.maximum(lam_min, 0) + 1e-6 * np.median(tr))).astype(np.float32)

    out["residual"] = gaussian_filter(np.abs(P0 - warp_back(P1, fw)), rho).astype(np.float32)
    S0, S1 = gaussian_filter(I0.astype(np.float32), 3), gaussian_filter(I1.astype(np.float32), 3)
    out["change"] = gaussian_filter(np.abs(S1 - S0), 3 * rho).astype(np.float32)
    return out


def rank_normalise(u: np.ndarray) -> np.ndarray:
    """Map an uncertainty map to its percentile rank in [0, 1]."""
    flat = u.ravel()
    r = np.empty(flat.size, np.float32)
    r[np.argsort(flat, kind="stable")] = np.linspace(0, 1, flat.size, dtype=np.float32)
    return r.reshape(u.shape)


def combine_ranks(ind: dict[str, np.ndarray], keys) -> np.ndarray:
    """Average percentile rank of the chosen indicators (no training needed)."""
    return np.mean([rank_normalise(ind[k]) for k in keys], axis=0)


def features(ind: dict[str, np.ndarray], keys) -> np.ndarray:
    """(N, K) log-features for a learned combination."""
    return np.stack([np.log(ind[k].ravel() + 1e-6) for k in keys], 1)


def sparsification(uncertainty: np.ndarray, error: np.ndarray, fractions=None):
    """Mean error of the kept pixels after removing the most uncertain fraction.

    Returns (fractions, curve, oracle, random_level). The oracle removes the
    pixels with the largest true error; a random ordering stays flat at the
    mean error. AUSE = mean(curve - oracle): 0 is perfect.
    """
    if fractions is None:
        fractions = np.linspace(0, 0.9, 19)
    u, e = uncertainty.ravel(), error.ravel()
    n = e.size
    by_u = e[np.argsort(u)]  # most confident first
    by_e = np.sort(e)  # oracle
    cu = np.cumsum(by_u) / np.arange(1, n + 1)
    ce = np.cumsum(by_e) / np.arange(1, n + 1)
    keep = np.maximum(1, ((1 - fractions) * n).astype(int)) - 1
    return fractions, cu[keep], ce[keep], float(e.mean())


def ause(uncertainty: np.ndarray, error: np.ndarray) -> float:
    f, c, o, _ = sparsification(uncertainty, error)
    return float(np.mean(c - o))
