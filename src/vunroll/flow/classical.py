"""Classical dense optical flow baselines: TV-L1 and Farnebäck.

All functions use one convention (see ``vunroll.synthetic.warps``): ``flow``
is (2, H, W) = (dy, dx) on the grid of the reference frame ``I0``, with

    I0(y, x) ≈ I1(y + dy, x + dx).

TV-L1 (Zach, Pock & Bischof 2007; Wedel et al. 2009)
    Minimises  ∫ λ |I1(x + u) - I0(x)| + |∇u_x| + |∇u_y|.
    The L1 data term tolerates outliers (reconstruction noise, dust), the TV
    regulariser keeps motion boundaries sharp. λ is ``attachment`` in
    scikit-image: larger λ trusts the data more and gives a noisier field.

Structure-texture decomposition (Wedel et al. 2009)
    The X-ray frames have slow brightness changes between frames, which the
    brightness-constancy term reads as motion. Removing the ROF "structure"
    (cartoon) part and keeping the texture ``I - α·ROF(I)`` removes most of
    them while keeping edges.

Forward-backward consistency (Sundaram et al. 2010)
    A pixel is reliable when following the forward flow and then the backward
    flow brings it back: |w_f(x) + w_b(x + w_f(x))|² < a(|w_f|² + |w_b|²) + b.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from skimage.registration import optical_flow_tvl1
from skimage.restoration import denoise_tv_chambolle
from skimage.transform import resize


# --------------------------------------------------------------------------- #
# pre-processing
# --------------------------------------------------------------------------- #
def structure_texture(img: np.ndarray, weight: float = 0.1, alpha: float = 0.95) -> np.ndarray:
    """Texture part ``I - α·ROF(I)``, rescaled to [0, 1].

    ``weight`` is the ROF denoising weight (larger = smoother structure, more
    of the image ends up in the texture). Wedel et al. use α = 0.95.
    """
    img = img.astype(np.float32)
    structure = denoise_tv_chambolle(img, weight=weight)
    tex = img - alpha * structure
    lo, hi = np.percentile(tex, [0.5, 99.5])
    return np.clip((tex - lo) / (hi - lo + 1e-8), 0, 1).astype(np.float32)


def preprocess(img: np.ndarray, sigma: float = 0.0, st: bool = False, st_weight: float = 0.1) -> np.ndarray:
    """Optional Gaussian smoothing (removes frame-to-frame CT noise), then
    optional structure-texture decomposition (removes slow brightness drift)."""
    out = img.astype(np.float32)
    if sigma > 0:
        out = gaussian_filter(out, sigma).astype(np.float32)
    if st:
        out = structure_texture(out, st_weight)
    return out


def _rescale(img: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1.0:
        return img
    H, W = img.shape
    return resize(
        img, (round(H * scale), round(W * scale)), order=1, anti_aliasing=scale < 1, preserve_range=True
    ).astype(np.float32)


def _upsample_flow(flow: np.ndarray, shape: tuple[int, int], scale: float) -> np.ndarray:
    if scale == 1.0:
        return flow
    out = np.stack([resize(f, shape, order=1, preserve_range=True) for f in flow])
    return (out / scale).astype(np.float32)


# --------------------------------------------------------------------------- #
# flow estimators
# --------------------------------------------------------------------------- #
@dataclass
class TVL1Params:
    attachment: float = 15.0  # λ, data-term weight
    tightness: float = 0.3  # θ coupling (skimage default)
    num_warp: int = 5
    num_iter: int = 10
    tol: float = 1e-4
    prefilter: bool = True  # median filtering of the flow between warps
    scale: float = 1.0  # compute at this resolution, return full-res flow
    structure_texture: bool = True
    st_weight: float = 0.1
    sigma: float = 0.0  # Gaussian pre-smoothing in px (before ST)


def tvl1(I0: np.ndarray, I1: np.ndarray, p: TVL1Params | None = None) -> np.ndarray:
    p = p or TVL1Params()
    a = preprocess(I0, p.sigma, p.structure_texture, p.st_weight)
    b = preprocess(I1, p.sigma, p.structure_texture, p.st_weight)
    a, b = _rescale(a, p.scale), _rescale(b, p.scale)
    flow = optical_flow_tvl1(
        a,
        b,
        attachment=p.attachment,
        tightness=p.tightness,
        num_warp=p.num_warp,
        num_iter=p.num_iter,
        tol=p.tol,
        prefilter=p.prefilter,
        dtype=np.float32,
    )
    return _upsample_flow(flow, I0.shape, p.scale)


@dataclass
class FarnebackParams:
    pyr_scale: float = 0.5
    levels: int = 5
    winsize: int = 31
    iterations: int = 5
    poly_n: int = 7
    poly_sigma: float = 1.5
    scale: float = 1.0
    structure_texture: bool = False
    st_weight: float = 0.1
    sigma: float = 0.0


def farneback(I0: np.ndarray, I1: np.ndarray, p: FarnebackParams | None = None) -> np.ndarray:
    p = p or FarnebackParams()
    a = preprocess(I0, p.sigma, p.structure_texture, p.st_weight)
    b = preprocess(I1, p.sigma, p.structure_texture, p.st_weight)
    a, b = _rescale(a, p.scale), _rescale(b, p.scale)
    # OpenCV's polynomial expansion expects 0-255 intensities, even for float input.
    f = cv2.calcOpticalFlowFarneback(
        np.ascontiguousarray(a * 255, np.float32),
        np.ascontiguousarray(b * 255, np.float32),
        None,
        p.pyr_scale,
        p.levels,
        p.winsize,
        p.iterations,
        p.poly_n,
        p.poly_sigma,
        0,
    )
    flow = np.stack([f[..., 1], f[..., 0]]).astype(np.float32)  # (dx, dy) -> (dy, dx)
    return _upsample_flow(flow, I0.shape, p.scale)


# --------------------------------------------------------------------------- #
# reliability and error
# --------------------------------------------------------------------------- #
def sample_flow(flow: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Evaluate ``flow`` (2, H, W) at positions ``at`` = (y, x) arrays."""
    return np.stack([map_coordinates(f, at, order=1, mode="nearest") for f in flow])


def fb_consistency(fw: np.ndarray, bw: np.ndarray, a: float = 0.01, b: float = 0.5):
    """Reliability mask on the I0 grid from forward (I0→I1) and backward flow.

    Returns ``(mask, err)`` with ``err`` the squared round-trip error in px².
    """
    H, W = fw.shape[1:]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    at = np.stack([yy + fw[0], xx + fw[1]])
    bw_at = sample_flow(bw, at)
    err = ((fw + bw_at) ** 2).sum(0)
    bound = a * ((fw**2).sum(0) + (bw_at**2).sum(0)) + b
    inside = (at[0] >= 0) & (at[0] <= H - 1) & (at[1] >= 0) & (at[1] <= W - 1)
    return (err < bound) & inside, err


def epe(flow: np.ndarray, gt: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """End-point error statistics in pixels."""
    e = np.sqrt(((flow - gt) ** 2).sum(0))
    if mask is not None:
        e = e[mask]
    return {
        "epe_mean": float(e.mean()),
        "epe_median": float(np.median(e)),
        "epe_p95": float(np.percentile(e, 95)),
        "outliers_1px": float((e > 1.0).mean()),
    }
