"""Frame pairs with a known displacement field, built from real frames.

There is no ground-truth motion for the X-ray frames, so every pairwise method
(patch NCC, TV-L1, Farnebäck, later RAFT) is tuned and compared here, on real
frame content moved by a field we choose. The optical scan stays the test set.

Convention (the same as ``skimage.registration.optical_flow_tvl1``)
------------------------------------------------------------------
``flow`` has shape (2, H, W) = (dy, dx) on the grid of the *reference* frame
``I0``, and

    I0(y, x) = I1(y + dy(y, x), x + dx(y, x)).

Building the pair this way makes the ground truth exact: we take a real frame
as ``I1`` and sample it at ``x + d(x)`` to obtain ``I0``. No field inversion is
needed, so the only error is the bilinear/cubic interpolation of ``I1``.

Deformation model
-----------------
The field is the sum of three parts, chosen to mimic what is left after
border locking:

* ``affine``: small translation, rotation, scale and shear (global drift);
* ``smooth``: a random low-frequency field (local stretching and waves from
  the emulsion walk), from Gaussian-filtered noise with a set RMS amplitude;
* ``bands`` (optional): a displacement that changes along one axis only,
  confined to narrow vertical bands, like the seams between CT blocks;
* ``objects`` (optional): a few smooth-edged blobs that translate
  independently of the background by tens of pixels, like the characters.
  Without them a benchmark rewards over-smoothed flow, which on the real
  frames spreads the characters' motion onto the static border. Pixels near
  blob edges (where the single backward map is not a physical occlusion
  model) are excluded from the valid mask.

Photometric changes are applied to ``I0`` after warping: a low-frequency gain
and offset (slow brightness drift between frames) and Gaussian noise.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter, map_coordinates


@dataclass
class WarpParams:
    # affine part (pixels / radians / relative)
    max_shift: float = 3.0
    max_rot_deg: float = 0.3
    max_scale: float = 0.005
    max_shear: float = 0.003
    # smooth non-rigid part
    smooth_rms: float = 1.5  # RMS displacement in pixels
    smooth_sigma: float = 120.0  # correlation length in pixels
    # seam-like bands
    n_bands: int = 0
    band_width: float = 25.0
    band_amp: float = 2.0
    # photometric
    gain_rms: float = 0.05  # relative low-frequency gain change
    offset_rms: float = 0.02  # low-frequency offset (image in [0, 1])
    photo_sigma: float = 200.0
    noise_std: float = 0.01
    # independently moving objects (scene motion)
    n_objects: int = 0
    object_radius: tuple[float, float] = (100.0, 260.0)
    object_shift: tuple[float, float] = (10.0, 60.0)
    object_edge: float = 6.0  # blob edge softness (px)
    # character-like silhouettes: dark, sharp-edged, composited as a layer
    n_silhouettes: int = 0
    silhouette_radius: tuple[float, float] = (60.0, 200.0)
    silhouette_shift: tuple[float, float] = (10.0, 60.0)
    silhouette_level: float = 0.06  # intensity of the dark silhouettes
    # CT-like noise: denoise the source frame, then add independent noise to
    # each frame (the CT background noise changes from frame to frame)
    clean_sigma: float = 0.0  # Gaussian denoising of the source (0 = off)
    order: int = 3  # interpolation order for sampling I1
    components: tuple[str, ...] = field(default=("affine", "smooth", "bands", "objects", "silhouettes"))


def _smooth_field(rng, shape, sigma, rms):
    """Random smooth scalar field with a given RMS, computed at low resolution."""
    H, W = shape
    f = max(1, int(sigma // 8))  # downsample factor for speed
    h, w = max(4, H // f + 2), max(4, W // f + 2)
    g = gaussian_filter(rng.standard_normal((h, w)), sigma / f, mode="wrap")
    g -= g.mean()
    s = g.std()
    if s > 0:
        g *= rms / s
    yy = np.linspace(0, h - 1, H)[:, None] * np.ones((1, W))
    xx = np.ones((H, 1)) * np.linspace(0, w - 1, W)[None, :]
    return map_coordinates(g, [yy, xx], order=1, mode="nearest")


def random_flow(shape, p: WarpParams, rng) -> np.ndarray:
    """Draw a displacement field (2, H, W) = (dy, dx) from the model above."""
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    cy, cx = (H - 1) / 2, (W - 1) / 2
    flow = np.zeros((2, H, W))

    if "affine" in p.components:
        th = np.deg2rad(rng.uniform(-p.max_rot_deg, p.max_rot_deg))
        s = 1 + rng.uniform(-p.max_scale, p.max_scale)
        sh = rng.uniform(-p.max_shear, p.max_shear)
        A = s * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        A = A @ np.array([[1, sh], [0, 1]])
        t = rng.uniform(-p.max_shift, p.max_shift, 2)
        y0, x0 = yy - cy, xx - cx
        flow[0] += (A[0, 0] - 1) * y0 + A[0, 1] * x0 + t[0]
        flow[1] += A[1, 0] * y0 + (A[1, 1] - 1) * x0 + t[1]

    if "smooth" in p.components and p.smooth_rms > 0:
        flow[0] += _smooth_field(rng, shape, p.smooth_sigma, p.smooth_rms / np.sqrt(2))
        flow[1] += _smooth_field(rng, shape, p.smooth_sigma, p.smooth_rms / np.sqrt(2))

    if "bands" in p.components and p.n_bands > 0:
        for _ in range(p.n_bands):
            xc = rng.uniform(0.1 * W, 0.9 * W)
            prof = np.exp(-0.5 * ((xx[0] - xc) / (p.band_width / 2)) ** 2)
            amp = rng.uniform(-p.band_amp, p.band_amp, 2)
            flow[0] += amp[0] * prof[None, :]
            flow[1] += amp[1] * prof[None, :]
    return flow.astype(np.float32)


def object_layer(shape, p: WarpParams, rng):
    """Blob weights (K, H, W) in [0, 1] and per-blob shifts (K, 2)."""
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    ws, ts = [], []
    for _ in range(p.n_objects):
        cy, cx = rng.uniform(0.15 * H, 0.85 * H), rng.uniform(0.15 * W, 0.85 * W)
        ry, rx = rng.uniform(*p.object_radius, 2)
        th = rng.uniform(0, np.pi)
        y0, x0 = yy - cy, xx - cx
        u = (np.cos(th) * x0 + np.sin(th) * y0) / rx
        v = (-np.sin(th) * x0 + np.cos(th) * y0) / ry
        r = np.sqrt(u**2 + v**2)
        edge = p.object_edge / max(min(rx, ry), 1)
        ws.append(1 / (1 + np.exp((r - 1) / edge)))
        ang = rng.uniform(0, 2 * np.pi)
        mag = rng.uniform(*p.object_shift)
        ts.append([mag * np.sin(ang), mag * np.cos(ang)])
    return np.array(ws), np.array(ts)


def warp(I1: np.ndarray, flow: np.ndarray, order: int = 3) -> np.ndarray:
    """Return ``I0`` with ``I0(y, x) = I1(y + dy, x + dx)``."""
    H, W = I1.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    return map_coordinates(I1, [yy + flow[0], xx + flow[1]], order=order, mode="reflect").astype(np.float32)


def photometric(img: np.ndarray, p: WarpParams, rng) -> np.ndarray:
    out = img.astype(np.float32)
    if p.gain_rms > 0:
        out = out * (1 + _smooth_field(rng, img.shape, p.photo_sigma, p.gain_rms))
    if p.offset_rms > 0:
        out = out + _smooth_field(rng, img.shape, p.photo_sigma, p.offset_rms)
    return np.clip(out, 0, 1).astype(np.float32)


def valid_mask(flow: np.ndarray, margin: int = 2) -> np.ndarray:
    """Pixels whose sample ``x + d`` stays inside ``I1`` (no reflected content)."""
    H, W = flow.shape[1:]
    yy, xx = np.mgrid[0:H, 0:W]
    y, x = yy + flow[0], xx + flow[1]
    return (y >= margin) & (y <= H - 1 - margin) & (x >= margin) & (x <= W - 1 - margin)


def _silhouette_masks(shape, p: WarpParams, rng):
    """Sharp blob masks M1 (in I1 coordinates) with irregular outlines, and shifts."""
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    out = []
    for _ in range(p.n_silhouettes):
        cy, cx = rng.uniform(0.2 * H, 0.8 * H), rng.uniform(0.2 * W, 0.8 * W)
        r0 = rng.uniform(*p.silhouette_radius)
        ang = np.arctan2(yy - cy, xx - cx)
        # irregular radius: a few random harmonics, like a cartoon outline
        rad = r0 * (
            1 + sum(rng.uniform(-0.25, 0.25) * np.cos(k * ang + rng.uniform(0, 6.3)) for k in (2, 3, 5))
        )
        m = np.hypot(yy - cy, xx - cx) < rad
        a = rng.uniform(0, 2 * np.pi)
        t = rng.uniform(*p.silhouette_shift) * np.array([np.sin(a), np.cos(a)])
        out.append((m, t))
    return out


def make_pair(frame: np.ndarray, p: WarpParams | None = None, seed: int = 0, return_objects: bool = False):
    """Synthetic pair from one real frame.

    Returns ``I0, I1, flow, mask``: ``I1`` is the frame (with independent
    noise), ``I0`` is it warped by ``flow`` and photometrically perturbed, and
    ``mask`` marks where the ground truth is valid. With ``return_objects``
    a fifth output marks the moving objects (blob weight > 0.5).
    """
    p = p or WarpParams()
    rng = np.random.default_rng(seed)
    I1 = frame.astype(np.float32)
    if p.clean_sigma > 0:
        I1 = gaussian_filter(I1, p.clean_sigma).astype(np.float32)
    flow = random_flow(I1.shape, p, rng)
    mask = np.ones(I1.shape, bool)
    objects = np.zeros(I1.shape, bool)
    if "objects" in p.components and p.n_objects > 0:
        ws, ts = object_layer(I1.shape, p, rng)
        for w, t in zip(ws, ts):
            flow[0] = (1 - w) * flow[0] + w * (flow[0] + t[0])
            flow[1] = (1 - w) * flow[1] + w * (flow[1] + t[1])
            # exclude the blob rim and the background it uncovers/covers
            mask &= ~((w > 0.02) & (w < 0.98))
            objects |= w > 0.5
        flow = flow.astype(np.float32)
    I0 = photometric(warp(I1, flow, p.order), p, rng)
    if "silhouettes" in p.components and p.n_silhouettes > 0:
        # layered composite: the background moves with ``flow``, each silhouette
        # moves rigidly by t, and occluded/disoccluded pixels are invalid
        H, W = I1.shape
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        level = np.float32(p.silhouette_level)
        bg_at = np.stack([yy + flow[0], xx + flow[1]])
        for M1, t in _silhouette_masks(I1.shape, p, rng):
            M0 = map_coordinates(M1.astype(np.float32), [yy + t[0], xx + t[1]], order=0) > 0.5
            occluded = map_coordinates(M1.astype(np.float32), bg_at, order=0) > 0.5
            I1 = np.where(M1, level, I1).astype(np.float32)
            I0 = np.where(M0, level, I0).astype(np.float32)
            flow[0] = np.where(M0, t[0], flow[0])
            flow[1] = np.where(M0, t[1], flow[1])
            rim = binary_dilation(M0, iterations=3) & ~binary_erosion(M0, iterations=3)
            mask &= ~(rim | (occluded & ~M0))
            objects |= M0
    if p.noise_std > 0:  # independent noise in each frame
        I0 = np.clip(I0 + rng.normal(0, p.noise_std, I0.shape), 0, 1).astype(np.float32)
        I1 = np.clip(I1 + rng.normal(0, p.noise_std, I1.shape), 0, 1).astype(np.float32)
    mask &= valid_mask(flow)
    return (I0, I1, flow, mask, objects) if return_objects else (I0, I1, flow, mask)
