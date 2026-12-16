"""Flow-driven, fully locked stabilization of a virtually unrolled film.

Every frame of a shot is mapped onto one fixed reference, so the film
oscillation is removed rather than smoothed. The map from an output pixel p
to the raw frame is

    B_n(p) = A_n(p + F_n(p))

with A_n an affine (global motion) and F_n a smooth local field (residual
non-rigid wobble). The steps, run by scripts/stabilize_flow.py:

1. Shot cuts (``find_cuts``): pairs with almost no reliable flow and
   decorrelated image gradients.
2. Pair motion (``pair_affine``, ``locked_affines``): a RANSAC affine per pair
   from the precomputed TV-L1 flow, chained within each shot and anchored by
   ``shot_reference``.
3. Global path (module ``pathsolve``): the chain is corrected with long-range
   flow so that small pair errors cannot add up to drift.
4. Local wobble (``update_field``): F_{n+1} from F_n and the flow, damped by
   ``rho`` so that it cannot drift either.
5. Output (``required_padding``, ``render``): the margin the source frames
   need, and the final resampling (original pixels sampled once).

No character mask is used: moving figures fail the RANSAC and neighbour
consensus. Coordinates are (y, x). Half-resolution flow pixel (i, j) is
centred on full-resolution (2i + 0.5, 2j + 0.5).
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from vunroll.stabilization.fields import compose_affine_field, fit_field

# --- small geometry helpers ------------------------------------------------


def apply_affine(m, pts):
    """Apply a homogeneous (y, x) affine to points of shape (2, N)."""
    return m[:2, :2] @ pts + m[:2, 2:3]


def rotation_deg(m):
    return float(np.degrees(np.arctan2(m[1, 0] - m[0, 1], m[0, 0] + m[1, 1])))


def inside(pts, shape):
    return (pts[0] >= 0) & (pts[0] <= shape[0] - 1) & (pts[1] >= 0) & (pts[1] <= shape[1] - 1)


def half_grid(half_shape, stride=4):
    """Full-resolution centres of every ``stride``-th half-resolution pixel."""
    i, j = np.mgrid[0 : half_shape[0] : stride, 0 : half_shape[1] : stride]
    i, j = i.ravel(), j.ravel()
    return np.stack([2 * i + 0.5, 2 * j + 0.5]), (i, j)


def upsample_field(field, shape):
    """Bilinear upsampling of a field stored every s pixels (no-op at full size)."""
    if field.shape[1:] == tuple(shape):
        return field
    s = int(np.ceil(shape[0] / field.shape[1]))
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float32)
    return np.stack(
        [
            cv2.remap(
                np.ascontiguousarray(c, np.float32),
                xx / s,
                yy / s,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            for c in field
        ]
    )


class BackwardMap:
    """B(p) = A(p + F(p)), output -> raw coordinates; F is optional."""

    def __init__(self, affine=None, field=None):
        self.A = np.eye(3) if affine is None else np.asarray(affine, float)
        self.F = None if field is None else np.asarray(field, np.float32)

    def _field(self, q):
        return np.stack([map_coordinates(c, q, order=1, mode="nearest") for c in self.F])

    def __call__(self, p):
        q = np.asarray(p, float)
        if self.F is not None:
            q = q + self._field(q)
        return apply_affine(self.A, q)

    def inverse(self, r, iterations=40, tol=1e-3):
        """Solve B(p) = r; returns (p, converged). Fixed point q = s - F(q)."""
        s = apply_affine(np.linalg.inv(self.A), np.asarray(r, float))
        q, ok = s.copy(), np.ones(s.shape[1], bool)
        if self.F is not None:
            for _ in range(iterations):
                q = s - self._field(q)
            ok = (np.abs(q + self._field(q) - s).max(axis=0) < tol) & inside(q, self.F.shape[1:])
        return q, ok & np.isfinite(q).all(axis=0)


# --- 1. shot cuts -----------------------------------------------------------


def gradient_correlation(a, b):
    grad = lambda x: np.hypot(*np.gradient(cv2.GaussianBlur(x, (0, 0), 2)))
    return float(np.corrcoef(grad(a).ravel(), grad(b).ravel())[0, 1])


def reliable_flow(flow_pair):
    return (flow_pair["unc_dy"] < 1) & (flow_pair["unc_dx"] < 1)


def pair_indicators(flow_pair, frame0_small, frame1_small):
    return {
        "reliable_fraction": float(reliable_flow(flow_pair).mean()),
        "gradient_corr": gradient_correlation(frame0_small, frame1_small),
    }


def find_cuts(indicators, cfg):
    """A cut: almost no reliable flow and decorrelated image gradients."""
    return [
        n
        for n, r in enumerate(indicators)
        if r["reliable_fraction"] <= cfg["max_reliable_fraction"]
        and r["gradient_corr"] <= cfg["max_gradient_correlation"]
    ]


def shots(n_frames, cuts):
    """[start, stop) frame ranges between cuts."""
    bounds = [0] + [c + 1 for c in cuts] + [n_frames]
    return list(zip(bounds, bounds[1:]))


# --- 2. pair motion ----------------------------------------------------------


def flow_points(flow_pair, stride):
    """Points of raw frame n with reliable flow, and that flow."""
    reliable = reliable_flow(flow_pair)
    pts, (i, j) = half_grid(reliable.shape, stride)
    keep = reliable[i, j]
    return pts[:, keep], flow_pair["flow"][:, i, j][:, keep].astype(np.float64)


def pair_affine(points, flow, cfg):
    """Robust affine with points + flow ~ M points; identity if implausible."""
    if points.shape[1] < cfg["min_inliers"]:
        return np.eye(3), False
    src = points.T[:, ::-1].astype(np.float32)  # OpenCV wants (x, y)
    dst = (points + flow).T[:, ::-1].astype(np.float32)
    m, inliers = cv2.estimateAffine2D(
        src,
        dst,
        method=cv2.RANSAC,
        ransacReprojThreshold=cfg["ransac_px"],
        maxIters=4000,
        confidence=0.999,
        refineIters=20,
    )
    if m is None:
        return np.eye(3), False
    M = np.eye(3)
    M[0] = [m[1, 1], m[1, 0], m[1, 2]]
    M[1] = [m[0, 1], m[0, 0], m[0, 2]]
    ok = (
        inliers.sum() >= cfg["min_inliers"]
        and abs(np.linalg.det(M[:2, :2]) - 1) <= cfg["max_det_dev"]
        and abs(rotation_deg(M)) <= cfg["max_rot_deg"]
    )
    return (M, True) if ok else (np.eye(3), False)


def frame_boundary(shape, k=16):
    h, w = shape
    t = np.linspace(0, 1, k)
    return np.stack(
        [
            np.concatenate([t * (h - 1), np.full(k, h - 1), t * (h - 1), np.zeros(k)]),
            np.concatenate([np.zeros(k), t * (w - 1), np.full(k, w - 1), t * (w - 1)]),
        ]
    )


def shot_reference(paths, shape):
    """Constant affine H minimizing the boundary displacement of paths[n] @ H over the shot.

    Spreads the unavoidable border loss over the shot instead of
    concentrating it on its first or last frames. Linear least squares.
    """
    rows, rhs = [], []
    for P in paths:
        for y, x in frame_boundary(shape).T:
            rows.append(P[:2, :2] @ np.array([[y, x, 1, 0, 0, 0], [0, 0, 0, y, x, 1]], float))
            rhs.append(np.array([y, x]) - P[:2, 2])
    h = np.linalg.lstsq(np.concatenate(rows), np.concatenate(rhs), rcond=None)[0]
    H = np.eye(3)
    H[:2] = h.reshape(2, 3)
    return H


def locked_affines(pair_affines, cuts, n_frames, shape):
    """Output-to-raw affine of every frame: chained pair affines, one reference per shot."""
    out = np.repeat(np.eye(3)[None], n_frames, 0)
    for start, stop in shots(n_frames, cuts):
        paths = np.repeat(np.eye(3)[None], stop - start, 0)
        for k in range(1, stop - start):
            paths[k] = pair_affines[start + k - 1] @ paths[k - 1]
        out[start:stop] = paths @ shot_reference(paths, shape)
    return out


# --- 4. local wobble (step 3, the global path, is in pathsolve.py) -----------


def update_field(field, affine0, affine1, points, flow, cfg):
    """Field of frame n+1 from the field of frame n and the flow n -> n+1.

    A background point r of raw frame n is shown at p = B_n^{-1}(r) and is found
    in raw frame n+1 at r + f(r), i.e. at q = A_{n+1}^{-1}(r + f). The wanted
    F_{n+1}(p) is q - p. Increments over F_n are filtered (size, 7-neighbour
    consensus, spatial span) and interpolated as shared translation +
    ``fields.fit_field``; folding or too large fields are rejected.
    Returns (new_field, ok, reason).
    """
    h, w = field.shape[1:]
    p, ok = BackwardMap(affine0, field).inverse(points)
    q = apply_affine(np.linalg.inv(affine1), points + flow)
    keep = ok & inside(p, (h, w))
    p, q = p[:, keep], q[:, keep]
    if p.shape[1] < cfg["min_points"]:
        return field, False, "support"
    g = (q - p) - np.stack([map_coordinates(c, p, order=1, mode="nearest") for c in field])
    small = np.hypot(*g) <= cfg["max_shift"]
    g, p = g[:, small], p[:, small]
    if p.shape[1] < cfg["min_points"]:
        return field, False, "support"
    _, neighbours = cKDTree(p.T).query(p.T, k=min(7, p.shape[1]))
    agree = np.hypot(*(g - np.median(g.T[neighbours], axis=1).T)) <= cfg["consensus_px"]
    g, p = g[:, agree], p[:, agree]
    if p.shape[1] < cfg["min_points"] or min(np.ptp(p[0]) / h, np.ptp(p[1]) / w) < cfg["min_span"]:
        return field, False, "support"
    shift = np.median(g, axis=1)
    rows = np.column_stack([g[0] - shift[0], g[1] - shift[1], p[0], p[1]])
    local, ok = fit_field(rows, (h, w), bandwidth=cfg["bandwidth"], max_shift=2 * cfg["max_shift"])
    if not ok:
        return field, False, "fold"
    new = field + local + shift[:, None, None].astype(np.float32)
    a, b = np.gradient(new[0])
    c, d = np.gradient(new[1])
    jac = (1 + a) * (1 + d) - b * c
    if (
        not np.isfinite(new).all()
        or jac.min() < 0.5
        or jac.max() > 1.5
        or np.linalg.norm(new, axis=0).max() > cfg["max_total_shift"]
    ):
        return field, False, "guard"
    return new.astype(np.float32), True, ""


# --- 5. output --------------------------------------------------------------


class Maps:
    """A stabilization stage: per-frame affines (N, 3, 3) and optional local fields
    (N, 2, h, w) stored at any stride. Works for the NCC baseline stages too."""

    def __init__(self, affines, fields, shape):
        self.affines, self.fields, self.shape = affines, fields, tuple(shape)

    @classmethod
    def load(cls, transforms, fields, shape):
        """transforms: .npz with 'output_to_input'; fields: .npy or None."""
        return cls(
            np.load(transforms)["output_to_input"],
            None if fields in (None, "none") else np.load(fields, mmap_mode="r"),
            shape,
        )

    def field(self, n):
        if self.fields is None:
            return np.zeros((2, *self.shape), np.float32)
        return upsample_field(np.asarray(self.fields[n], np.float32), self.shape)

    def coords(self, n):
        d = compose_affine_field(self.affines[n], self.field(n))
        yy, xx = np.indices(self.shape, dtype=np.float32)
        return yy + d[0], xx + d[1]

    def backward_map(self, n):
        return BackwardMap(self.affines[n], self.field(n))


def required_padding(maps, n_frames, safety_px=30, round_to=10):
    """Margin (rows, columns per side) the source frames need so no output pixel falls outside."""
    h, w = maps.shape
    over_y = over_x = 0.0
    for n in range(n_frames):
        y, x = maps.coords(n)
        over_y = max(over_y, -y.min(), y.max() - (h - 1))
        over_x = max(over_x, -x.min(), x.max() - (w - 1))
    up = lambda v: int(np.ceil((v + safety_px) / round_to) * round_to)
    return up(over_y), up(over_x)


def render(source_frame, coords, pad=(0, 0)):
    """Sample a (padded) source frame at output coordinates; returns (image, valid)."""
    y, x = coords[0] + pad[0], coords[1] + pad[1]
    image = map_coordinates(source_frame, [y, x], order=1, mode="constant")
    return image.astype(np.float32), inside(np.stack([y, x]), source_frame.shape)
