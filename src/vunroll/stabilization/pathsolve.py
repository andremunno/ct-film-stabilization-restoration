"""Step 3 of flowlock: the global path of a shot, every frame tied to the others by many measurements.

Chaining pair affines (flowlock.locked_affines) lets a small per-pair error add
up to tens of pixels over a long shot. Here the chained path is only a start:

1. ``prestabilize``: render all frames with the chained affines (half resolution),
   so any two frames of a shot are close and dense flow between them is reliable.
2. ``measure_edge``: dense flow between frames i and i+L for lags L = 1, 2, 4, ...
   Points are kept if forward and backward flow agree, the image has texture there
   and they follow a common affine (RANSAC). Film-fixed features (frame edges) are
   cut away by an interior margin. No character mask is needed: moving figures fail
   the RANSAC consensus.
3. ``solve_shot``: one correction affine D_k per frame so that matched points meet,
   D_i p = D_j q for all edges at once (sparse robust least squares, Huber IRLS).
   Long edges bound the drift; short edges keep neighbours consistent.

All thresholds are fractions of the frame diagonal, so nothing depends on one roll.
Coordinates are (y, x), full resolution unless stated.
"""

import cv2
import numpy as np
from scipy.sparse import csr_matrix, diags, identity, vstack
from scipy.sparse.linalg import spsolve

from vunroll.stabilization.drift import to_u8
from vunroll.stabilization.flowlock import Maps, render


def lag_edges(start, stop, lags):
    """(i, j) pairs of a shot: every lag in ``lags``, starts spaced by lag // 4."""
    edges = []
    for lag in lags:
        edges += [(i, i + lag) for i in range(start, stop - lag, max(1, lag // 4))]
    return edges


def prestabilize(source, affines, shape, pad, scale):
    """Frames rendered with the given affines, as uint8 at ``scale`` plus valid masks."""
    maps = Maps(affines, None, shape)
    size = (int(shape[1] * scale), int(shape[0] * scale))
    images, valids = [], []
    for k in range(len(affines)):
        image, valid = render(source.frame(k), maps.coords(k), pad)
        images.append(cv2.resize(to_u8(image, valid), size, interpolation=cv2.INTER_AREA))
        valids.append(cv2.resize(valid.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0)
    return np.stack(images), np.stack(valids)


def _sample(flow, pts):
    """Bilinear flow (dy, dx) at (y, x) points of a cv2 (dx, dy) flow image."""
    m = [
        cv2.remap(
            np.ascontiguousarray(flow[..., c]),
            pts[1].astype(np.float32)[None],
            pts[0].astype(np.float32)[None],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )[0]
        for c in (1, 0)
    ]
    return np.stack(m)


def measure_edge(img_i, img_j, valid_i, valid_j, cfg, dis):
    """Matched points (p in frame i, q in frame j), full-res (y, x), or None."""
    h, w = img_i.shape
    diag = np.hypot(h, w) / cfg["scale"]  # full-resolution diagonal
    tol = lambda frac: frac * diag * cfg["scale"]  # a full-res fraction, in half-res pixels
    fwd, bwd = dis.calc(img_i, img_j, None), dis.calc(img_j, img_i, None)
    g = cfg["grid"]
    my, mx = int(cfg["interior"] * h), int(cfg["interior"] * w)
    y, x = np.mgrid[my : h - my : g, mx : w - mx : g]
    p = np.stack([y.ravel(), x.ravel()]).astype(float)
    texture = cv2.cornerMinEigenVal(img_i, 7)[y.ravel(), x.ravel()]
    keep = valid_i[y.ravel(), x.ravel()] & (texture >= np.quantile(texture, 1 - cfg["texture_keep"]))
    p = p[:, keep]
    q = p + _sample(fwd, p)
    qi = np.round(q).astype(int)
    ok = (qi[0] >= 0) & (qi[0] < h) & (qi[1] >= 0) & (qi[1] < w)
    p, q, qi = p[:, ok], q[:, ok], qi[:, ok]
    ok = valid_j[qi[0], qi[1]] & (np.hypot(*(q - p + _sample(bwd, q))) <= tol(cfg["fb_tol"]))
    p, q = p[:, ok], q[:, ok]
    if p.shape[1] < cfg["min_points"]:
        return None
    m, inliers = cv2.estimateAffine2D(
        p[::-1].T.astype(np.float32),
        q[::-1].T.astype(np.float32),
        method=cv2.RANSAC,
        ransacReprojThreshold=tol(cfg["ransac"]),
        maxIters=2000,
        confidence=0.999,
    )
    if m is None:
        return None
    inliers = inliers.ravel().astype(bool)
    if inliers.sum() < cfg["min_points"] or inliers.mean() < cfg["min_inlier_frac"]:
        return None
    p, q = p[:, inliers], q[:, inliers]
    if p.shape[1] > cfg["max_points"]:
        pick = np.random.default_rng(0).choice(p.shape[1], cfg["max_points"], replace=False)
        p, q = p[:, pick], q[:, pick]
    full = lambda z: (z + 0.5) / cfg["scale"] - 0.5
    return full(p), full(q)


def solve_shot(n, matches, diag, cfg):
    """Correction affines D_0..D_{n-1} (3x3) with D_i p ~ D_j q for all matches.

    matches: list of (i, j, p, q) with frame indices local to the shot. Gauge: the
    mean of all D is the identity; a weak prior pulls every D towards the identity
    (frames without edges keep their chained affine). Points are scaled by the
    diagonal, residuals too; robust Huber loss by reweighting.
    """
    rows, cols, vals, r = [], [], [], 0
    for i, j, p, q in matches:
        p, q = p / diag, q / diag
        m = p.shape[1]
        for c in range(2):  # equation for coordinate c of every point: (D_i p)_c - (D_j q)_c = 0
            for k, z, sign in ((i, p, 1.0), (j, q, -1.0)):
                for t, coef in enumerate((z[0], z[1], np.ones(m))):
                    rows.append(r + np.arange(m))
                    cols.append(np.full(m, 6 * k + 3 * c + t))
                    vals.append(sign * coef)
            r += m
    rows, cols, vals = map(np.concatenate, (rows, cols, vals))
    data = csr_matrix((vals, (rows, cols)), shape=(r, 6 * n))
    eye = np.tile([1.0, 0, 0, 0, 1, 0], n)
    gauge = csr_matrix((np.ones(6 * n), (np.tile(np.arange(6), n), np.arange(6 * n))), shape=(6, 6 * n))
    prior, strong = np.sqrt(cfg["prior"]), 100.0
    x, weights = eye.copy(), np.ones(r)
    for _ in range(cfg["iterations"]):
        A = vstack([diags(np.sqrt(weights)) @ data, prior * identity(6 * n), strong * gauge]).tocsr()
        b = np.concatenate([np.zeros(r), prior * eye, strong * n * np.array([1.0, 0, 0, 0, 1, 0])])
        x = spsolve((A.T @ A).tocsc(), A.T @ b)
        res = np.abs(data @ x)
        weights = np.where(res <= cfg["huber"], 1.0, cfg["huber"] / np.maximum(res, 1e-12))
    D = np.repeat(np.eye(3)[None], n, 0)
    D[:, :2, :] = x.reshape(n, 2, 3)
    D[:, :2, 2] *= diag  # back from diagonal units to pixels
    return D, float(np.sqrt(np.median(res**2)) * diag)
