import cv2
import numpy as np

from vunroll.stabilization.drift import patch_shifts
from vunroll.stabilization.pathsolve import lag_edges, measure_edge, solve_shot

CFG = {
    "scale": 0.5,
    "interior": 0.06,
    "grid": 6,
    "texture_keep": 0.5,
    "fb_tol": 0.0015,
    "ransac": 0.0015,
    "min_points": 40,
    "min_inlier_frac": 0.3,
    "max_points": 300,
    "huber": 0.002,
    "prior": 1e-6,
    "iterations": 5,
}


def texture(h=300, w=400, seed=0):
    rng = np.random.default_rng(seed)
    return (cv2.GaussianBlur(rng.uniform(0, 255, (h, w)), (0, 0), 3) * 3 % 255).astype(np.uint8)


def test_lag_edges():
    edges = lag_edges(10, 20, [1, 4])
    assert (10, 11) in edges and (18, 19) in edges and (10, 14) in edges and (16, 20) not in edges


def test_solve_shot_recovers_path_despite_outliers():
    rng = np.random.default_rng(1)
    true = np.repeat(np.eye(3)[None], 6, 0)
    true[:, :2, 2] = rng.normal(0, 10, (6, 2))
    true[:, :2, :2] += rng.normal(0, 0.003, (6, 2, 2))
    matches = []
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 2), (0, 4), (1, 5)]:
        u = np.vstack([rng.uniform(0, 1200, (2, 200)), np.ones(200)])
        p, q = (np.linalg.inv(true[i]) @ u)[:2], (np.linalg.inv(true[j]) @ u)[:2]
        q[:, :20] += rng.normal(0, 40, (2, 20))
        matches.append((i, j, p, q))
    D, _ = solve_shot(6, matches, 2000.0, CFG)
    u = np.vstack([rng.uniform(0, 1200, (2, 50)), np.ones(50)])
    G = [D[k] @ np.linalg.inv(true[k]) for k in range(6)]  # must be one common affine
    assert max(np.abs((G[k] - G[0]) @ u).max() for k in range(6)) < 1.0
    assert np.allclose(D.mean(0), np.eye(3), atol=1e-3)


def test_measure_edge_finds_a_shift():
    a = texture()
    b = np.roll(a, (4, -6), axis=(0, 1))
    valid = np.ones_like(a, bool)
    p, q = measure_edge(a, b, valid, valid, CFG, cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM))
    assert np.allclose(np.median(q - p, axis=1), [8, -12], atol=0.5)  # full resolution = 2x


def test_patch_shifts():
    a = texture(600, 800)
    d = patch_shifts(a, np.roll(a, (7, -3), axis=(0, 1)), np.ones_like(a, bool))
    assert len(d) > 5 and np.allclose(np.median(d, axis=0), [7, -3])
