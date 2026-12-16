import numpy as np
import pytest

from vunroll.stabilization.ncc_baseline.tilt import (
    compose_rotation_field,
    orientation_trend,
    rotation_about_center,
    rotation_angle,
)


def test_orientation_graph_rejects_invalid_configuration_and_edges():
    with pytest.raises(ValueError):
        orientation_trend(10, [], smoothness=float("nan"))
    with pytest.raises(ValueError):
        orientation_trend(-1, [])
    for edges in (
        [[0, 1, float("inf"), 1]],
        [[0, 1.5, 0.1, 1]],
        [[0, 10, 0.1, 1]],
        [[0, 1, 0.1, 0]],
        [[0, 1, 0.1]],
    ):
        with pytest.raises(ValueError):
            orientation_trend(10, edges)


def test_orientation_graph_recovers_slow_rotation_despite_outliers():
    rng = np.random.default_rng(9)
    n = 100
    t = np.arange(n)
    truth = 0.35 * np.sin(2 * np.pi * t / 90)
    truth -= truth.mean()
    edges = []
    for lag in (1, 4, 8):
        for i in range(n - lag):
            edges.append([i, i + lag, truth[i + lag] - truth[i] + rng.normal(0, 0.005), 1])
    for k in range(0, len(edges), 40):
        edges[k][2] += 0.8
    trend = orientation_trend(n, edges)
    assert np.sqrt(np.mean((trend - truth) ** 2)) < 0.025
    assert np.sqrt(np.mean((truth - trend) ** 2)) < 0.15 * np.sqrt(np.mean(truth**2))


def test_orientation_graph_bounds_and_missing_support():
    assert not orientation_trend(30, []).any()
    edges = [(i, i + 1, 0.5, 1) for i in range(29)]
    trend = orientation_trend(30, edges)
    assert abs(trend).max() <= 1.5 + 1e-8
    assert abs(np.diff(trend)).max() <= 0.05 + 1e-8
    # Missing middle links are interpolated, not treated as zero measurements.
    trend = orientation_trend(30, [e for e in edges if not 10 <= e[0] < 17])
    assert abs(np.diff(trend)).max() <= 0.05 + 1e-8


def test_centered_rotation_preserves_center_and_angle():
    m = rotation_about_center(0.8, (400, 500))
    center = np.array([199.5, 249.5, 1])
    np.testing.assert_allclose(m @ center, center, atol=1e-10)
    assert abs(rotation_angle(m) - 0.8) < 1e-12
    assert abs(np.linalg.det(m[:2, :2]) - 1) < 1e-12


def test_rotation_composes_with_spatially_varying_field():
    y, x = np.indices((100, 120), dtype=np.float32)
    field = np.stack([0.02 * y, 0.03 * x])
    m = rotation_about_center(1.0, y.shape)
    combined = compose_rotation_field(m, field)
    p = np.array([50.0, 60.0, 1.0])
    q = m @ p
    expected = q[:2] + [0.02 * q[0], 0.03 * q[1]] - p[:2]
    np.testing.assert_allclose(combined[:, 50, 60], expected, atol=1e-5)


def test_image_rotation_measurement_and_backward_correction_sign():
    from scipy.ndimage import gaussian_filter

    from vunroll.stabilization.ncc_baseline.ncc import NCCConfig, estimate_pair, warp_frame

    rng = np.random.default_rng(8)
    reference = gaussian_filter(rng.random((384, 480)), 2)
    reference = ((reference - reference.min()) / np.ptp(reference)).astype(np.float32)
    rotation = rotation_about_center(0.6, reference.shape)
    moving, valid = warp_frame(reference, np.linalg.inv(rotation))
    cfg = NCCConfig(patch_size=48, search_radius=12, step=24, sigma=1.5, min_patches=10, ransac_threshold=1)
    fit = estimate_pair(reference, moving, cfg, ~valid)
    assert fit.status == "affine" and abs(rotation_angle(fit.transform) - 0.6) < 0.03
    corrected, _ = warp_frame(moving, rotation)
    roi = np.s_[70:-70, 70:-70]
    assert np.mean(abs(corrected - reference)[roi]) < 0.15 * np.mean(abs(moving - reference)[roi])
