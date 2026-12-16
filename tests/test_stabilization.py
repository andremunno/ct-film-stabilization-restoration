"""Regression tests for physical conventions and independent NCC recovery."""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from vunroll.stabilization.ncc_baseline.ncc import (
    NCCConfig,
    build_trajectory,
    estimate_pair,
    fit_affine,
    warp_frame,
)
from vunroll.synthetic.warps import WarpParams, make_pair


def texture(shape=(256, 320), seed=9):
    image = gaussian_filter(np.random.default_rng(seed).random(shape), 1.5)
    return ((image - image.min()) / np.ptp(image)).astype(np.float32)


def shift_rows(matrix, shape=(500, 600)):
    y, x = np.meshgrid(np.linspace(40, shape[0] - 40, 8), np.linspace(40, shape[1] - 40, 9), indexing="ij")
    pts = np.column_stack([y.ravel(), x.ravel()])
    delta = pts @ (matrix[:2, :2] - np.eye(2)).T + matrix[:2, 2]
    return np.column_stack([delta, pts])


def test_affine_recovers_full_matrix_with_moving_foreground_outliers():
    matrix = np.array([[1.004, 0.002, 2.3], [-0.001, 0.997, -1.8], [0, 0, 1.0]])
    rows = shift_rows(matrix)
    rows[:18, :2] += [18, -15]  # 25% independent scene motion
    fit = fit_affine(rows, (500, 600))
    assert fit.status == "affine"
    np.testing.assert_allclose(fit.transform, matrix, atol=2e-5)
    assert fit.inliers.sum() == 54


def test_collinear_support_uses_translation_and_implausible_motion_is_rejected():
    rows = np.column_stack([np.tile([2.0, -3.0], (20, 1)), np.full(20, 100.0), np.linspace(0, 500, 20)])
    fit = fit_affine(rows, (500, 600))
    assert fit.status == "translation"
    np.testing.assert_allclose(fit.transform[:2, 2], [2, -3])
    rows[:, 0] = 100
    assert fit_affine(rows, (500, 600)).status == "implausible"


def test_no_measurement_and_masked_measurement_are_explicit_failures():
    image = texture()
    cfg = NCCConfig(patch_size=32, search_radius=10, step=28, sigma=1.0, min_patches=6)
    blank = estimate_pair(np.zeros_like(image), np.zeros_like(image), cfg)
    masked = estimate_pair(image, image, cfg, exclude_mask=np.ones_like(image, bool))
    for fit in (blank, masked):
        assert not fit.valid and fit.status == "insufficient"
        np.testing.assert_array_equal(fit.transform, np.eye(3))
    with pytest.raises(ValueError):
        estimate_pair(image, image, cfg, exclude_mask=np.zeros((2, 2)))


@pytest.mark.parametrize("seed", [2, 5, 8])
def test_ncc_recovers_synthetic_affine_with_correct_yx_sign(seed):
    cfg = NCCConfig(patch_size=32, search_radius=10, step=28, sigma=1.0, min_patches=6, ransac_threshold=0.5)
    params = WarpParams(
        components=("affine",),
        max_shift=3,
        max_rot_deg=0.3,
        max_scale=0.004,
        max_shear=0.002,
        gain_rms=0,
        offset_rms=0,
        noise_std=0.002,
    )
    a, b, ground_truth, valid = make_pair(texture(), params, seed=seed)
    fit = estimate_pair(a, b, cfg)
    assert fit.valid
    yy, xx = np.indices(a.shape)
    pts = np.stack([yy, xx], axis=-1)
    predicted = pts @ (fit.transform[:2, :2] - np.eye(2)).T + fit.transform[:2, 2]
    errors = np.linalg.norm(predicted - np.moveaxis(ground_truth, 0, -1), axis=-1)
    assert np.median(errors[valid]) < 0.2
    registered, support = warp_frame(b, fit.transform)
    assert np.mean(np.abs(registered[support & valid] - a[support & valid])) < 0.02


def test_noncommuting_composition_and_backward_sampling_direction():
    first = np.array([[1.01, 0.002, 2.0], [0, 0.997, -1.0], [0, 0, 1.0]])
    second = np.array([[0.996, 0, -1.0], [0.003, 1.002, 3.0], [0, 0, 1.0]])
    paths, smooth, corrections = build_trajectory([first, second], sigma=0)
    np.testing.assert_allclose(paths[2], second @ first)
    np.testing.assert_allclose(corrections, np.repeat(np.eye(3)[None], 3, axis=0), atol=1e-12)
    image = np.arange(80 * 90, dtype=np.uint16).reshape(80, 90)
    translated = np.eye(3)
    translated[:2, 2] = [3, -2]
    out, valid = warp_frame(image, translated)
    np.testing.assert_allclose(out[:-3, 2:], image[3:, :-2])
    assert out.dtype == np.float32 and valid.dtype == bool
    assert valid[:-3, 2:].all() and not valid[-3:, :].any() and not valid[:, :2].any()
    assert np.all(out[~valid] == 0)


def test_temporal_filter_reduces_jitter_retains_trend_and_resets_on_failures():
    t = np.arange(101)
    positions = 0.08 * t + 2 * np.where(t % 2, 1, -1)
    pairs = np.repeat(np.eye(3)[None], 100, axis=0)
    pairs[:, 0, 2] = np.diff(positions)
    paths, smooth, correction = build_trajectory(pairs, sigma=3)
    before = np.std(np.diff(paths[10:-10, 0, 2], n=2))
    after = np.std(np.diff(smooth[10:-10, 0, 2], n=2))
    assert after < 0.01 * before
    assert abs(np.polyfit(t[15:-15], smooth[15:-15, 0, 2], 1)[0] - 0.08) < 1e-4
    np.testing.assert_allclose(correction @ smooth, paths, atol=1e-10)
    valid = np.ones(100, bool)
    valid[49] = False
    paths, smooth, _ = build_trajectory(pairs, sigma=3, cuts_after=[19], valid=valid)
    np.testing.assert_array_equal(paths[[0, 20, 50]], np.repeat(np.eye(3)[None], 3, axis=0))
    changed = pairs.copy()
    changed[19, :2, 2] = 5000
    changed[49, :2, 2] = -5000
    np.testing.assert_allclose(build_trajectory(changed, sigma=3, cuts_after=[19], valid=valid)[1], smooth)


def test_rejected_pair_cannot_introduce_jump_in_identical_frames():
    positions = np.array([0.0, 3.0, -2.0, 4.0, 4.0, 8.0, 6.0, 4.0])
    pairs = np.repeat(np.eye(3)[None], len(positions) - 1, axis=0)
    pairs[:, 0, 2] = np.diff(positions)
    valid = np.ones(len(pairs), bool)
    valid[3] = False
    _, _, old = build_trajectory(pairs, sigma=2, valid=valid, rejected_pair_handling="split")
    paths, smooth, corrected = build_trajectory(pairs, sigma=2, valid=valid)
    assert abs(old[3, 0, 2] - old[4, 0, 2]) > 1
    np.testing.assert_array_equal(corrected[3], corrected[4])
    np.testing.assert_allclose(corrected @ smooth, paths, atol=1e-12)
    image = texture()
    first, support = warp_frame(image, corrected[3])
    second, other_support = warp_frame(image, corrected[4])
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(support, other_support)
    # The segment alignment changes neighbors as well as the two endpoints.
    assert not np.allclose(corrected[2], old[2])


@pytest.mark.parametrize("failed", [[0], [8], [3, 4, 5], list(range(9))])
def test_continuous_corrections_cover_endpoint_and_consecutive_failures(failed):
    pairs = np.repeat(np.eye(3)[None], 9, axis=0)
    pairs[:, 0, 2] = [2, -3, 1, 4, -2, 3, -1, 2, -4]
    pairs[:, 0, 1] = 0.001 * np.arange(9)
    valid = np.ones(9, bool)
    valid[failed] = False
    paths, smooth, corrections = build_trajectory(pairs, sigma=2, valid=valid)
    for index in failed:
        np.testing.assert_array_equal(corrections[index], corrections[index + 1])
    assert np.isfinite(corrections).all()
    assert (np.linalg.det(corrections[:, :2, :2]) > 0).all()
    np.testing.assert_allclose(corrections @ smooth, paths, atol=1e-12)
    np.testing.assert_allclose(
        build_trajectory(pairs, sigma=0, valid=valid)[2], np.repeat(np.eye(3)[None], 10, axis=0), atol=1e-12
    )
    if len(failed) == 9:
        np.testing.assert_allclose(corrections, np.repeat(np.eye(3)[None], 10, axis=0))


def test_correction_constraints_do_not_bridge_cuts_or_change_fully_valid_scenes():
    pairs = np.repeat(np.eye(3)[None], 12, axis=0)
    pairs[:, 0, 2] = np.random.default_rng(1).normal(size=12)
    valid = np.ones(12, bool)
    valid[[2, 5, 8]] = False
    original = build_trajectory(pairs, sigma=2, valid=valid, cuts_after=[5])[2]
    changed = pairs.copy()
    changed[6:, 0, 2] += 20
    later = build_trajectory(changed, sigma=2, valid=valid, cuts_after=[5])[2]
    np.testing.assert_array_equal(original[:6], later[:6])
    assert not np.allclose(original[5], original[6])  # actual scene cut is independent
    valid[:] = True
    old = build_trajectory(pairs, sigma=2, valid=valid, rejected_pair_handling="split")[2]
    new = build_trajectory(pairs, sigma=2, valid=valid)[2]
    np.testing.assert_array_equal(old, new)
    with pytest.raises(ValueError, match="rejected_pair_handling"):
        build_trajectory(pairs, rejected_pair_handling="unknown")


def test_segment_alignment_preserves_internal_stabilized_motion():
    rng = np.random.default_rng(13)
    pairs = np.repeat(np.eye(3)[None], 30, axis=0)
    pairs[:, :2, :2] += rng.normal(0, 0.002, (30, 2, 2))
    pairs[:, :2, 2] = rng.normal(0, 2, (30, 2))
    valid = np.ones(30, bool)
    valid[[5, 6, 14, 23]] = False
    old = build_trajectory(pairs, sigma=3, valid=valid, rejected_pair_handling="split")[2]
    new = build_trajectory(pairs, sigma=3, valid=valid)[2]
    for n in np.flatnonzero(valid):
        h = np.linalg.solve(old[n], new[n])
        np.testing.assert_allclose(np.linalg.solve(old[n + 1], new[n + 1]), h, atol=1e-12)
        old_pair = np.linalg.solve(old[n + 1], pairs[n] @ old[n])
        new_pair = np.linalg.solve(new[n + 1], pairs[n] @ new[n])
        np.testing.assert_allclose(new_pair, np.linalg.solve(h, old_pair @ h), atol=1e-12)
    # One common scene coordinate rebase centers the average backward warp.
    np.testing.assert_allclose(new.mean(axis=0), np.eye(3), atol=1e-12)


def test_locked_target_compensates_noncommuting_affines_without_temporal_filter(monkeypatch):
    import vunroll.stabilization.ncc_baseline.ncc as ncc

    def forbidden_filter(*args, **kwargs):
        raise AssertionError("locked target must not call temporal Gaussian filtering")

    monkeypatch.setattr(ncc, "gaussian_filter1d", forbidden_filter)
    pairs = np.array(
        [[[1.004, 0.002, 3], [0, 0.998, -2], [0, 0, 1]], [[0.999, 0, -1], [0.003, 1.002, 4], [0, 0, 1]]],
        float,
    )
    paths, targets, corrections = build_trajectory(pairs, sigma=5, target_mode="locked")
    np.testing.assert_allclose(targets, np.repeat(np.eye(3)[None], 3, axis=0), atol=1e-12)
    np.testing.assert_array_equal(corrections, paths)
    for n in range(2):
        np.testing.assert_allclose(
            np.linalg.solve(corrections[n + 1], pairs[n] @ corrections[n]), np.eye(3), atol=1e-12
        )
    # Locked sigma-zero means full compensation; smoothed sigma-zero is a no-op.
    np.testing.assert_array_equal(build_trajectory(pairs, sigma=0, target_mode="locked")[2], corrections)
    with pytest.raises(ValueError, match="target_mode"):
        build_trajectory(pairs, target_mode="invalid")


def test_locked_render_recovers_static_texture_from_translated_frames():
    image = texture()
    positions = np.array([0.0, 3.0, -2.0, 5.0])
    pairs = np.repeat(np.eye(3)[None], 3, axis=0)
    pairs[:, 0, 2] = np.diff(positions)
    paths, _, corrections = build_trajectory(pairs, target_mode="locked", sigma=0)
    for n in range(4):
        raw, _ = warp_frame(image, np.linalg.inv(paths[n]))
        output, _ = warp_frame(raw, corrections[n])
        np.testing.assert_allclose(output[12:-12, 12:-12], image[12:-12, 12:-12], atol=1e-6)


@pytest.mark.parametrize("failed", [[0], [3, 4, 5], [8], list(range(9))])
def test_locked_preserves_failure_continuity_and_locks_only_accepted_motion(failed):
    rng = np.random.default_rng(7)
    pairs = np.repeat(np.eye(3)[None], 9, axis=0)
    pairs[:, :2, :2] += rng.normal(0, 0.002, (9, 2, 2))
    pairs[:, :2, 2] = rng.normal(0, 2, (9, 2))
    valid = np.ones(9, bool)
    valid[failed] = False
    paths, targets, corrections = build_trajectory(pairs, sigma=0, valid=valid, target_mode="locked")
    for n in failed:
        np.testing.assert_array_equal(corrections[n], corrections[n + 1])
    for n in np.flatnonzero(valid):
        np.testing.assert_allclose(
            np.linalg.solve(corrections[n + 1], pairs[n] @ corrections[n]), np.eye(3), atol=1e-12
        )
        np.testing.assert_allclose(targets[n], targets[n + 1], atol=1e-12)
    np.testing.assert_allclose(corrections @ targets, paths, atol=1e-12)


def test_locked_target_keeps_scene_cuts_independent():
    pairs = np.repeat(np.eye(3)[None], 5, axis=0)
    pairs[:, 0, 2] = [2, -3, 100, 4, -1]
    a = build_trajectory(pairs, target_mode="locked", cuts_after=[2])[2]
    changed = pairs.copy()
    changed[2:, 0, 2] += 200
    b = build_trajectory(changed, target_mode="locked", cuts_after=[2])[2]
    np.testing.assert_array_equal(a[:3], b[:3])
    np.testing.assert_array_equal(a[[0, 3]], np.repeat(np.eye(3)[None], 2, axis=0))
