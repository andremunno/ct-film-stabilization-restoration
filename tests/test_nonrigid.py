import numpy as np

from vunroll.stabilization.fields import fit_field, sample


def test_local_field_recovers_smooth_nonaffine_motion():
    h, w = 320, 400
    y, x = np.mgrid[40 : h - 40 : 24, 40 : w - 40 : 24]
    dy = 2 * np.sin(y / 110)
    dx = np.cos(x / 100)
    rows = np.column_stack([dy.ravel(), dx.ravel(), y.ravel(), x.ravel()])
    field, ok = fit_field(rows, (h, w), bandwidth=30)
    assert ok
    errors = np.linalg.norm(field[:, y, x] - np.stack([dy, dx]), axis=0)
    assert np.median(errors) < 0.25


def test_empty_and_large_displacements_fail_safely():
    field, ok = fit_field(np.empty((0, 4)), (100, 120))
    assert not ok and not field.any()
    rows = np.tile([100, 0, 50, 60], (20, 1))
    field, ok = fit_field(rows, (100, 120))
    assert not ok and not field.any()


def test_local_sampling_sign_and_validity():
    a = np.arange(100 * 120, dtype=np.float32).reshape(100, 120)
    f = np.zeros((2, 100, 120), np.float32)
    f[0] = 3
    f[1] = -2
    b, valid = sample(a, f)
    np.testing.assert_array_equal(b[:-3, 2:], a[3:, :-2])
    assert not valid[-3:].any() and not valid[:, :2].any()


def test_image_based_patch_refinement_reduces_known_nonrigid_error():
    from scipy.ndimage import gaussian_filter

    from vunroll.stabilization.ncc_baseline.nonrigid import estimate_local

    rng = np.random.default_rng(23)
    moving = gaussian_filter(rng.random((384, 480)), 2)
    moving = ((moving - moving.min()) / np.ptp(moving)).astype(np.float32)
    yy, xx = np.indices(moving.shape)
    truth = np.stack([1.5 * np.sin(yy / 110), 1.2 * np.cos(xx / 130)]).astype(np.float32)
    reference, valid = sample(moving, truth)
    cfg = dict(
        patch_size=48,
        search_radius=10,
        step=24,
        image_sigma=1,
        peak=0.8,
        bandwidth=35,
        max_shift=8,
        min_patches=10,
    )
    field, ok, count = estimate_local(reference, moving, ~valid, cfg)
    assert ok and count >= 10
    refined, _ = sample(moving, field)
    interior = np.zeros_like(valid)
    interior[80:-80, 80:-80] = True
    assert np.mean(abs(refined - reference)[interior]) < 0.5 * np.mean(abs(moving - reference)[interior])
    assert np.median(np.linalg.norm(field - truth, axis=0)[interior]) < 0.4


def recovery_config():
    import json
    from pathlib import Path

    return json.loads(
        (Path(__file__).parents[1] / "configs/ncc_baseline/recovery.json").read_text(encoding="utf-8-sig")
    )


def test_recovery_measures_large_shift_after_existing_correction():
    from scipy.ndimage import gaussian_filter

    from vunroll.stabilization.ncc_baseline.nonrigid import recover_rejected

    rng = np.random.default_rng(42)
    moving = gaussian_filter(rng.random((512, 640)), 3)
    moving = ((moving - moving.min()) / np.ptp(moving)).astype(np.float32)
    previous = np.zeros((2, 512, 640), np.float32)
    previous[0] = 2
    previous[1] = -1
    truth = previous.copy()
    truth[0] += 12
    truth[1] += 4
    reference, valid = sample(moving, truth)
    field, ok, count = recover_rejected(reference, moving, ~valid, previous, recovery_config())
    assert ok and count >= 12
    interior = np.s_[120:-120, 120:-120]
    assert np.median(np.linalg.norm(field - truth, axis=0)[interior]) < 0.5
    corrected, _ = sample(moving, field)
    carried, _ = sample(moving, previous)
    assert np.mean(abs(corrected - reference)[interior]) < 0.2 * np.mean(abs(carried - reference)[interior])


def test_recovery_preserves_previous_on_blank_or_masked_data():
    from vunroll.stabilization.ncc_baseline.nonrigid import recover_rejected

    blank = np.zeros((256, 320), np.float32)
    previous = np.full((2, 256, 320), 2, np.float32)
    for excluded in (np.zeros_like(blank, bool), np.ones_like(blank, bool)):
        field, ok, count = recover_rejected(blank, blank, excluded, previous, recovery_config())
        assert not ok and count == 0
        np.testing.assert_array_equal(field, previous)
        assert not np.shares_memory(field, previous)


def test_recovery_composes_maps_and_rejects_excessive_total(monkeypatch):
    import vunroll.stabilization.ncc_baseline.nonrigid as nr

    shape = (512, 640)
    yy, xx = np.indices(shape, dtype=np.float32)
    previous = np.stack([0.01 * yy, 0.02 * xx])
    y, x = np.mgrid[100:420:64, 100:550:64]
    rows = np.column_stack([np.full(y.size, 4.0), np.full(y.size, 3.0), y.ravel(), x.ravel()])
    monkeypatch.setattr(nr, "patch_shifts", lambda *args, **kwargs: rows)
    blank = np.zeros(shape, np.float32)
    mask = np.zeros(shape, bool)
    field, ok, _ = nr.recover_rejected(blank, blank, mask, previous, recovery_config())
    assert ok
    np.testing.assert_allclose(field[0, 150:350, 150:450], 4 + 0.01 * (yy[150:350, 150:450] + 4), atol=1e-5)
    np.testing.assert_allclose(field[1, 150:350, 150:450], 3 + 0.02 * (xx[150:350, 150:450] + 3), atol=1e-5)
    field, ok, _ = nr.recover_rejected(
        blank, blank, mask, previous, {**recovery_config(), "max_total_shift": 5}
    )
    assert not ok
    np.testing.assert_array_equal(field, previous)


def test_recovery_rejects_spatially_concentrated_matches(monkeypatch):
    import vunroll.stabilization.ncc_baseline.nonrigid as nr

    y, x = np.mgrid[100:130:5, 100:130:5]
    rows = np.column_stack([np.full(y.size, 4.0), np.full(y.size, 3.0), y.ravel(), x.ravel()])
    monkeypatch.setattr(nr, "patch_shifts", lambda *args, **kwargs: rows)
    blank = np.zeros((512, 640), np.float32)
    previous = np.zeros((2, 512, 640), np.float32)
    field, ok, count = nr.recover_rejected(
        blank, blank, np.zeros_like(blank, bool), previous, recovery_config()
    )
    assert count >= 12 and not ok
    np.testing.assert_array_equal(field, previous)


def test_recovery_excludes_masked_matches_and_isolated_outliers(monkeypatch):
    import vunroll.stabilization.ncc_baseline.nonrigid as nr

    y, x = np.mgrid[100:420:64, 100:550:64]
    rows = np.column_stack([np.full(y.size, 4.0), np.full(y.size, 3.0), y.ravel(), x.ravel()])
    rows[10, :2] = [-15, 0]
    monkeypatch.setattr(nr, "patch_shifts", lambda *args, **kwargs: rows)
    blank = np.zeros((512, 640), np.float32)
    previous = np.zeros((2, 512, 640), np.float32)
    field, ok, count = nr.recover_rejected(
        blank, blank, np.zeros_like(blank, bool), previous, recovery_config()
    )
    assert ok and count == len(rows) - 1
    np.testing.assert_allclose(field[0], 4, atol=1e-5)
    np.testing.assert_allclose(field[1], 3, atol=1e-5)
    field, ok, count = nr.recover_rejected(
        blank, blank, np.ones_like(blank, bool), previous, recovery_config()
    )
    assert not ok and count == 0
    np.testing.assert_array_equal(field, previous)


def test_recovery_rejects_fold_in_composed_map(monkeypatch):
    import vunroll.stabilization.ncc_baseline.nonrigid as nr

    y, x = np.mgrid[100:420:64, 100:550:64]
    rows = np.column_stack([np.full(y.size, 4.0), np.full(y.size, 3.0), y.ravel(), x.ravel()])
    monkeypatch.setattr(nr, "patch_shifts", lambda *args, **kwargs: rows)
    blank = np.zeros((512, 640), np.float32)
    yy, _ = np.indices(blank.shape, dtype=np.float32)
    previous = np.stack([5 * np.sin(yy / 2), np.zeros_like(yy)])
    field, ok, count = nr.recover_rejected(
        blank, blank, np.zeros_like(blank, bool), previous, recovery_config()
    )
    assert count >= 12 and not ok
    np.testing.assert_array_equal(field, previous)
