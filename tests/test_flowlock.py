import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from vunroll.stabilization import flowlock as fl
from vunroll.stabilization.fields import compose_affine_field, sample
from vunroll.stabilization.flow_audit import coverage, flow_residual

H, W = 120, 160


def affine(angle=0.0, ty=0.0, tx=0.0, scale=1.0):
    a = np.radians(angle)
    m = np.eye(3)
    m[:2, :2] = scale * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    m[:2, 2] = ty, tx
    return m


def smooth_field(seed, amplitude=2.0):
    rng = np.random.default_rng(seed)
    f = np.stack([gaussian_filter(rng.normal(size=(H, W)), 15) for _ in range(2)])
    return (amplitude * f / np.abs(f).max()).astype(np.float32)


def grid(step=1, margin=0):
    yy, xx = np.mgrid[margin : H - margin : step, margin : W - margin : step]
    return np.stack([yy.ravel(), xx.ravel()]).astype(float)


def test_backward_map_matches_stabilization_composition():
    A, F = affine(0.8, 3, -2), smooth_field(1)
    p = grid()
    assert np.abs(fl.BackwardMap(A, F)(p) - (p + compose_affine_field(A, F).reshape(2, -1))).max() < 1e-3


def test_backward_map_inverse_round_trip():
    m = fl.BackwardMap(affine(-1.2, 4, 1, 1.01), smooth_field(2))
    p = grid(7, margin=10)
    q, ok = m.inverse(m(p))
    assert ok.mean() > 0.99 and np.abs(q - p)[:, ok].max() < 1e-2


def test_residual_is_raw_flow_without_stage_and_zero_for_exact_lock():
    p, t = grid(11), np.array([[3.0], [-2.0]])
    f = np.repeat(t, p.shape[1], axis=1)
    d, ok = flow_residual(p, f, fl.BackwardMap(), fl.BackwardMap(), (H, W))
    assert np.allclose(d[:, ok], t)
    d, ok = flow_residual(p, f, fl.BackwardMap(), fl.BackwardMap(affine(ty=3, tx=-2)), (H, W))
    assert ok.mean() > 0.8 and np.abs(d[:, ok]).max() < 1e-9


def test_residual_predicts_motion_in_rendered_images():
    """Sign convention end to end: out_n(p) ~ out_{n+1}(p + d)."""
    texture = gaussian_filter(np.random.default_rng(0).normal(size=(H, W)), 2.0)
    t = np.array([3.0, -2.0])
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    raw1 = map_coordinates(texture, [yy - t[0], xx - t[1]], order=3, mode="reflect")  # raw0(r) = raw1(r + t)
    m0, m1 = fl.BackwardMap(affine(0.6, 1, 0.5)), fl.BackwardMap(affine(-0.4, 2, -1), smooth_field(3, 1.5))
    out0, _ = sample(texture, compose_affine_field(m0.A, np.zeros((2, H, W), np.float32)), order=3)
    out1, _ = sample(raw1, compose_affine_field(m1.A, m1.F), order=3)
    pts = grid(3, margin=20)
    d, ok = flow_residual(pts, np.repeat(t[:, None], pts.shape[1], 1), m0, m1, (H, W))
    p = m0.inverse(pts)[0][:, ok]
    a = map_coordinates(out0, p, order=3)
    error = np.abs(a - map_coordinates(out1, p + d[:, ok], order=3)).mean()
    assert ok.mean() > 0.9 and error < 0.02 * np.abs(a - map_coordinates(out1, p, order=3)).mean()


def test_pair_affine_recovers_a_known_affine_despite_outliers():
    rng = np.random.default_rng(1)
    M = affine(0.7, 2.5, -1.5, 1.004)
    p = rng.uniform([0, 0], [1000, 1500], size=(3000, 2)).T
    flow = fl.apply_affine(M, p) - p
    flow[:, :600] += rng.uniform(-20, 20, size=(2, 600))  # moving characters
    est, ok = fl.pair_affine(p, flow, dict(min_inliers=500, ransac_px=1.5, max_det_dev=0.05, max_rot_deg=3))
    assert ok and np.abs(fl.apply_affine(est, p) - fl.apply_affine(M, p)).max() < 0.01  # px
    assert not fl.pair_affine(
        p[:, :100], flow[:, :100], dict(min_inliers=500, ransac_px=1.5, max_det_dev=0.05, max_rot_deg=3)
    )[1]


def test_shot_reference_spreads_border_loss():
    paths = np.stack([affine(ty=t) for t in (-40, 0, 40, 80)])
    H_ref = fl.shot_reference(paths, (H, W))
    assert np.isclose(H_ref[0, 2], -20, atol=1e-6)  # centred on the mean shift
    worst = lambda R: max(
        np.abs(fl.apply_affine(P @ R, fl.frame_boundary((H, W))) - fl.frame_boundary((H, W))).max()
        for P in paths
    )
    assert worst(H_ref) < worst(np.eye(3))


def test_cuts_need_both_signals():
    rows = [
        dict(reliable_fraction=r, gradient_corr=c)
        for r, c in [(0.5, 0.8), (0.001, 0.2), (0.03, 0.3), (0.001, 0.7), (0.4, 0.7)]
    ]
    assert fl.find_cuts(rows, dict(max_reliable_fraction=0.02, max_gradient_correlation=0.35)) == [1]
    assert fl.shots(6, [1, 3]) == [(0, 2), (2, 4), (4, 6)]


def test_update_field_follows_a_uniform_flow():
    p, _ = fl.half_grid((H // 2, W // 2), 1)
    t = np.array([[1.5], [-2.0]])
    cfg = dict(max_shift=24, consensus_px=6, min_points=200, min_span=0.2, bandwidth=30, max_total_shift=64)
    field, ok, _ = fl.update_field(
        np.zeros((2, H, W), np.float32), np.eye(3), np.eye(3), p, np.repeat(t, p.shape[1], 1), cfg
    )
    assert ok and np.allclose(np.median(field.reshape(2, -1), axis=1), t.ravel(), atol=1e-3)


def test_padding_and_render():
    maps = fl.Maps(np.stack([affine(ty=10, tx=-5)] * 2), None, (H, W))
    assert fl.required_padding(maps, 2, safety_px=30, round_to=10) == (40, 40)
    padded = np.pad(np.arange(H * W, dtype=np.float32).reshape(H, W), 40)
    image, valid = fl.render(padded, maps.coords(0), pad=(40, 40))
    assert valid.all() and image[0, 10] == padded[40 + 10, 40 + 5]


def test_coverage():
    chars = np.zeros((40, 40), bool)
    chars[:10] = True
    reliable = np.zeros((40, 40), bool)
    reliable[20:] = True
    unc = np.full((40, 40), 0.5, np.float32)
    c = coverage(chars, reliable, unc, unc, np.ones((2, 40, 40), np.float32), blocks=(4, 4))
    assert abs(c["reliable_fraction_of_background"] - 20 / 30) < 1e-9 and c["blocks_covered"] == 8
