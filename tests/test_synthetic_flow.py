import numpy as np
from scipy.ndimage import gaussian_filter

from vunroll.flow import classical as C
from vunroll.synthetic.warps import WarpParams, make_pair, random_flow, warp


def _texture(shape=(160, 200), seed=0):
    rng = np.random.default_rng(seed)
    img = gaussian_filter(rng.random(shape), 2.0)
    img = (img - img.min()) / (img.max() - img.min())
    return img.astype(np.float32)


def test_warp_convention_integer_shift():
    I1 = _texture()
    flow = np.zeros((2, *I1.shape), np.float32)
    flow[0], flow[1] = 3, -2  # I0(y, x) = I1(y + 3, x - 2)
    I0 = warp(I1, flow, order=1)
    np.testing.assert_allclose(I0[10:-10, 10:-10], I1[13:-7, 8:-12], atol=1e-5)


def test_random_flow_is_reproducible_and_scaled():
    p = WarpParams(components=("smooth",), smooth_rms=2.0)
    a = random_flow((120, 150), p, np.random.default_rng(3))
    b = random_flow((120, 150), p, np.random.default_rng(3))
    np.testing.assert_array_equal(a, b)
    rms = np.sqrt((a**2).sum(0).mean())
    assert 1.5 < rms < 2.5


def test_farneback_recovers_translation_with_our_convention():
    frame = _texture((200, 240))
    p = WarpParams(
        components=("affine",),
        max_shift=2.5,
        max_rot_deg=0,
        max_scale=0,
        max_shear=0,
        gain_rms=0,
        offset_rms=0,
        noise_std=0,
    )
    I0, I1, gt, m = make_pair(frame, p, seed=5)
    est = C.farneback(I0, I1, C.FarnebackParams(winsize=15, levels=3))
    inner = np.zeros_like(m)
    inner[30:-30, 30:-30] = True
    assert C.epe(est, gt, m & inner)["epe_median"] < 0.3


def test_fb_consistency_accepts_exact_inverse():
    H, W = 50, 60
    fw = np.zeros((2, H, W), np.float32)
    fw[1] = 1.5
    bw = -fw
    ok, err = C.fb_consistency(fw, bw)
    assert ok[:, :-3].all()
    assert err.max() < 1e-6
    ok_bad, _ = C.fb_consistency(fw, fw)  # inconsistent pair
    assert not ok_bad[:, :-3].any()
