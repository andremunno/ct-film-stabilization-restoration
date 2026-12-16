import itertools

import numpy as np
import pytest

from vunroll.flow.pipeline import half
from vunroll.restoration.fixed_reds import augment, upsample

torch = pytest.importorskip("torch")
F = torch.nn.functional

from vunroll.restoration.fixed_reds import FixedREDS  # noqa: E402


def texture(h, w, seed=0):
    from scipy.ndimage import gaussian_filter

    t = gaussian_filter(np.random.default_rng(seed).random((h, w)), 4)
    return ((t - t.min()) / (t.max() - t.min()) * 255).astype(np.float32)


def flow_warp(x, flow):
    """MambaOFR/BasicSR flow_warp: x (n, c, h, w) sampled at p + flow(p), flow (n, 2, h, w) (dx, dy)."""
    n, _, h, w = x.shape
    gy, gx = torch.meshgrid(torch.arange(h, dtype=x.dtype), torch.arange(w, dtype=x.dtype), indexing="ij")
    vx, vy = gx + flow[:, 0], gy + flow[:, 1]
    grid = torch.stack([2 * vx / (w - 1) - 1, 2 * vy / (h - 1) - 1], dim=-1)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=True)


def shifted_clip(t, d, size=64, seed=0):
    """Frames where the content at p in frame j is at p + d in frame j+1 (d = (dy, dx))."""
    big = texture(size + 40, size + 40, seed)
    return np.stack(
        [big[20 - j * d[0] : 20 - j * d[0] + size, 20 - j * d[1] : 20 - j * d[1] + size] for j in range(t)]
    )


@pytest.mark.parametrize("hflip,vflip,rot90", list(itertools.product([False, True], repeat=3)))
def test_augmented_flow_still_aligns_the_augmented_frames(hflip, vflip, rot90):
    d = (1, 3)  # non-symmetric, so a missed sign or swap shows
    I0, I1 = shifted_clip(2, d)
    fw = np.zeros((64, 64, 2), np.float32)
    fw[..., 0], fw[..., 1] = d[1], d[0]  # (dx, dy): frame 0 -> 1 on the grid of 0
    (a0, a1), (f,) = augment([I0, I1], [fw], hflip, vflip, rot90)
    warped = flow_warp(torch.from_numpy(a1)[None, None], torch.from_numpy(f).permute(2, 0, 1)[None])[
        0, 0
    ].numpy()
    inner = (slice(8, -8), slice(8, -8))
    assert np.abs(warped[inner] - a0[inner]).mean() < 0.5
    assert np.abs(a1[inner] - a0[inner]).mean() > 3  # the flow matters


def test_half_and_upsample_keep_values_and_reorder_channels():
    f = np.stack([np.full((8, 10), 2.0), np.full((8, 10), -3.0)])  # (dy, dx)
    assert half(f).shape == (2, 4, 5)
    up = upsample(half(f), (8, 10))
    assert up.shape == (8, 10, 2) and np.allclose(up[..., 0], -3) and np.allclose(up[..., 1], 2)


def make_sample(path, t=5, d=(1, 2)):
    lq = shifted_clip(t, d).astype(np.uint8)
    fw = np.zeros((t - 1, 2, 32, 32), np.float16)
    fw[:, 0], fw[:, 1] = d
    np.savez(path, lq=lq, gt=lq, fw=fw, bw=-fw, clip="000", frames=np.arange(t), crop=np.zeros(2, int))


def test_dataset_returns_mambaofr_layout(tmp_path):
    make_sample(tmp_path / "sample_000000.npz")
    cfg = dict(dataroot_fixed=str(tmp_path), use_flip=False, use_rot=False, normalizing=True)
    raft = FixedREDS(dict(cfg, flow="raft"))[0]
    assert set(raft) == {"lq", "gt", "key"} and raft["lq"].shape == (5, 3, 64, 64)
    assert raft["lq"].min() >= -1 and raft["lq"].max() <= 1
    out = FixedREDS(dict(cfg, flow="tvl1"))[0]
    assert out["fflow"].shape == out["bflow"].shape == (4, 2, 64, 64)
    # backward_flow[j] = frame j -> j+1 = our fw, channels (dx, dy); forward_flow = our bw
    assert out["bflow"][0, :, 5, 5].tolist() == [2.0, 1.0]
    assert out["fflow"][0, :, 5, 5].tolist() == [-2.0, -1.0]


def test_dataset_flows_align_frames_under_random_augmentation(tmp_path):
    make_sample(tmp_path / "sample_000000.npz")
    ds = FixedREDS(dict(dataroot_fixed=str(tmp_path), use_flip=True, use_rot=True, flow="tvl1"))
    inner = (slice(None), slice(None), slice(8, -8), slice(8, -8))
    for seed in range(12):
        np.random.seed(seed)
        __import__("random").seed(seed)
        s = ds[0]
        lq = s["lq"][:, :1]
        # MambaOFR: backward_flow[j] warps frame j+1 onto j; forward_flow[j] warps frame j onto j+1
        err_b = (flow_warp(lq[1:], s["bflow"]) - lq[:-1])[inner].abs().mean()
        err_f = (flow_warp(lq[:-1], s["fflow"]) - lq[1:])[inner].abs().mean()
        assert err_b < 0.01 and err_f < 0.01, (seed, err_b, err_f)


# ---- decoys -------------------------------------------------------------------------------------


def _vp_code():
    try:
        import VP_code.data.Data_Degradation.util  # noqa: F401
    except Exception:
        pytest.skip("MambaOFR (VP_code) not on PYTHONPATH")
    import albumentations

    if int(albumentations.__version__.split(".")[0]) >= 2:
        pytest.skip("albumentations 2 ignores random.seed; MambaOFR needs 1.4.14 (kuma/setup_env.sh)")


def test_scene_maps_follow_a_translation():
    from vunroll.restoration.decoys import scene_maps

    big = texture(140, 140)
    frames = [big[20 + 2 * k : 84 + 2 * k, 20 + 3 * k : 84 + 3 * k].astype(np.uint8) for k in range(4)]
    exact = lambda a, b: np.stack(  # noqa: E731
        [np.full(a.shape, 2.0), np.full(a.shape, 3.0)]
    )  # j -> j-1: (+2, +3)
    maps = scene_maps(frames, exact)
    gy, gx = np.mgrid[0:64, 0:64]
    inner = (slice(0, 40), slice(0, 40))  # away from the right/bottom edge, where the source leaves the frame
    assert np.allclose((maps[3][..., 0] - gx)[inner], 9) and np.allclose((maps[3][..., 1] - gy)[inner], 6)


def test_rng_scope_restores_the_global_generators():
    from vunroll.restoration.decoys import rng_scope

    random_mod = __import__("random")
    random_mod.seed(1)
    np.random.seed(1)
    expected = (random_mod.random(), np.random.rand())
    random_mod.seed(1)
    np.random.seed(1)
    with rng_scope(99):
        random_mod.random(), np.random.rand()
    assert (random_mod.random(), np.random.rand()) == expected


def test_degrade_clip_without_decoy_is_upstream(tmp_path):
    _vp_code()
    import random as rnd

    import cv2
    from VP_code.data.Data_Degradation.util import degradation_video_list_4

    from vunroll.restoration.decoys import degrade_clip

    d = tmp_path / "noise" / "002"
    d.mkdir(parents=True)
    t = np.full((1200, 1200), 252, np.uint8)  # upstream crops templates at random sizes
    cv2.circle(t, (600, 600), 60, 60, -1)
    cv2.imwrite(str(d / "0000.png"), t)
    crops = [np.dstack([texture(64, 64, s) / 255.0] * 3).astype(np.float32) for s in range(3)]
    out = []
    for fn in (degradation_video_list_4, degrade_clip):
        rnd.seed(3)
        np.random.seed(3)
        out.append(fn([c.copy() for c in crops], texture_url=str(tmp_path / "noise")))
    assert all(np.array_equal(a, b) for a, b in zip(out[0][0], out[1][0]))
    assert all(np.array_equal(a, b) for a, b in zip(out[0][1], out[1][1]))
