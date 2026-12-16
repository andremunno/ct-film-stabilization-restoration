import numpy as np
from scipy.ndimage import gaussian_filter

from vunroll.flow.masks import CharacterMaskParams, character_mask


def _scene(seed=0, H=400, W=520):
    rng = np.random.default_rng(seed)
    bg = 0.7 + 0.08 * gaussian_filter(rng.standard_normal((H, W)), 6)
    bg[:, 40:46] = 0.35  # vertical set lines: background texture for the NCC
    bg[:, 300:304] = 0.4
    bg[120:124, :] = 0.4
    return bg.astype(np.float32)


def _disc(H, W, cy, cx, r):
    yy, xx = np.mgrid[0:H, 0:W]
    return (yy - cy) ** 2 + (xx - cx) ** 2 < r**2


def test_moving_dark_blob_is_masked_static_one_is_not():
    I0, I1 = _scene(), _scene()
    H, W = I0.shape
    static = _disc(H, W, 300, 120, 45)
    I0[static] = I1[static] = 0.05  # character that does not move
    I0[_disc(H, W, 200, 330, 50)] = 0.05  # character that moves by 25 px
    I1[_disc(H, W, 200, 355, 50)] = 0.05
    m = character_mask(I0, I1, CharacterMaskParams(min_area=500, dilate=5))
    assert m[_disc(H, W, 200, 330, 30)].mean() > 0.9
    assert m[_disc(H, W, 300, 120, 30)].mean() < 0.05
