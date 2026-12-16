import numpy as np

from vunroll.restoration.metrics import PICTURE, shot_metrics


def clip(n=5, level=120.0):
    rng = np.random.default_rng(0)
    return np.repeat((level + rng.uniform(-2, 2, (1, 120, 160))).astype(np.float32), n, 0)


def test_clean_still_clip_has_no_defects_and_no_change():
    x = clip()
    m = shot_metrics(x, x)
    assert len(m["defects_left"]) == 3 and len(m["flicker"]) == 4 and len(m["level"]) == 5
    assert max(m["defects_left"]) == max(m["static_change"]) == max(m["flicker"]) == 0


def test_one_frame_speck_is_counted_and_its_removal_is_rewarded():
    damaged = clip()
    damaged[2, 50:60, 70:80] -= 80
    before, after = shot_metrics(damaged, damaged), shot_metrics(damaged, clip())
    inner = damaged[0][PICTURE].size
    assert np.isclose(before["defects_left"][1], 100 * 100 / inner)
    assert after["defects_left"] == [0, 0, 0]


def test_marks_that_persist_or_lie_on_the_border_are_not_defects():
    x = clip()
    x[:, 50:60, 70:80] -= 80  # persistent
    x[2, 2:10, 2:10] -= 80  # on the film edge, outside the picture
    x[2, 50:60, 110:120] -= 80  # the same, on the wider right side
    assert max(shot_metrics(x, x)["defects_left"]) == 0


def test_flicker_is_the_change_of_mean_level():
    x = clip()
    x[3] += 4
    assert np.allclose(shot_metrics(x, x)["flicker"], [0, 0, 4, 4], atol=1e-3)


def test_faded_moving_black_is_counted_and_still_black_is_not():
    x = clip(3, level=160.0)
    x[:, 30:50, 70:90] = 20  # still character
    for k in range(3):
        x[k, 70:90, 70 + 5 * k : 80 + 5 * k] = 20  # moving one
    faded = x.copy()
    faded[1, 70:90, 75:85] = 110
    assert shot_metrics(x, x)["black_faded"] == [0]
    m = shot_metrics(x, faded)
    assert m["moving_black"][0] > 100 and m["black_faded"][0] > 0.8 * m["moving_black"][0]
    faded = x.copy()
    faded[1, 30:50, 70:90] = 110
    assert shot_metrics(x, faded)["black_faded"] == [0]


def test_flicker_correction_is_not_faded_black():
    x = clip(5, level=160.0)
    x[:, 30:60, 70:100] = 60  # still dark object
    clean = x.copy()
    x[2] *= 0.6  # a darker frame: the object drops below 50 and its edges move across the threshold
    x[1:4:2, 30:60, 100:110] = 160
    x[2, 30:60, 100:110] = 40
    clean[2, 30:60, 100:110] = 160
    assert shot_metrics(x, clean)["moving_black"][1] == 0
