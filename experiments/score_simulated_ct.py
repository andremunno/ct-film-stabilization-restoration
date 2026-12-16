"""Restored frames of the simulated roll against its clean version (needs only numpy and OpenCV).

    python score_simulated_ct.py <export folder of simulated_ct.py> NAME=<folder of restored PNGs> ...

The grey scale of a CT is arbitrary, so the clean film is first given that of the input (one curve for the whole shot,
the median input level at every clean level), and each result one gain and one offset. Three groups of pixels, the same for all results:
  damage   covered by added dirt or scratches (opacity > 0.3) and off by more than 25 levels in the input
  moving   clean film that changes by more than 10 levels from or to a neighbouring frame: the bird
  still    the rest
Reported: PSNR; damage (all, at least 7 px from moving pixels, on them) and moving pixels off by more than 25 levels (%); mean error on still pixels (levels).
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

EDGE, OFF = 20, 25


def read(folder):
    cut = np.s_[EDGE:-EDGE, EDGE:-EDGE]
    return np.stack([cv2.imread(str(p), 0)[cut] for p in sorted(Path(folder).glob("*.png"))]).astype(
        np.float32
    )


def same_tone(truth, x, use):
    """The clean film on the grey scale of x."""
    t, v = truth[use][::7], x[use][::7]
    level = np.arange(0, 256, 4)
    bins = [v[np.abs(t - a) <= 3] for a in level]
    good = [len(b) > 200 for b in bins]
    return np.interp(truth, level[good], [np.median(b) for b, g in zip(bins, good) if g]).astype(np.float32)


def fit(x, truth, use):
    """x with one gain and one offset, on the levels that are not clipped."""
    x, truth, use = x.astype(np.float64), truth.astype(np.float64), use & (truth > 20) & (truth < 235)
    gain, offset = np.polyfit(x[use][::7], truth[use][::7], 1)
    return np.clip(gain * x + offset, 0, 255)


def main():
    root = Path(sys.argv[1])
    truth, opacity = read(root / "truth"), read(root / "damage") / 255
    near = np.stack([cv2.dilate((o > 0.02).astype(np.uint8), np.ones((5, 5))) for o in opacity]) > 0
    smooth = np.stack([cv2.GaussianBlur(t, (0, 0), 1) for t in truth])
    step = np.abs(np.diff(smooth, axis=0)) > 10
    moving = np.zeros(truth.shape, bool)
    moving[:-1] |= step
    moving[1:] |= step
    runs = {"input": root / "frames/shot_000_119/frames"}
    runs.update(a.split("=", 1) for a in sys.argv[2:])
    truth = same_tone(truth, read(runs["input"]), ~near)
    reach = np.stack([cv2.dilate(m.astype(np.uint8), np.ones((15, 15))) for m in moving]) > 0
    damage, result = None, {}
    for name, folder in runs.items():
        e = np.abs(fit(read(folder), truth, ~near) - truth)
        if damage is None:
            damage = (opacity > 0.3) & (e > OFF)
            on_still, on_moving = damage & ~reach, damage & moving
            moving &= ~near
            still = ~near & ~moving
        result[name] = {
            "psnr": round(float(10 * np.log10(255**2 / (e**2).mean())), 2),
            "damage_left": round(100 * float((e[damage] > OFF).mean()), 1),
            "damage_left_still": round(100 * float((e[on_still] > OFF).mean()), 1),
            "damage_left_moving": round(100 * float((e[on_moving] > OFF).mean()), 1),
            "moving_wrong": round(100 * float((e[moving] > OFF).mean()), 2),
            "moving_error": round(float(e[moving].mean()), 2),
            "still_error": round(float(e[still].mean()), 2),
            "per_frame": {
                "damage": [float((x[m] > OFF).mean()) if m.any() else None for x, m in zip(e, damage)],
                "moving": [float((x[m] > OFF).mean()) if m.sum() > 500 else None for x, m in zip(e, moving)],
            },
        }
        print(name, {k: v for k, v in result[name].items() if k != "per_frame"}, flush=True)
    print("pixels (%)", {"damage": 100 * float(damage.mean()), "moving": 100 * float(moving.mean())})
    Path("score_simulated_ct.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
