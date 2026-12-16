"""No-reference metrics of a restored roll: residual defects, temporal change, flicker, sharpness.

Nothing here needs a clean version of the roll, so nothing measures fidelity (for that, against the
optical scan, see experiments/optical_reference.py). Defects and temporal change are measured only where
the picture stands still, judged on the *input*: there the true content of a frame is the mean of its two
neighbours, and what departs from it is damage (or a drawing that lasts one frame: it counts as a defect).

Frames are grey, 0-255, at half resolution. Only the picture is measured (PICTURE): the black film edge
around it belongs to the strip, and differences between networks there say nothing about the drawing.
Per shot (lists of values):
  defects_left   % of still pixels (|I[k-1] - I[k+1]| < 10 in the input and in the output) where
                 the output frame departs from the mean of its neighbours by more than 25
  static_change  mean |O[k] - O[k+1]| on the pixels that are still in the input
  flicker        |mean(O[k]) - mean(O[k+1])|
  sharpness      variance of the Laplacian; rules out a model that scores well by blurring
                 (it also rises with leftover grain, so higher is not always better)
  level          mean grey level
These five look at still pixels or whole frames, so they miss what happens to moving characters:
  moving_ink     number of pixels of drawn ink that moves: black in the input (< 50 after a 5 x 5
                 median, which excludes specks) and bright (> 120) in an adjacent frame. Pixels whose
                 exposure is off by more than 25 % (``exposure``) are left out: some frames of the film
                 are darker, and there a network that corrects the flicker brightens still objects
  ink_faded      number of them that the network brightens by more than 50 levels
The first two and the last two need both neighbours in the shot: 222 values on the 228-frame, 3-shot Mickey roll.
"""

import cv2
import numpy as np

STILL = 10.0  # grey levels; the grain of the roll is about 6.5
DEFECT = 25.0
PICTURE = np.s_[30:-30, 40:-57]  # rows, columns; the film edge is wider on the right
INK, NO_INK, FADED = 50.0, 120.0, 50.0
FLICKER = 1.25  # exposure change
INK_BORDER, INK_SIDE = 20, 60  # top/bottom and side margins; the film edge is black and not drawn
METRICS = ("defects_left", "static_change", "flicker", "sharpness", "level")


def exposure(inputs, cell=8, window=13):
    """Local exposure of every frame of a shot relative to the shot's median picture, (n, h, w).

    Ratio to the temporal median, on a grid of ``cell`` px, then the median over ``window`` cells:
    moving characters are a minority there, so what remains is a change of light.
    """
    n, h, w = inputs.shape
    small = lambda x: cv2.resize(x, (w // cell, h // cell), interpolation=cv2.INTER_AREA)
    frames = np.stack([cv2.medianBlur(x, 5) for x in inputs])
    plate, result = small(np.median(frames, axis=0)), np.empty((n, h, w), np.float32)
    for k in range(n):
        ratio = np.where(plate > 60, (small(frames[k]) + 1) / (plate + 1), np.nan)
        padded = np.pad(ratio, window // 2, constant_values=np.nan)
        views = np.lib.stride_tricks.sliding_window_view(padded, (window, window)).reshape(*ratio.shape, -1)
        known = np.isfinite(views).any(-1)
        local = np.ones(ratio.shape, np.float32)
        local[known] = np.nanmedian(views[known], axis=-1)
        result[k] = cv2.resize(local, (w, h))
    return result


def faded_ink(before, frame, after, output, light):
    """(moving ink pixels, how many of them the output turns grey) of one frame; ``light``: exposure."""
    before, frame, after, output = (cv2.medianBlur(x, 5) for x in (before, frame, after, output))
    inner = np.zeros(frame.shape, bool)
    inner[INK_BORDER:-INK_BORDER, INK_SIDE:-INK_SIDE] = True
    moving = inner & (frame < INK) & ((before > NO_INK) | (after > NO_INK))
    moving &= np.abs(np.log(light)) < np.log(FLICKER)
    return int(moving.sum()), int((moving & (output - frame > FADED)).sum())


def shot_metrics(inputs, outputs):
    """Per-frame metrics of one shot; ``inputs`` and ``outputs`` are float32 stacks (n, h, w)."""
    inner = np.zeros(inputs[0].shape, bool)
    inner[PICTURE] = True
    result = {m: [] for m in (*METRICS, "moving_ink", "ink_faded")}
    light = exposure(inputs)
    for k in range(len(outputs)):
        out = outputs[k]
        result["sharpness"].append(float(cv2.Laplacian(out[PICTURE], cv2.CV_32F).var()))
        result["level"].append(float(out[PICTURE].mean()))
        if 0 < k < len(outputs) - 1:
            before, after = outputs[k - 1], outputs[k + 1]
            still = inner & (np.abs(inputs[k - 1] - inputs[k + 1]) < STILL)
            known = still & (np.abs(before - after) < STILL)  # the clean value is known here
            defect = known & (np.abs(out - (before + after) / 2) > DEFECT)
            result["defects_left"].append(100 * float(defect.sum()) / max(int(known.sum()), 1))
            result["static_change"].append(
                float(np.abs(out - after)[still].mean()) if still.any() else np.nan
            )
            ink, count = faded_ink(inputs[k - 1], inputs[k], inputs[k + 1], out, light[k])
            result["moving_ink"].append(ink)
            result["ink_faded"].append(count)
    result["flicker"] = [abs(a - b) for a, b in zip(result["level"], result["level"][1:])]
    return result
