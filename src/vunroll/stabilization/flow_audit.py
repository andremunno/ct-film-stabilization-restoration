"""Flow-based checks of stabilization results, independent of patch NCC.

``flow_residual``: the raw-frame TV-L1 flow says where a background point of
frame n is in frame n+1. Following both positions through a stage's backward
maps gives the motion left in the stabilized movie, on the same physical
points for every stage.

``coverage``: how much of the background the flow considers reliable, and how
well spread it is (does the flow have support where NCC failed?).
"""

import numpy as np

from vunroll.stabilization.flowlock import inside


def flow_residual(raw_points, flow, map_n, map_n1, out_shape):
    """Residual displacement (2, N) of raw points of frame n in the output, plus a validity mask.

    With out_k(p) = raw_k(B_k(p)) and raw_n(r) ~ raw_{n+1}(r + f(r)):
    d = B_{n+1}^{-1}(r + f) - B_n^{-1}(r).
    """
    p, ok0 = map_n.inverse(raw_points)
    p1, ok1 = map_n1.inverse(raw_points + flow)
    return p1 - p, ok0 & ok1 & inside(p, out_shape) & inside(p1, out_shape)


def coverage(characters, reliable, unc_dy, unc_dx, flow, blocks=(8, 8), block_min=0.2):
    """Reliability and spatial spread of the flow on the background of one pair."""
    background = ~characters
    good = reliable & background
    unc = np.maximum(unc_dy, unc_dx)
    h, w = good.shape
    covered = sum(
        good[
            a * h // blocks[0] : (a + 1) * h // blocks[0], b * w // blocks[1] : (b + 1) * w // blocks[1]
        ].mean()
        >= block_min
        for a in range(blocks[0])
        for b in range(blocks[1])
    )
    out = {
        "reliable_fraction_of_background": float(good.sum() / max(background.sum(), 1)),
        "blocks_covered": int(covered),
        "blocks_total": blocks[0] * blocks[1],
        "span_y_fraction": 0.0,
        "span_x_fraction": 0.0,
        "median_raw_motion_reliable_px": None,
        "median_predicted_error_reliable_px": None,
    }
    ys, xs = np.nonzero(good)
    if len(ys) >= 20:
        out.update(
            span_y_fraction=float(np.ptp(np.percentile(ys, [5, 95])) / h),
            span_x_fraction=float(np.ptp(np.percentile(xs, [5, 95])) / w),
            median_raw_motion_reliable_px=float(np.median(np.hypot(flow[0][good], flow[1][good]))),
            median_predicted_error_reliable_px=float(np.median(unc[good])),
        )
    return out
