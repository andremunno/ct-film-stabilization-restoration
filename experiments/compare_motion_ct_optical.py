"""Background motion between consecutive frames: CT reconstruction vs optical scan.

For every consecutive pair, the background is cut into patches (characters and
other strongly changing content are skipped). Each patch is matched in the
next frame with normalised cross-correlation on Gaussian-smoothed frames (at
full resolution the CT background is reconstruction noise and does not match
between frames). Per pair we keep the median shift (rigid part) and the
spread between patches (median absolute deviation: non-rigid part, plus
measurement noise).

Shifts are reported in full-resolution CT-frame pixels for both sources, so
the two distributions are directly comparable. Patch sizes are matched in
physical units across the two sources.

CT frames are also matched to optical frames (template matching on smoothed
intensity, within a window around the linear index map), so that per-scene
comparisons can be made.

    python experiments/compare_motion_ct_optical.py \
        --ct data/frames/frames_half_uint16.npy --ct-downsample 2 \
        --gt data/reference/gt_perflock_picture.mp4 --out results/ct_vs_optical
"""

from __future__ import annotations

import argparse
import csv
import json
import os

import cv2
import imageio.v2 as iio
import numpy as np
from scipy.ndimage import gaussian_filter

from vunroll.flow.patch_ncc import patch_shifts

CT_FULL_WIDTH = 1593  # width of the full-resolution exported CT frames


def pair_stats(v, scale):
    if len(v) < 5:
        return {"n": len(v), "dy": np.nan, "dx": np.nan, "spread_dy": np.nan, "spread_dx": np.nan}
    d = v[:, :2] * scale
    m = np.median(d, 0)
    s = np.median(np.abs(d - m), 0)
    return {
        "n": len(v),
        "dy": float(m[0]),
        "dx": float(m[1]),
        "spread_dy": float(s[0]),
        "spread_dx": float(s[1]),
    }


def match_ct_to_gt(ct, gt, window=15, width=400):
    """Index of the best-matching optical frame for each CT frame."""

    def prep(f):
        h = int(round(f.shape[0] * width / f.shape[1]))
        g = cv2.resize(gaussian_filter(f, 2), (width, h), interpolation=cv2.INTER_AREA)
        return ((g - g.mean()) / (g.std() + 1e-6)).astype(np.float32)

    G = [prep(f) for f in gt]
    gh, gw = G[0].shape
    idx, score = [], []
    for i, f in enumerate(ct):
        o = cv2.resize(prep(f), (gw, gh))
        y0, x0 = int(0.1 * gh), int(0.1 * gw)
        tpl = o[y0:-y0, x0:-x0]
        c0 = int(round(i * (len(gt) - 1) / max(len(ct) - 1, 1)))
        best = (-1.0, c0)
        for j in range(max(0, c0 - window), min(len(gt), c0 + window + 1)):
            s = float(cv2.matchTemplate(G[j], tpl, cv2.TM_CCOEFF_NORMED).max())
            best = max(best, (s, j))
        score.append(best[0])
        idx.append(best[1])
    return np.array(idx), np.array(score)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ct", required=True, help="uint16 CT frame stack (N, H, W)")
    ap.add_argument(
        "--ct-downsample",
        type=float,
        default=1.0,
        help="downsampling factor of --ct relative to the full export",
    )
    ap.add_argument("--gt", required=True, help="optical scan video (picture area)")
    ap.add_argument("--patch", type=int, default=96, help="patch size in full CT px")
    ap.add_argument("--radius", type=int, default=24, help="search radius in full CT px")
    ap.add_argument("--sigma", type=float, default=4.0, help="smoothing in full CT px")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ct = np.load(args.ct, mmap_mode="r")
    gt = np.stack([f[..., 0].astype(np.float32) / 255 for f in iio.get_reader(args.gt)])
    s_ct = args.ct_downsample  # full CT px per input px
    s_gt = CT_FULL_WIDTH / gt.shape[2]
    print(f"CT {ct.shape} (×{s_ct:.2f} to full CT px), optical {gt.shape} (×{s_gt:.3f})", flush=True)

    def params(s):
        return dict(
            P=int(round(args.patch / s)),
            R=int(round(args.radius / s)),
            step=int(round(2 * args.patch / 3 / s)),
            sig=args.sigma / s,
        )

    rows = []
    for name, stack, s, conv in (
        ("ct", ct, s_ct, lambda f: f.astype(np.float32) / 65535),
        ("optical", gt, s_gt, lambda f: f),
    ):
        p = params(s)
        for n in range(len(stack) - 1):
            I0, I1 = conv(stack[n]), conv(stack[n + 1])
            dup = float(np.abs(I1 - I0).mean()) < 1e-3  # repeated frame (encoder/scan)
            st = pair_stats(patch_shifts(I0, I1, **p), s)
            rows.append({"source": name, "pair": n, "duplicate": dup, **st})
            if n % 25 == 0:
                print(f"  {name} pair {n}: {st}", flush=True)

    ct_f = np.stack([ct[i].astype(np.float32) / 65535 for i in range(len(ct))])
    idx, score = match_ct_to_gt(ct_f, gt)
    for r in rows:
        if r["source"] == "ct":
            r["gt_frame"] = int(idx[r["pair"]])
            r["match_score"] = float(score[r["pair"]])

    keys = sorted({k for r in rows for k in r})
    with open(os.path.join(args.out, "pairs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    summary = {}
    for name in ("ct", "optical"):
        sel = [r for r in rows if r["source"] == name and not r["duplicate"] and np.isfinite(r["dx"])]
        a = {k: np.array([r[k] for r in sel]) for k in ("dy", "dx", "spread_dy", "spread_dx", "n")}
        summary[name] = {
            "pairs_used": len(sel),
            "pairs_total": sum(r["source"] == name for r in rows),
            "duplicates": sum(r["source"] == name and r["duplicate"] for r in rows),
            "median_abs_dx": float(np.median(np.abs(a["dx"]))),
            "median_abs_dy": float(np.median(np.abs(a["dy"]))),
            "p90_abs_dx": float(np.percentile(np.abs(a["dx"]), 90)),
            "p90_abs_dy": float(np.percentile(np.abs(a["dy"]), 90)),
            "median_spread_dx": float(np.median(a["spread_dx"])),
            "median_spread_dy": float(np.median(a["spread_dy"])),
            "median_patches": float(np.median(a["n"])),
        }
    summary["ct_to_optical_match"] = {
        "median_score": float(np.median(score)),
        "first": int(idx[0]),
        "last": int(idx[-1]),
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
