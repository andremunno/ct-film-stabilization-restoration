"""Tune and compare classical flow methods on synthetic pairs from real frames.

For each real frame and seed, a pair with a known field is drawn
(``vunroll.synthetic.warps``) and every method configuration is scored with
the end-point error (EPE) on the valid pixels. Results go to a CSV, one row
per (method, config, frame, seed), plus a summary per configuration.

    python experiments/bench_synthetic.py --frames data/sample/sample_frames_100_111.npy \
        --out results/bench_synthetic

The optical scan is never used here: this is how λ and the other parameters
are chosen without touching the test set.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import time

import numpy as np

from vunroll.flow import classical as C
from vunroll.synthetic.warps import WarpParams, make_pair


def configs(quick: bool, focus: bool = False, ct: bool = False):
    if ct:  # pre-processing comparison under CT-like noise and silhouettes
        pre = {
            "ST": dict(sigma=0, structure_texture=True),
            "g2": dict(sigma=2, structure_texture=False),
            "g2+ST": dict(sigma=2, structure_texture=True),
            "g4": dict(sigma=4, structure_texture=False),
        }
        for a in (2, 5, 15):
            for k, v in pre.items():
                yield "tvl1", f"lam={a},{k}", C.tvl1, C.TVL1Params(
                    attachment=a, st_weight=0.2, scale=0.5, **v
                )
        for ws in (15, 31):
            for k, v in {"none": dict(sigma=0, structure_texture=False), **pre}.items():
                if k == "g4":
                    continue
                yield "farneback", f"win={ws},{k}", C.farneback, C.FarnebackParams(
                    winsize=ws, st_weight=0.05, **v
                )
        return
    if focus:  # the best configurations of the first sweep, plus lower λ
        for a in (1, 2, 5, 15):
            yield "tvl1", f"lam={a},st=0.2", C.tvl1, C.TVL1Params(attachment=a, st_weight=0.2, scale=0.5)
        for ws in (15, 31):
            yield "farneback", f"win={ws},st=0.05", C.farneback, C.FarnebackParams(
                winsize=ws, structure_texture=True, st_weight=0.05
            )
        yield "farneback", "win=31,noST", C.farneback, C.FarnebackParams()
        return
    lam = [5, 15, 40, 100] if not quick else [15, 40]
    stw = [0.05, 0.1, 0.2] if not quick else [0.1]
    for a, w in itertools.product(lam, stw):
        yield "tvl1", f"lam={a},st={w}", C.tvl1, C.TVL1Params(attachment=a, st_weight=w, scale=0.5)
    yield "tvl1", "lam=15,noST", C.tvl1, C.TVL1Params(structure_texture=False, scale=0.5)
    for ws, w in itertools.product([15, 31, 61] if not quick else [31], stw):
        yield "farneback", f"win={ws},st={w}", C.farneback, C.FarnebackParams(
            winsize=ws, structure_texture=True, st_weight=w
        )
    yield "farneback", "win=31,noST", C.farneback, C.FarnebackParams()


SCENARIOS = {
    # what we expect after border locking: small drift + local waves + seams
    "default": WarpParams(n_bands=2),
    # same geometry, stronger brightness changes between frames
    "photometric": WarpParams(n_bands=2, gain_rms=0.15, offset_rms=0.05),
    # larger and more local deformation
    "strong": WarpParams(n_bands=3, max_shift=6, smooth_rms=3.0, smooth_sigma=60),
    # default geometry plus independently moving objects (characters)
    "scene_motion": WarpParams(n_bands=2, n_objects=3),
    # realistic CT: denoised source + independent CT-level noise per frame
    # (the real CT background noise does not move with the image)
    "ct_noise": WarpParams(n_bands=2, clean_sigma=1.5, noise_std=0.027),
    # ... plus dark, sharp, fast-moving silhouettes like the characters
    "ct_realistic": WarpParams(n_bands=2, n_silhouettes=3, clean_sigma=1.5, noise_std=0.027),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True, help="uint16 stack (N, H, W)")
    ap.add_argument("--frame-idx", type=int, nargs="+", default=[0, 4, 8])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument(
        "--ct", action="store_true", help="pre-processing comparison (Gaussian vs structure-texture)"
    )
    ap.add_argument(
        "--focus", action="store_true", help="only the best configurations of the full sweep, plus lower λ"
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    stack = np.load(args.frames, mmap_mode="r")
    cfgs = list(configs(args.quick, args.focus, args.ct))
    rows = []
    for scen in args.scenarios:
        wp = SCENARIOS[scen]
        for fi, seed in itertools.product(args.frame_idx, args.seeds):
            frame = stack[fi].astype(np.float32) / 65535
            I0, I1, gt, mask, objects = make_pair(frame, wp, seed=1000 * fi + seed, return_objects=True)
            bg = mask & ~objects  # static background: what stabilisation needs
            base = C.epe(np.zeros_like(gt), gt, mask)
            for method, name, fn, par in cfgs:
                t = time.time()
                flow = fn(I0, I1, par)
                r = {
                    "scenario": scen,
                    "method": method,
                    "config": name,
                    "frame": fi,
                    "seed": seed,
                    "seconds": time.time() - t,
                    "gt_mag_mean": base["epe_mean"],
                    **C.epe(flow, gt, mask),
                    **{f"bg_{k}": v for k, v in C.epe(flow, gt, bg).items()},
                }
                rows.append(r)
                print(
                    f"{scen:11s} f{fi} s{seed} {method:9s} {name:18s} "
                    f"EPE {r['epe_mean']:.3f}  ({r['seconds']:.1f}s)",
                    flush=True,
                )

    with open(os.path.join(args.out, "runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = {}
    for scen in args.scenarios:
        for method, name, *_ in cfgs:
            sel = [r for r in rows if r["scenario"] == scen and r["config"] == name and r["method"] == method]
            summary.setdefault(scen, {})[f"{method}:{name}"] = {
                k: float(np.mean([r[k] for r in sel]))
                for k in ("epe_mean", "epe_median", "epe_p95", "outliers_1px", "bg_epe_mean", "seconds")
            }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    for scen, d in summary.items():
        print(f"\n== {scen} (mean over frames/seeds) ==")
        for k, v in sorted(d.items(), key=lambda kv: kv[1]["epe_mean"]):
            print(
                f"  {k:32s} EPE {v['epe_mean']:.3f}  bg {v['bg_epe_mean']:.3f}  "
                f"p95 {v['epe_p95']:.3f}  "
                f">1px {100 * v['outliers_1px']:.1f}%  {v['seconds']:.1f}s"
            )


if __name__ == "__main__":
    main()
