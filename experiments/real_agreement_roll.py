"""Agreement between a precomputed flow and patch NCC on every real pair.

The flow is sampled at the centres of the NCC patches (same locations), and
compared per pair (median over patches) and per patch. Reported per group of
configs/benchmark_split.json, with the pair's group taken from its first frame.

    python experiments/real_agreement_roll.py --flow data/flow/gtfree_borderlock \
        --out results/real_agreement_tvl1
"""

from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

from vunroll.flow.patch_ncc import patch_shifts
from vunroll.io.flow import load_flow
from vunroll.io.frames import load_frames

SPEC = os.path.join(os.path.dirname(__file__), "..", "configs", "benchmark_split.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", default="data/frames/gtfree_borderlock")
    ap.add_argument("--flow", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    spec = json.load(open(SPEC))
    fs, fl = load_frames(args.frames), load_flow(args.flow)

    def group(i):
        return next(g for g, d in spec["groups"].items() if d["frames"][0] <= i <= d["frames"][1])

    rows, patches = [], {g: [] for g in spec["groups"]}
    for n in fl.pairs:
        v = patch_shifts(fs.frame(n), fs.frame(n + 1), 96, 24, 64, 4.0)
        if len(v) < 10:
            continue
        f = fl.pair(n)["flow"]
        sy = f.shape[1] / fs.shape[1]  # stored at half resolution
        ys = np.clip((v[:, 2] * sy).astype(int), 0, f.shape[1] - 1)
        xs = np.clip((v[:, 3] * sy).astype(int), 0, f.shape[2] - 1)
        d = f[:, ys, xs].T - v[:, :2]  # per-patch flow - NCC (dy, dx)
        g = group(n)
        patches[g].append(np.abs(d))
        rows.append(
            {
                "pair": n,
                "group": g,
                "n": len(v),
                "ncc_dy": float(np.median(v[:, 0])),
                "ncc_dx": float(np.median(v[:, 1])),
                "flow_dy": float(np.median(f[0, ys, xs])),
                "flow_dx": float(np.median(f[1, ys, xs])),
            }
        )
    with open(os.path.join(args.out, "pairs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out = {}
    for g in list(spec["groups"]) + ["all_but_dark"]:
        sel = [r for r in rows if r["group"] == g or (g == "all_but_dark" and r["group"] != "dark")]
        P = (
            np.concatenate(
                [
                    p
                    for k, ps in patches.items()
                    if k == g or (g == "all_but_dark" and k != "dark")
                    for p in ps
                ]
            )
            if sel
            else None
        )
        if not sel:
            continue
        a = {k: np.array([r[k] for r in sel]) for k in ("ncc_dy", "ncc_dx", "flow_dy", "flow_dx")}
        out[g] = {
            "pairs": len(sel),
            "patches": int(len(P)),
            "pair_corr_dy": float(np.corrcoef(a["ncc_dy"], a["flow_dy"])[0, 1]),
            "pair_corr_dx": float(np.corrcoef(a["ncc_dx"], a["flow_dx"])[0, 1]),
            "pair_median_abs_diff_dy": float(np.median(np.abs(a["ncc_dy"] - a["flow_dy"]))),
            "pair_median_abs_diff_dx": float(np.median(np.abs(a["ncc_dx"] - a["flow_dx"]))),
            "patch_median_abs_diff_dy": float(np.median(P[:, 0])),
            "patch_median_abs_diff_dx": float(np.median(P[:, 1])),
            "patch_frac_within_1px": float((P.max(1) < 1).mean()),
        }
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
