"""Sanity checks and summary of the precomputed flow baseline over the roll.

Per pair: share of pixels masked as characters, share of reliable pixels
(no character, predicted error < 1 px in both components), median flow on
the reliable pixels, and the independent global shift (patch NCC median).
The two medians should agree (both describe the background motion); the
roll-wide statistics should match the earlier whole-roll NCC measurement.

    python experiments/summarize_flow_roll.py --flow data/flow/gtfree_borderlock \
        --out results/flow_roll
"""

from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

from vunroll.io.flow import load_flow


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flow", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    fl = load_flow(args.flow)

    rows = []
    for n in fl.pairs:
        p = fl.pair(n)
        r = p["reliable"]
        f = p["flow"]
        row = {
            "pair": n,
            "characters": float(p["characters"].mean()),
            "reliable": float(r.mean()),
            "unc_dy_median": float(np.median(p["unc_dy"][~p["characters"]])),
            "unc_dx_median": float(np.median(p["unc_dx"][~p["characters"]])),
            "flow_dy": float(np.median(f[0][r])) if r.any() else np.nan,
            "flow_dx": float(np.median(f[1][r])) if r.any() else np.nan,
            "ncc_dy": float(p["global_shift"][0]),
            "ncc_dx": float(p["global_shift"][1]),
            "finite": bool(np.isfinite(f).all()),
        }
        rows.append(row)
    with open(os.path.join(args.out, "pairs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    a = {k: np.array([r[k] for r in rows], float) for k in rows[0] if k != "finite"}
    ok = np.isfinite(a["flow_dy"]) & np.isfinite(a["ncc_dy"])
    summary = {
        "pairs": len(rows),
        "all_finite": all(r["finite"] for r in rows),
        "characters_median_pct": 100 * float(np.median(a["characters"])),
        "characters_p90_pct": 100 * float(np.percentile(a["characters"], 90)),
        "reliable_median_pct": 100 * float(np.median(a["reliable"])),
        "reliable_p10_pct": 100 * float(np.percentile(a["reliable"], 10)),
        "pairs_without_ncc": int((~np.isfinite(a["ncc_dy"])).sum()),
        "median_abs_flow_dx": float(np.nanmedian(np.abs(a["flow_dx"]))),
        "median_abs_flow_dy": float(np.nanmedian(np.abs(a["flow_dy"]))),
        "corr_flow_ncc_dx": float(np.corrcoef(a["flow_dx"][ok], a["ncc_dx"][ok])[0, 1]),
        "corr_flow_ncc_dy": float(np.corrcoef(a["flow_dy"][ok], a["ncc_dy"][ok])[0, 1]),
        "median_abs_diff_dx": float(np.median(np.abs(a["flow_dx"] - a["ncc_dx"])[ok])),
        "median_abs_diff_dy": float(np.median(np.abs(a["flow_dy"] - a["ncc_dy"])[ok])),
    }
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = a["pair"]
    fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    for k, comp, lab in ((0, "dx", "across film (dx)"), (1, "dy", "along film (dy)")):
        ax[k].plot(n, a[f"ncc_{comp}"], ".", color="#2b6cb0", ms=4, label="patch NCC (median)")
        ax[k].plot(n, a[f"flow_{comp}"], "-", color="#c05621", lw=1, label="flow, reliable pixels (median)")
        ax[k].axhline(0, color="k", lw=0.5)
        ax[k].set_ylabel(f"{lab}, px")
        ax[k].legend(frameon=False, fontsize=8, loc="upper right")
    ax[2].plot(n, 100 * a["reliable"], label="reliable pixels")
    ax[2].plot(n, 100 * a["characters"], label="character mask")
    ax[2].set_ylabel("% of frame")
    ax[2].set_xlabel("pair n → n+1")
    ax[2].legend(frameon=False, fontsize=8)
    fig.suptitle("Flow baseline over the whole roll: background motion between consecutive frames")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "flow_roll.png"), dpi=110)


if __name__ == "__main__":
    main()
