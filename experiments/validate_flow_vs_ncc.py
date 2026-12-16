"""Check the flow on real CT frames against an independent estimate (patch NCC).

There is no ground-truth motion for the CT frames. Two methods that work
differently (dense TV-L1 with a global regulariser vs. independent patch
template matching) agreeing on the background shift is the best available
evidence that the flow is right on real data.

For each sampled consecutive pair, the flow's median background displacement
is read at the centres of the NCC patches that passed their own reliability
filters, and compared with the NCC median shift.

    python experiments/validate_flow_vs_ncc.py --ct data/frames/frames_half_uint16.npy \
        --ct-downsample 2 --every 3 --out results/flow_vs_ncc
"""

from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

from vunroll.flow import classical as C  # noqa: E402
from vunroll.flow.patch_ncc import patch_shifts  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ct", required=True)
    ap.add_argument("--ct-downsample", type=float, default=1.0)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--lam", type=float, default=5.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    s = args.ct_downsample
    ct = np.load(args.ct, mmap_mode="r")
    # parameters in full-resolution CT px, converted to the input resolution
    par = C.TVL1Params(attachment=args.lam, st_weight=0.2, sigma=2 / s, scale=0.5 * s if s < 2 else 1.0)
    rows = []
    for n in range(0, len(ct) - 1, args.every):
        I0 = ct[n].astype(np.float32) / 65535
        I1 = ct[n + 1].astype(np.float32) / 65535
        v = patch_shifts(I0, I1, P=int(96 / s), R=int(24 / s), step=int(64 / s), sig=4 / s)
        if len(v) < 10:
            continue
        flow = C.tvl1(I0, I1, par)
        ys, xs = v[:, 2].astype(int), v[:, 3].astype(int)
        f = np.stack([flow[0][ys, xs], flow[1][ys, xs]], 1)
        r = {
            "pair": n,
            "n": len(v),
            "ncc_dy": float(np.median(v[:, 0]) * s),
            "ncc_dx": float(np.median(v[:, 1]) * s),
            "flow_dy": float(np.median(f[:, 0]) * s),
            "flow_dx": float(np.median(f[:, 1]) * s),
            # per-patch disagreement between the two methods
            "patch_mad_dy": float(np.median(np.abs(f[:, 0] - v[:, 0])) * s),
            "patch_mad_dx": float(np.median(np.abs(f[:, 1] - v[:, 1])) * s),
        }
        rows.append(r)
        print(
            f"pair {n:3d}: NCC ({r['ncc_dy']:+5.2f},{r['ncc_dx']:+5.2f})  "
            f"flow ({r['flow_dy']:+5.2f},{r['flow_dx']:+5.2f})  "
            f"per-patch |Δ| ({r['patch_mad_dy']:.2f},{r['patch_mad_dx']:.2f})",
            flush=True,
        )
    with open(os.path.join(args.out, "pairs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    a = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    summary = {"pairs": len(rows), "lam": args.lam}
    for c in ("dy", "dx"):
        summary[f"corr_{c}"] = float(np.corrcoef(a[f"ncc_{c}"], a[f"flow_{c}"])[0, 1])
        summary[f"median_abs_diff_{c}"] = float(np.median(np.abs(a[f"ncc_{c}"] - a[f"flow_{c}"])))
        summary[f"median_patch_mad_{c}"] = float(np.median(a[f"patch_mad_{c}"]))
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
