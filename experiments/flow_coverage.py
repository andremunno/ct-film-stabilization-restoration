"""Is the TV-L1 flow reliable where Andreas' affine NCC fit was rejected?

Per pair: reliable fraction of the background, spatial spread and predicted
error of the flow, next to the NCC outcome of that pair (accepted/rejected,
recovery result) from docs/ncc_baseline/metrics/recovery.json.

    python experiments/flow_coverage.py --out results/flow_coverage.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from vunroll.io.flow import load_flow
from vunroll.stabilization.flow_audit import coverage


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flow", default="data/flow/gtfree_borderlock")
    ap.add_argument("--ncc", default="docs/ncc_baseline/metrics/recovery.json")
    ap.add_argument("--split", default="configs/benchmark_split.json")
    ap.add_argument("--out", default="results/flow_coverage.json")
    args = ap.parse_args()
    flow = load_flow(args.flow)
    ncc = {r["pair"]: r for r in json.loads(Path(args.ncc).read_text())["pairs"]}
    split = json.loads(Path(args.split).read_text())
    groups, cuts = {k: v["frames"] for k, v in split["groups"].items()}, set(split["scene_cuts_after"])

    rows = []
    for n in flow.pairs:
        if n in cuts:
            continue
        p, o = flow.pair(n), ncc.get(n, {})
        rows.append(
            {
                "pair": n,
                "group": next(g for g, (a, b) in groups.items() if a <= n < b),
                **coverage(p["characters"], p["reliable"], p["unc_dy"], p["unc_dx"], p["flow"]),
                "affine_accepted": o.get("affine_accepted"),
                "recovery_ok": o.get("local_accepted"),
                "ncc_patches": o.get("fit_patches"),
                "residual_after_recovery_px": o.get("nonrigid_px"),
            }
        )

    keys = (
        "reliable_fraction_of_background",
        "blocks_covered",
        "median_predicted_error_reliable_px",
        "median_raw_motion_reliable_px",
        "ncc_patches",
    )
    summary = {}
    for group in groups:
        for kind, flag in (("accepted", True), ("rejected", False)):
            g = [r for r in rows if r["group"] == group and r["affine_accepted"] is flag]
            if g:
                summary[f"{group}/{kind}"] = {
                    "pairs": len(g),
                    **{k: float(np.median([r[k] for r in g if r[k] is not None])) for k in keys},
                }
    rejected = [r for r in rows if r["affine_accepted"] is False and r["ncc_patches"] is not None]
    rho = spearmanr(
        [r["reliable_fraction_of_background"] for r in rejected], [r["ncc_patches"] for r in rejected]
    )[0]
    result = {
        "summary": summary,
        "spearman_flow_reliable_vs_ncc_patches_on_rejected": float(rho),
        "pairs": rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(
        json.dumps(
            {k: result[k] for k in ("summary", "spearman_flow_reliable_vs_ncc_patches_on_rejected")}, indent=1
        )
    )


if __name__ == "__main__":
    main()
