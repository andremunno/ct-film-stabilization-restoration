"""Does the confidence predict where the flow disagrees with patch NCC on real frames?

There is no ground truth on the CT frames. Patch NCC is an independent motion
estimate; if the learned confidence is meaningful on real data, the flow
should agree with NCC better on the patches it marks as confident.

Input: a stack of consecutive full-resolution pairs (frames 2k, 2k+1) and the
learned weights from ``eval_confidence.py`` (fitted on synthetic pairs).

    python experiments/confidence_real_check.py --pairs data/sample/sample_pairs_spread.npy \
        --weights results/confidence/summary.json --out results/confidence_real
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from scipy.stats import spearmanr

from vunroll.flow import classical as C  # noqa: E402
from vunroll.flow import confidence as K  # noqa: E402
from vunroll.flow.patch_ncc import patch_shifts  # noqa: E402

KEYS = ["fb", "tensor_dy", "tensor_dx", "tensor_min", "residual", "change"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    W = json.load(open(args.weights))["weights"]
    w = {t: np.array([W[t]["bias"]] + [W[t][k] for k in KEYS]) for t in ("dy", "dx")}

    st = np.load(args.pairs, mmap_mode="r")
    par = C.TVL1Params(attachment=5, st_weight=0.2, sigma=2.0, scale=0.5)
    rec = {"dy": [], "dx": []}
    unc = {"dy": [], "dx": [], "fb": []}
    for k in range(0, len(st) - 1, 2):
        I0 = st[k].astype(np.float32) / 65535
        I1 = st[k + 1].astype(np.float32) / 65535
        v = patch_shifts(I0, I1, P=96, R=24, step=48, sig=4)
        if len(v) < 10:
            continue
        fw, bw = C.tvl1(I0, I1, par), C.tvl1(I1, I0, par)
        ind = K.indicators(I0, I1, fw, bw, sigma=2.0, st=True, st_weight=0.2)
        ys, xs = v[:, 2].astype(int), v[:, 3].astype(int)
        # per patch: the flow and the uncertainty averaged over the patch core
        r = 24
        for (py, px), ncc in zip(zip(ys, xs), v[:, :2]):
            sl = (slice(py - r, py + r), slice(px - r, px + r))
            f = np.array([np.median(fw[0][sl]), np.median(fw[1][sl])])
            feats = np.array([np.log(np.median(ind[key][sl]) + 1e-6) for key in KEYS])
            for c, t in enumerate(("dy", "dx")):
                rec[t].append(abs(f[c] - ncc[c]))
                unc[t].append(float(np.r_[1.0, feats] @ w[t]))
            unc["fb"].append(float(np.median(ind["fb"][sl])))
        print(f"pair {k // 2}: {len(v)} patches", flush=True)

    out = {}
    for t in ("dy", "dx"):
        d, u, fb = np.array(rec[t]), np.array(unc[t]), np.array(unc["fb"])
        o = np.argsort(u)
        h = len(d) // 2
        ofb = np.argsort(fb)
        out[t] = {
            "patches": len(d),
            "spearman_learned": float(spearmanr(u, d).correlation),
            "spearman_fb": float(spearmanr(fb, d).correlation),
            "median_disagreement_all": float(np.median(d)),
            "median_disagreement_confident_half": float(np.median(d[o[:h]])),
            "median_disagreement_uncertain_half": float(np.median(d[o[h:]])),
            "fb_confident_half": float(np.median(d[ofb[:h]])),
            "fb_uncertain_half": float(np.median(d[ofb[h:]])),
        }
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
