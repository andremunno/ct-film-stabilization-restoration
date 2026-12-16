"""Evaluate flow confidence indicators on synthetic pairs with known flow.

For each source frame a CT-realistic pair is generated (denoised source,
independent CT-level noise, deformation, dark moving silhouettes). The chosen
TV-L1 baseline is run forward and backward, every indicator is computed, and
its ability to rank the true per-pixel error is measured with sparsification
curves (AUSE: area between the curve and the oracle; lower is better; the
random ordering scores mean(error) - mean(oracle)).

Errors are scored on all valid pixels, moving silhouettes included (with
``--region background`` only on the static background; a confidence fitted
there never sees moving content and calls the characters reliable), and per component (|error in dy|, |error in dx|), because along-film (dy) is
the direction the real-frame check found weakly constrained.

A learned combination (linear regression of log-error on log-indicators) is
fitted on the first half of the source frames and evaluated on the second
half, so its score is out-of-sample.

    python experiments/eval_confidence.py --frames data/sample/sample_frames_spread.npy \
        --out results/confidence
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from vunroll.flow import classical as C
from vunroll.flow import confidence as K
from vunroll.synthetic.warps import WarpParams, make_pair

KEYS = ["fb", "tensor_dy", "tensor_dx", "tensor_min", "residual", "change"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--subsample", type=int, default=3, help="pixel stride for scoring")
    ap.add_argument(
        "--region",
        choices=["background", "all"],
        default="all",
        help="pixels used to fit and score: background only, or all valid "
        "pixels including the moving silhouettes (default)",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--cache", default=None, help="npz with per-pixel indicators and errors (written if missing)"
    )
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.cache and os.path.exists(args.cache):
        per_pair = load_cache(args.cache)
        print(f"loaded {len(per_pair)} pairs from {args.cache}", flush=True)
        return analyse(per_pair, args)

    stack = np.load(args.frames, mmap_mode="r")
    wp = WarpParams(n_bands=2, n_silhouettes=3, clean_sigma=1.5, noise_std=0.027)
    par = C.TVL1Params(attachment=5, st_weight=0.2, sigma=2.0, scale=0.5)
    s = args.subsample
    per_pair = []
    for i in range(len(stack)):
        frame = stack[i].astype(np.float32) / 65535
        I0, I1, gt, mask, objects = make_pair(frame, wp, seed=7000 + i, return_objects=True)
        fw, bw = C.tvl1(I0, I1, par), C.tvl1(I1, I0, par)
        ind = K.indicators(I0, I1, fw, bw, sigma=2.0, st=True, st_weight=0.2)
        bg = ((mask & ~objects) if args.region == "background" else mask)[::s, ::s]
        err = {
            "epe": np.hypot(*(fw - gt))[::s, ::s][bg],
            "dy": np.abs(fw[0] - gt[0])[::s, ::s][bg],
            "dx": np.abs(fw[1] - gt[1])[::s, ::s][bg],
        }
        feats = {k: v[::s, ::s][bg] for k, v in ind.items()}
        per_pair.append({"frame": i, "err": err, "ind": feats})
        print(
            f"frame {i}: bg EPE {err['epe'].mean():.3f}  dy {err['dy'].mean():.3f}  "
            f"dx {err['dx'].mean():.3f}  (n={bg.sum()})",
            flush=True,
        )

    if args.cache:
        save_cache(args.cache, per_pair)
    analyse(per_pair, args)


def save_cache(path, per_pair):
    d = {}
    for p in per_pair:
        i = p["frame"]
        for k, v in p["err"].items():
            d[f"{i}_err_{k}"] = v.astype(np.float32)
        for k, v in p["ind"].items():
            d[f"{i}_ind_{k}"] = v.astype(np.float32)
    np.savez_compressed(path, **d)


def load_cache(path):
    z = np.load(path)
    frames = sorted({int(k.split("_")[0]) for k in z.files})
    return [
        {
            "frame": i,
            "err": {k: z[f"{i}_err_{k}"] for k in ("epe", "dy", "dx")},
            "ind": {k: z[f"{i}_ind_{k}"] for k in KEYS},
        }
        for i in frames
    ]


def fit(pairs, target, keys):
    X = np.concatenate([K.features(p["ind"], keys) for p in pairs])
    y = np.log(np.concatenate([p["err"][target] for p in pairs]) + 1e-3)
    w, *_ = np.linalg.lstsq(np.c_[np.ones(len(X)), X], y, rcond=None)
    return w


def predict(pairs, w, keys):
    X = np.concatenate([K.features(p["ind"], keys) for p in pairs])
    return np.c_[np.ones(len(X)), X] @ w


def importance(train, test):
    """Drop-one AUSE (held-out) and standardised coefficients (train)."""
    out = {}
    for target in ("epe", "dy", "dx"):
        e = np.concatenate([p["err"][target] for p in test])
        full = K.ause(predict(test, fit(train, target, KEYS), KEYS), e)
        w = fit(train, target, KEYS)
        Xtr = np.concatenate([K.features(p["ind"], KEYS) for p in train])
        std = Xtr.std(0)
        row = {"full_ause": full}
        for j, k in enumerate(KEYS):
            keys = [q for q in KEYS if q != k]
            a = K.ause(predict(test, fit(train, target, keys), keys), e)
            only = K.ause(predict(test, fit(train, target, [k]), [k]), e)
            row[k] = {
                "beta": float(w[j + 1]),
                "std_log_feature": float(std[j]),
                "beta_standardised": float(w[j + 1] * std[j]),
                "ause_without": a,
                "ause_increase_without": a - full,
                "ause_alone": only,
            }
        corr = np.corrcoef(Xtr.T)
        row["feature_correlation"] = {
            f"{KEYS[a]}~{KEYS[b]}": float(corr[a, b])
            for a in range(len(KEYS))
            for b in range(a + 1, len(KEYS))
        }
        out[target] = row
    return out


def analyse(per_pair, args):
    half = len(per_pair) // 2
    train, test = per_pair[:half], per_pair[half:]

    def learned(target):
        X = np.concatenate([K.features(p["ind"], KEYS) for p in train])
        y = np.log(np.concatenate([p["err"][target] for p in train]) + 1e-3)
        X1 = np.c_[np.ones(len(X)), X]
        w, *_ = np.linalg.lstsq(X1, y, rcond=None)
        return w

    weights = {t: learned(t) for t in ("epe", "dy", "dx")}

    def scores(pairs):
        res = {}
        for target in ("epe", "dy", "dx"):
            e = np.concatenate([p["err"][target] for p in pairs])
            f, c, o, mean = K.sparsification(np.zeros_like(e), e)
            row = {"mean_error": mean, "random": float(np.mean(c - o))}
            for k in KEYS:
                u = np.concatenate([p["ind"][k] for p in pairs])
                row[k] = K.ause(u, e)
            # simple rank average of the three non-learned families
            ranks = np.concatenate(
                [
                    K.combine_ranks(
                        p["ind"], ["fb", f"tensor_{target}" if target != "epe" else "tensor_min", "residual"]
                    )
                    for p in pairs
                ]
            )
            row["rank_avg"] = K.ause(ranks, e)
            X = np.concatenate([K.features(p["ind"], KEYS) for p in pairs])
            row["learned"] = K.ause(np.c_[np.ones(len(X)), X] @ weights[target], e)
            # error kept when trusting the 50 % most confident pixels
            u = np.c_[np.ones(len(X)), X] @ weights[target]
            row["learned_err_top50"] = float(np.mean(e[np.argsort(u)[: len(e) // 2]]))
            row["fb_err_top50"] = float(
                np.mean(e[np.argsort(np.concatenate([p["ind"]["fb"] for p in pairs]))[: len(e) // 2]])
            )
            res[target] = row
        return res

    summary = {
        "test_frames": [p["frame"] for p in test],
        "weights": {t: dict(zip(["bias"] + KEYS, map(float, w))) for t, w in weights.items()},
        "test": scores(test),
        "all": scores(per_pair),
        "importance": importance(train, test),
    }
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)

    for target, row in summary["test"].items():
        print(f"\n== AUSE, target |{target}| on held-out frames (lower is better) ==")
        print(f"  mean error {row['mean_error']:.3f} px   random ordering {row['random']:.3f}")
        for k in KEYS + ["rank_avg", "learned"]:
            print(f"  {k:12s} {row[k]:.3f}")
        print(
            f"  mean error of the 50 % most confident: learned {row['learned_err_top50']:.3f}, "
            f"fb only {row['fb_err_top50']:.3f}"
        )

    for target, row in summary["importance"].items():
        print(f"\n== importance for |{target}| (held-out AUSE of full model {row['full_ause']:.3f}) ==")
        print(
            f"  {'indicator':12s} {'beta':>6s} {'std':>6s} {'beta*std':>9s} "
            f"{'AUSE w/o':>9s} {'Δ w/o':>7s} {'alone':>7s}"
        )
        for k in KEYS:
            r = row[k]
            print(
                f"  {k:12s} {r['beta']:6.2f} {r['std_log_feature']:6.2f} "
                f"{r['beta_standardised']:9.2f} {r['ause_without']:9.3f} "
                f"{r['ause_increase_without']:+7.3f} {r['ause_alone']:7.3f}"
            )
    plot(per_pair[half:], weights, os.path.join(args.out, "sparsification.png"))


def plot(pairs, weights, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for a, target in zip(ax, ("epe", "dy", "dx")):
        e = np.concatenate([p["err"][target] for p in pairs])
        f, _, o, mean = K.sparsification(np.zeros_like(e), e)
        a.plot(f, o, "k--", label="oracle")
        a.axhline(mean, color="grey", lw=1, label="random")
        for k in (
            "fb",
            "tensor_dy" if target == "dy" else "tensor_dx" if target == "dx" else "tensor_min",
            "residual",
            "change",
        ):
            u = np.concatenate([p["ind"][k] for p in pairs])
            a.plot(f, K.sparsification(u, e)[1], label=k)
        X = np.concatenate([K.features(p["ind"], KEYS) for p in pairs])
        a.plot(
            f,
            K.sparsification(np.c_[np.ones(len(X)), X] @ weights[target], e)[1],
            lw=2.5,
            color="k",
            label="learned combination",
        )
        a.set_title(
            {"epe": "end-point error", "dy": "|error| along film (dy)", "dx": "|error| across film (dx)"}[
                target
            ]
        )
        a.set_xlabel("fraction of least-confident pixels removed")
        a.set_ylabel("mean error of kept pixels (px)")
        a.legend(frameon=False, fontsize=7)
    fig.suptitle("Sparsification on held-out synthetic CT pairs")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
