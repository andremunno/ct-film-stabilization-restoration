"""Fixed synthetic benchmark over the whole roll (see configs/benchmark_split.json).

For every frame and scenario one synthetic pair is regenerated
deterministically, the flow method is run once (I0 -> I1), and the error is
scored on the static background and on the moving silhouettes. Results are
reported per group (adapt / test / dark); comparisons between methods use
the ``test`` group only.

    python experiments/bench_roll.py --method tvl1 --out results/bench_roll_tvl1 \
        --part 0 --parts 2            # run two processes with --part 0 and 1
    python experiments/bench_roll.py --method tvl1 --out results/bench_roll_tvl1 --summarise

New methods are added to METHODS (a function I0, I1 -> flow (2, H, W)).
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import time

import numpy as np

from vunroll.flow import classical as C
from vunroll.flow.pipeline import load_config
from vunroll.io.frames import load_frames
from vunroll.synthetic.warps import WarpParams, make_pair

SPEC = os.path.join(os.path.dirname(__file__), "..", "configs", "benchmark_split.json")


def _tvl1():
    f = load_config()["flow"]
    par = C.TVL1Params(
        attachment=f["attachment"],
        tightness=f["tightness"],
        num_warp=f["num_warp"],
        num_iter=f["num_iter"],
        sigma=f["sigma"],
        structure_texture=f["structure_texture"],
        st_weight=f["st_weight"],
        scale=f["scale"],
    )
    return lambda I0, I1: C.tvl1(I0, I1, par)


def _zero():
    return lambda I0, I1: np.zeros((2, *I0.shape), np.float32)


METHODS = {"tvl1": _tvl1, "zero": _zero}


def group_of(spec, i):
    for g, d in spec["groups"].items():
        a, b = d["frames"]
        if a <= i <= b:
            return g
    raise ValueError(i)


def run(args, spec):
    fs = load_frames(args.frames)
    method = METHODS[args.method]()
    scen = list(spec["scenarios"].items())
    rows = []
    frames = [i for i in range(len(fs)) if i % args.parts == args.part]
    for i in frames:
        frame = fs.frame(i)
        for si, (name, kw) in enumerate(scen):
            I0, I1, gt, mask, obj = make_pair(
                frame, WarpParams(**kw), seed=100000 + 10 * i + si, return_objects=True
            )
            t = time.time()
            flow = method(I0, I1)
            sec = time.time() - t
            e = np.hypot(*(flow - gt))
            bg, ob = mask & ~obj, mask & obj
            rows.append(
                {
                    "frame": i,
                    "group": group_of(spec, i),
                    "scenario": name,
                    "bg_epe_mean": float(e[bg].mean()),
                    "bg_outliers_1px": float((e[bg] > 1).mean()),
                    "objects_epe_mean": float(e[ob].mean()) if ob.any() else float("nan"),
                    "seconds": sec,
                }
            )
        print(f"frame {i} done", flush=True)
    path = os.path.join(args.out, f"rows_part{args.part}.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarise(args, spec):
    rows = []
    for p in sorted(glob.glob(os.path.join(args.out, "rows_part*.csv"))):
        rows += list(csv.DictReader(open(p)))
    out = {"method": args.method, "n_rows": len(rows)}
    for g in list(spec["groups"]) + ["all_but_dark"]:
        for s in spec["scenarios"]:
            sel = [
                r
                for r in rows
                if r["scenario"] == s and (r["group"] == g or (g == "all_but_dark" and r["group"] != "dark"))
            ]
            if not sel:
                continue
            out[f"{g}/{s}"] = {k: float(np.nanmean([float(r[k]) for r in sel])) for k in spec["metrics"]} | {
                "frames": len(sel)
            }
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", default="data/frames/gtfree_borderlock")
    ap.add_argument("--method", default="tvl1", choices=list(METHODS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--summarise", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    spec = json.load(open(SPEC))
    summarise(args, spec) if args.summarise else run(args, spec)


if __name__ == "__main__":
    main()
