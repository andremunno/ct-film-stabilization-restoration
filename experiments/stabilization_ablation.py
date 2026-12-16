"""What each step of the stabilization brings, on one roll and with one set of measurements.

    python experiments/stabilization_ablation.py --out results/stabilization_ablation.json

Stages: raw frames; ncc, the locked affine of the patch-NCC baseline, estimated here on the same
frames; chained, the flow affines chained per shot (flowlock step 2); path, after the global path
(step 3); full, with the local field (step 4). All are rendered from the padded frames and use the
shots found by flowlock. Measurements:
  drift  every 4th frame against the middle frame of its shot (vunroll.stabilization.drift)
  pairs  motion left between consecutive frames (metrics.observed), on patches valid for all the
         stages, where there are at least 10; also for the pairs whose NCC affine is rejected
Needs the output of scripts/stabilize_flow.py. About 2 minutes on 4 cores.
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.stats import wilcoxon

from vunroll.io.flow import load_flow
from vunroll.io.frames import load_frames
from vunroll.stabilization.drift import shot_drift, summarize
from vunroll.stabilization.flowlock import Maps, render
from vunroll.stabilization.metrics import observed
from vunroll.stabilization.ncc_baseline.ncc import NCCConfig, build_trajectory, estimate_pair

NCC_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "ncc_baseline" / "locked.json"
S = {}  # shared with the worker processes


def characters(n):
    mask = S["flow"].pair(n)["characters"].astype(np.float32)
    return cv2.resize(mask, S["shape"][::-1], interpolation=cv2.INTER_NEAREST)


def ncc_pair(n):
    if n in S["cuts"]:
        return np.eye(3), False
    mask = characters(n) > 0 if n < S["ncc"]["ignore_character_masks_from_pair"] else None
    frames = S["frames"]
    fit = estimate_pair(frames.frame(n), frames.frame(n + 1), NCCConfig(**S["ncc"]["ncc"]), exclude_mask=mask)
    return fit.transform, fit.valid


def view(stage, k):
    return render(S["source"].frame(k), S["maps"][stage].coords(k), S["pad"])


def drift(job):
    stage, start, stop = job
    return summarize(shot_drift(lambda k: view(stage, k), start, stop, 4))


def pair_motion(n):
    chars, shifts = characters(n), {}
    for stage, maps in S["maps"].items():
        (i0, v0), (i1, v1) = view(stage, n), view(stage, n + 1)
        moving = [map_coordinates(chars, maps.coords(k), order=0, mode="constant") > 0.5 for k in (n, n + 1)]
        shifts[stage] = observed(i0, i1, moving[0] | moving[1] | ~v0 | ~v1)
    common = set.intersection(*(set(s) for s in shifts.values()))
    row = {"pair": n, "ncc_valid": bool(S["ncc_valid"][n]), "patches": len(common)}
    if len(common) >= 10:
        row.update({k: float(np.median([np.linalg.norm(s[p]) for p in common])) for k, s in shifts.items()})
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", default="data/frames/restitch_borderlock")
    ap.add_argument("--source", default="data/frames/restitch_borderlock_padded")
    ap.add_argument("--flow", default="data/flow/restitch_borderlock")
    ap.add_argument("--stabilization", default="results/flow_stabilization_restitch")
    ap.add_argument("--min-length", type=int, default=30, help="no drift for shots shorter than this")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cv2.setNumThreads(1)
    done = Path(args.stabilization)
    plan, z = json.loads((done / "plan.json").read_text()), np.load(done / "transforms.npz")
    S.update(frames=load_frames(args.frames), source=load_frames(args.source), flow=load_flow(args.flow))
    S.update(cuts=set(plan["cuts_after"]), ncc=json.loads(NCC_CONFIG.read_text()))
    S["shape"], n = S["frames"].shape[1:], len(S["frames"])
    S["pad"] = tuple(S["source"].meta.get("pad", {}).get(k, 0) for k in "yx")
    with Pool(args.workers) as pool:
        fits = pool.map(ncc_pair, range(n - 1))
    S["ncc_valid"] = np.array([valid for _, valid in fits])
    locked = build_trajectory(
        np.stack([m for m, _ in fits]),
        sigma=0.0,
        cuts_after=S["cuts"],
        valid=S["ncc_valid"],
        target_mode="locked",
    )[2]
    fields = np.load(done / "local_fields.npy", mmap_mode="r")
    affines = {"raw": np.repeat(np.eye(3)[None], n, 0), "ncc": locked, "chained": z["chained"]}
    S["maps"] = {k: Maps(a, None, S["shape"]) for k, a in affines.items()}
    S["maps"]["path"] = Maps(z["output_to_input"], None, S["shape"])
    S["maps"]["full"] = Maps(z["output_to_input"], fields, S["shape"])

    shots = [(a, b) for a, b in plan["shots"] if b - a >= args.min_length]
    jobs = [(stage, a, b) for stage in S["maps"] for a, b in shots]
    with Pool(args.workers) as pool:  # a new pool, so that the workers see the maps
        drifts = pool.map(drift, jobs)
        rows = pool.map(pair_motion, [k for k in range(n - 1) if k not in S["cuts"]])
    result = {"drift": {}, "pairs": {}, "per_pair": rows}
    for (stage, a, b), d in zip(jobs, drifts):
        result["drift"].setdefault(stage, {})[f"{a}-{b - 1}"] = d
    for group in ("all", "ncc_rejected"):
        sel = [r for r in rows if "raw" in r and (group == "all" or not r["ncc_valid"])]
        if sel:
            medians = {s: float(np.median([r[s] for r in sel])) for s in S["maps"]}
            result["pairs"][group] = {"pairs": len(sel), **medians}
    full, ncc = (np.array([r[s] for r in rows if "raw" in r]) for s in ("full", "ncc"))
    if len(full):
        p = float(wilcoxon(full, ncc).pvalue)
        result["full_vs_ncc"] = {"lower_in": int((full < ncc).sum()), "pairs": len(full), "wilcoxon_p": p}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "per_pair"}, indent=1))


if __name__ == "__main__":
    main()
