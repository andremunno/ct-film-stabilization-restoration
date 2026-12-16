"""Stabilized frames and our TV-L1 flows, in the form MambaOFR reads.

    # 1. the stabilized stack (if not rendered yet)
    python scripts/stabilize_flow.py render --source data/frames/restitch_borderlock_padded
    # 2. 8-bit PNG clips, one folder per shot: <out>/mickey/shot_000_129/frames/00000000.png
    python scripts/restoration/prepare_mambaofr.py frames --out data/restoration/png
    # 3. forward and backward TV-L1 on the stabilized frames, one file per pair (parallel: --start/--stop)
    python scripts/restoration/prepare_mambaofr.py flows --out data/restoration/flows --start 0 --stop 227

Intensities map one window (1st-99th percentile of the whole roll) to 0-255, so no
flicker is introduced. Flows use the frozen TV-L1 settings of configs/flow_baseline.json;
pairs across a shot cut are skipped (MambaOFR is run shot by shot).
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from vunroll.flow import classical as C
from vunroll.flow.pipeline import half, load_config, tvl1_params
from vunroll.io.frames import load_frames


def step_frames(args, plan):
    stack = load_frames(args.stack)
    sample = np.stack([stack.frame(k) for k in range(0, len(stack), 8)])
    lo, hi = np.percentile(sample, [1, 99])
    out = Path(args.out) / "mickey"
    for a, b in plan["shots"]:
        folder = out / f"shot_{a:03d}_{b - 1:03d}" / "frames"
        folder.mkdir(parents=True, exist_ok=True)
        for k in range(a, b):
            img = np.clip((stack.frame(k) - lo) / (hi - lo), 0, 1)
            cv2.imwrite(str(folder / f"{k:08d}.png"), np.rint(img * 255).astype(np.uint8))
    (Path(args.out) / "window.json").write_text(json.dumps({"lo": float(lo), "hi": float(hi)}))
    print(f"{len(stack)} frames -> {out}, window {lo:.4f}-{hi:.4f}")


def step_flows(args, plan):
    stack, par = load_frames(args.stack), tvl1_params(load_config(None))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cuts = set(plan["cuts_after"])
    stop = min(args.stop or len(stack) - 1, len(stack) - 1)
    for n in range(args.start, stop):
        path = out / f"pair_{n:03d}.npz"
        if n in cuts or path.exists():
            continue
        t0 = time.time()
        I0, I1 = stack.frame(n).astype(np.float32), stack.frame(n + 1).astype(np.float32)
        fw, bw = C.tvl1(I0, I1, par), C.tvl1(I1, I0, par)
        np.savez_compressed(path, fw=half(fw).astype(np.float16), bw=half(bw).astype(np.float16))
        print(f"pair {n} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("frames", "flows"))
    ap.add_argument(
        "--stack", default="results/flow_stabilization_restitch", help="rendered stabilized stack"
    )
    ap.add_argument("--plan", default="results/flow_stabilization_restitch/plan.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=None)
    args = ap.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    (step_frames if args.step == "frames" else step_flows)(args, plan)
