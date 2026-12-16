"""Run the frozen flow baseline on every consecutive pair of the roll.

Outputs one ``.npz`` per block of pairs (restartable: existing blocks are
skipped), at half resolution and float16, which is the resolution the flow is
computed at (TV-L1 scale 0.5):

    flow        (n, 2, H/2, W/2) float16   (dy, dx) in FULL-resolution px
    unc_dy      (n, H/2, W/2)    float16   predicted |error|, full-res px
    unc_dx      (n, H/2, W/2)    float16
    characters  (n, H/2, W/2)    bool
    global_shift (n, 2)          float32   median background shift, full-res px
    pairs       (n,)             int32     index of the first frame of each pair

    python scripts/run_flow_roll.py    # whole restitched roll; split with --start/--stop to parallelize
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from vunroll.flow.pipeline import flow_pair, half, load_config
from vunroll.io.frames import load_frames


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", default="data/frames/restitch_borderlock")
    ap.add_argument("--out", default="data/flow/restitch_borderlock")
    ap.add_argument("--config", default=None)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=None, help="one past the last pair index")
    ap.add_argument("--block", type=int, default=20)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cfg = load_config(args.config)
    with open(os.path.join(args.out, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=1)

    fs = load_frames(args.frames)
    stop = min(args.stop or len(fs) - 1, len(fs) - 1)
    for b0 in range(args.start, stop, args.block):
        b1 = min(b0 + args.block, stop)
        path = os.path.join(args.out, f"pairs_{b0:03d}_{b1 - 1:03d}.npz")
        if os.path.exists(path):
            print(f"skip {path}", flush=True)
            continue
        rec = {k: [] for k in ("flow", "unc_dy", "unc_dx", "characters", "global_shift", "pairs")}
        t0 = time.time()
        for n in range(b0, b1):
            r = flow_pair(fs.frame(n), fs.frame(n + 1), cfg)
            rec["flow"].append(half(r["flow"]).astype(np.float16))
            rec["unc_dy"].append(half(r["unc_dy"]).astype(np.float16))
            rec["unc_dx"].append(half(r["unc_dx"]).astype(np.float16))
            rec["characters"].append(half(r["characters"]))
            rec["global_shift"].append(r["global_shift"].astype(np.float32))
            rec["pairs"].append(n)
        np.savez_compressed(path, **{k: np.stack(v) for k, v in rec.items()})
        print(f"wrote {path} ({b1 - b0} pairs, {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
