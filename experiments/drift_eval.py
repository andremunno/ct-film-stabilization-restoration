"""Long-range drift of stabilization stages (vunroll.stabilization.drift), per shot.

    python experiments/drift_eval.py --stage flowlock results/flow_stabilization_restitch/transforms.npz \
        results/flow_stabilization_restitch/local_fields.npy --stage ... --raw --out results/drift.json
FIELDS may be 'none' (affine only).
"""

import argparse
import json
from pathlib import Path

from vunroll.io.frames import load_frames
from vunroll.stabilization.drift import shot_drift, summarize
from vunroll.stabilization.flowlock import Maps, render


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", nargs=3, action="append", default=[], metavar=("NAME", "TRANSFORMS", "FIELDS"))
    ap.add_argument("--raw", action="store_true")
    ap.add_argument("--frames", default="data/frames/restitch_borderlock")
    ap.add_argument("--source", default="data/frames/restitch_borderlock_padded")
    ap.add_argument("--plan", default="results/flow_stabilization_restitch/plan.json")
    ap.add_argument("--step", type=int, default=4)
    ap.add_argument("--min-length", type=int, default=30, help="skip shots shorter than this")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    frames, src = load_frames(args.frames), load_frames(args.source)
    pad = (src.meta.get("pad", {}).get("y", 0), src.meta.get("pad", {}).get("x", 0))
    shape = frames.shape[1:]
    stages = {n: Maps.load(t, f, shape) for n, t, f in args.stage}
    if args.raw:
        stages["raw"] = None
    shots = json.loads(Path(args.plan).read_text())["shots"]
    result = {}
    for name, m in stages.items():
        view = (
            (lambda k: (frames.frame(k), frames.frame(k) == frames.frame(k)))
            if m is None
            else (lambda k, m=m: render(src.frame(k), m.coords(k), pad))
        )
        for a, b in shots:
            if b - a < args.min_length:
                continue
            rows = shot_drift(view, a, b, args.step)
            result.setdefault(name, {})[f"{a}-{b}"] = {"summary": summarize(rows), "trajectory": rows}
            print(name, f"{a}-{b}", summarize(rows))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
