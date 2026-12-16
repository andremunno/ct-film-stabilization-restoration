"""Why TV-L1 for stabilisation: TV-L1 against RAFT on synthetic pairs with a known motion.

Same pairs as bench_roll.py (a CT frame warped by a known field, new noise on each frame, moving dark
silhouettes), made from a few frames of the roll stored as 8-bit PNG. RAFT is the network that MambaOFR
uses (raft-sintel, 24 iterations). Like TV-L1, it works at half resolution, with three inputs:
  raft           the frames as they are
  raft_smooth    after the Gaussian blur (2 px) that TV-L1 also gets
  raft_texture   after the whole preprocessing of TV-L1 (blur and structure-texture), mapped to 0-255
Errors in px of the full-resolution frame, on the background (bg) and on the silhouettes (objects).

    python experiments/bench_raft.py --mambaofr ../MambaOFR --frames "data/png/*.png" \
        --window data/png/window.json --out docs/flow_raft_tvl1.json
"""

import argparse
import glob
import json
import time
from pathlib import Path

import cv2
import numpy as np
from compare_flows_raft_tvl1 import load_raft, raft_flow
from scipy.stats import wilcoxon

from vunroll.flow import classical as C
from vunroll.flow.pipeline import half, load_config, tvl1_params
from vunroll.synthetic.warps import WarpParams, make_pair

SPEC = Path(__file__).resolve().parents[1] / "configs" / "benchmark_split.json"


def to_u8(x, lo=0.0, hi=1.0):
    return np.rint(np.clip((half(x) - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def raft_method(net, prepare):
    def flow(I0, I1):
        a, b = (prepare(x) for x in (I0, I1))
        lo, hi = np.percentile(np.stack([a, b]), [0.5, 99.5])
        small = (
            raft_flow(net, to_u8(a, lo, hi), to_u8(b, lo, hi))[::-1] * 2
        )  # -> (dy, dx), full-resolution px
        return np.stack([cv2.resize(c, I0.shape[::-1], interpolation=cv2.INTER_LINEAR) for c in small])

    return flow


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mambaofr", required=True)
    ap.add_argument("--frames", required=True, help="glob of NNNNNNNN.png")
    ap.add_argument(
        "--window", required=True, help="json with lo and hi, the grey levels mapped to 0 and 255"
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    par, net = tvl1_params(load_config()), load_raft(args.mambaofr)
    methods = {
        "zero": lambda a, b: np.zeros((2, *a.shape), np.float32),
        "tvl1": lambda a, b: C.tvl1(a, b, par),
        "raft": raft_method(net, lambda x: x),
        "raft_smooth": raft_method(net, lambda x: C.preprocess(x, par.sigma)),
        "raft_texture": raft_method(net, lambda x: C.preprocess(x, par.sigma, True, par.st_weight)),
    }
    window = json.loads(Path(args.window).read_text())
    rows = []
    for path in sorted(glob.glob(args.frames)):
        k = int(Path(path).stem)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
        img = (
            img[: img.shape[0] // 2 * 2, : img.shape[1] // 2 * 2] * (window["hi"] - window["lo"])
            + window["lo"]
        )
        for s, (name, kw) in enumerate(json.loads(SPEC.read_text())["scenarios"].items()):
            I0, I1, truth, valid, objects = make_pair(
                img, WarpParams(**kw), seed=100000 + 10 * k + s, return_objects=True
            )
            bg, ob = valid & ~objects, valid & objects
            for method, f in methods.items():
                start = time.time()
                diff = f(I0, I1) - truth
                seconds, err = time.time() - start, np.hypot(*diff)
                rows.append(
                    {
                        "frame": k,
                        "scenario": name,
                        "method": method,
                        "bg": float(err[bg].mean()),
                        "bg_median": float(np.median(err[bg])),
                        "bg_above_1px": float((err[bg] > 1).mean()),
                        "bg_shift": float(np.hypot(*(np.median(d[bg]) for d in diff))),
                        "objects": float(err[ob].mean()) if ob.any() else None,
                        "seconds": seconds,
                    }
                )
                print(
                    {a: round(b, 3) if isinstance(b, float) else b for a, b in rows[-1].items()}, flush=True
                )
    result = {"summary": {}, "wilcoxon_bg": {}, "rows": rows}
    for s in dict.fromkeys(r["scenario"] for r in rows):
        of = {m: [r for r in rows if r["scenario"] == s and r["method"] == m] for m in methods}
        result["summary"][s] = {
            m: {
                key: float(np.mean([r[key] for r in v])) if v[0][key] is not None else None
                for key in ("bg", "bg_median", "bg_above_1px", "bg_shift", "objects", "seconds")
            }
            for m, v in of.items()
        }
        tv = [r["bg"] for r in of["tvl1"]]
        for m in (m for m in methods if m.startswith("raft")):
            other = [r["bg"] for r in of[m]]
            result["wilcoxon_bg"][f"{s}/tvl1:{m}"] = {
                "tvl1_lower_in": int(sum(a < b for a, b in zip(tv, other))),
                "pairs": len(tv),
                "p": float(wilcoxon(tv, other).pvalue),
            }
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("summary", "wilcoxon_bg")}, indent=1))


if __name__ == "__main__":
    main()
