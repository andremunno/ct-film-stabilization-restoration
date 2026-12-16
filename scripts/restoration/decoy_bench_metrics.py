"""Score restoration outputs on the decoy benchmark (scripts/restoration/make_decoy_bench.py).

    python scripts/restoration/decoy_bench_metrics.py --bench $DATA/decoy_bench \
        --results 90k_tvl1=$WORK/results/decoy_bench/mambaofr_90000_ours ... --out decoy_bench.json

Per clip, on the pixels of the masks (all frames), with T = keep (clean + decoy, the target):
    defects removed  R = 1 - mean|out - T| / mean|defect - T|   over the defect mask
                         (1: defect gone, 0: left as in a defect-only copy)
    decoys kept      P = 1 - mean|out - T| / mean|erase - T|    over the decoy mask
                         (1: decoy kept as in the target, 0: erased as if it were a defect)
Contrast versions, insensitive to how much noise and blur the model removes around the mark:
    contrast removed = 1 - sum (out - T)·s_d / sum |defect - T|   s_d = sign(defect - T)
    contrast kept    =     sum (out - E)·s_v / sum |T - E|        s_v = sign(T - E), E = erase
                         (1: as much mark as in the target, 0: background level)
Two references are scored too: ``input`` (the degraded frames) and ``erase-all`` (the clean
frames without decoy: what a model that removes every mark would give).
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def score(out, t):
    """(defects removed, decoys kept, defect contrast removed, decoy contrast kept)."""
    keep, erase, defect = (t[k].astype(np.float32) for k in ("keep", "erase", "defect"))
    md, mv = t["defect_mask"], t["decoy_mask"]
    o = out.astype(np.float32)
    r = 1 - np.abs(o - keep)[md].mean() / max(np.abs(defect - keep)[md].mean(), 1e-6)
    p = 1 - np.abs(o - keep)[mv].mean() / max(np.abs(erase - keep)[mv].mean(), 1e-6)
    # contrast: the output projected on the mark's own direction (darker or brighter than the
    # background), so noise and blur removal elsewhere do not count, only how much mark is left
    sd, sv = np.sign(defect - keep), np.sign(keep - erase)
    rc = 1 - ((o - keep) * sd)[md].sum() / max(np.abs(defect - keep)[md].sum(), 1e-6)
    pc = ((o - erase) * sv)[mv].sum() / max(np.abs(keep - erase)[mv].sum(), 1e-6)
    return float(r), float(p), float(rc), float(pc)


def load_frames(folder, names):
    return np.stack([cv2.imread(str(folder / n), cv2.IMREAD_GRAYSCALE) for n in names])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--results", nargs="*", default=[], help="name=folder (run_mambaofr output)")
    ap.add_argument("--out")
    args = ap.parse_args()
    bench = Path(args.bench)
    runs = {"input": None, "erase-all": None}
    runs.update(dict(r.split("=", 1) for r in args.results))
    table = {}
    for name, folder in runs.items():
        cols = []
        for tf in sorted((bench / "truth").glob("clip_*.npz")):
            t = np.load(tf)
            names = sorted(p.name for p in (bench / "frames" / tf.stem / "frames").glob("*.png"))
            if name == "input":
                out = load_frames(bench / "frames" / tf.stem / "frames", names)
            elif name == "erase-all":
                out = t["erase"]
            else:
                out = load_frames(Path(folder) / tf.stem, names)
            cols.append(score(out, t))
        c = np.array(cols)
        keys = ("defects_removed", "decoys_kept", "defect_contrast_removed", "decoy_contrast_kept")
        table[name] = {k: float(c[:, i].mean()) for i, k in enumerate(keys)}
        table[name]["per_clip"] = {k: c[:, i].tolist() for i, k in enumerate(keys)}
        m = c.mean(0)
        print(
            f"{name:>24}: removed {m[0]:.3f}  kept {m[1]:.3f}  |  contrast removed {m[2]:.3f}  "
            f"contrast kept {m[3]:.3f}  (min over clips {c[:, 3].min():.2f})  ({len(c)} clips)"
        )
    if args.out:
        Path(args.out).write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
