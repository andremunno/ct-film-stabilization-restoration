"""Score restored versions of the roll (vunroll.restoration.metrics) and compare them frame by frame.

    python scripts/restoration/roll_metrics.py --input data/restoration/png/mickey \
        --results 90k_raft=results/restoration/mambaofr_90000_raft ft_raft_ours=... \
        --compare ft_raft_ours:90k_raft --out results/restoration/roll_metrics.json

--input: the frames the network saw (prepare_mambaofr.py), <shot>/frames/NNNNNNNN.png.
--results: name=folder written by run_mambaofr.py, <shot>/NNNNNNNN.png.
"black faded" is the share of moving black that fades, over the whole roll.
--compare a:b: paired Wilcoxon signed-rank test on the per-frame values of every metric (black_faded:
frames with at least 200 px of moving black).
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import wilcoxon

from vunroll.restoration.metrics import METRICS, shot_metrics

FADED = "black_faded"
MIN_BLACK = 200  # pixels


def read(folder, names):
    frames = [cv2.imread(str(folder / n), cv2.IMREAD_REDUCED_GRAYSCALE_2) for n in names]
    missing = [n for n, f in zip(names, frames) if f is None]
    if missing:
        raise SystemExit(f"{folder}: {len(missing)} frames missing, e.g. {missing[0]}")
    return np.stack(frames).astype(np.float32)


def compare(a, b):
    """Paired comparison of two per-frame series: a against b."""
    a, b = np.array(a), np.array(b)
    return {
        "mean_difference": float(np.mean(a - b)),
        "lower_in": int((a < b).sum()),
        "frames": len(a),
        "wilcoxon_p": float(wilcoxon(a, b).pvalue),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--results", nargs="+", default=[], metavar="NAME=FOLDER")
    ap.add_argument("--compare", nargs="*", default=[], metavar="A:B")
    ap.add_argument("--out")
    args = ap.parse_args()
    folders = dict(r.split("=", 1) for r in args.results)
    values = {name: {m: [] for m in (*METRICS, "moving_black", FADED)} for name in ("input", *folders)}
    for shot in sorted(p for p in Path(args.input).iterdir() if p.is_dir()):
        names = sorted(p.name for p in (shot / "frames").glob("*.png"))
        inputs = read(shot / "frames", names)
        for name in values:
            outputs = inputs if name == "input" else read(Path(folders[name]) / shot.name, names)
            for metric, series in shot_metrics(inputs, outputs).items():
                values[name][metric] += series

    summary = {}
    for name, v in values.items():
        summary[name] = {m: float(np.mean(v[m])) for m in METRICS}
        summary[name]["black_faded_pct"] = 100 * sum(v[FADED]) / max(sum(v["moving_black"]), 1)
    width = max(map(len, summary))
    print(" " * width, *(f"{m:>15}" for m in (*METRICS, "black_faded_pct")))
    for name, row in summary.items():
        print(f"{name:>{width}}", *(f"{row[m]:15.3f}" for m in row))
    tests = {}
    for pair in args.compare:
        a, b = pair.split(":")
        tests[pair] = {m: compare(values[a][m], values[b][m]) for m in METRICS}
        black = np.array(values[a]["moving_black"])
        enough = black >= MIN_BLACK
        fractions = [np.array(values[x][FADED])[enough] / black[enough] for x in (a, b)]
        if len(fractions[0]):
            tests[pair][FADED] = compare(*fractions)
        for m in (k for k in ("defects_left", "static_change", "flicker", FADED) if k in tests[pair]):
            t = tests[pair][m]
            print(
                f"{a} vs {b}, {m}: lower in {t['lower_in']}/{t['frames']} frames, p = {t['wilcoxon_p']:.1e}"
            )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        result = {"summary": summary, "comparisons": tests, "per_frame": values}
        Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
