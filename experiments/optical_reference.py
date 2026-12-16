"""The restored roll against the optical scan of the same film, and what the network does to the tones.

The Mickey roll could still be unwound after the CT, so K. Li had it scanned optically. The scan is used
here only to evaluate: no step and no parameter of the pipeline sees it. It has its own dust and
scratches and a different tone, so absolute grey levels are not compared.

    python experiments/optical_reference.py --optical data/reference/gt_perflock_picture.mp4 \
        --input data/restoration/png/mickey --results 90k_raft=results/restoration/mambaofr_90000_raft ... \
        --out results/optical_reference.json

1. Matching: one affine per shot between the temporal medians, then a monotone path in time.
2. drift_px      steadiness of the stabilized CT and of the scan (locked on its perforations), same measure
3. structure     contrast-structure part of SSIM at half resolution, after a per-frame affine estimated on
   edges         the input; correlation of gradient magnitudes
4. tones         edge_*  grey level around black shapes;  kept_*  contrast kept by static background
                 structure, by strength;  exposure_min  darkest frame relative to its shot
Everything is at half resolution; drift is given in full-resolution pixels.
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import wilcoxon

from vunroll.restoration.metrics import exposure
from vunroll.stabilization.drift import shot_drift, summarize

SHOTS, SPLICE = ((0, 130), (130, 217)), 194  # the film is spliced after 194: the order of the scan differs
MIN_MATCH = 0.9


def read_video(path):
    cap, frames = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            return np.stack(frames)
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))


def read_roll(folder, frames_dir=""):
    out = []
    for a, b in SHOTS:
        d = Path(folder) / f"shot_{a:03d}_{b - 1:03d}" / frames_dir
        out += [cv2.imread(str(d / f"{k:08d}.png"), cv2.IMREAD_REDUCED_GRAYSCALE_2) for k in range(a, b)]
    return np.stack(out)


def ecc(reference, moving, start, mask=None, iterations=300):
    prepare = lambda x: cv2.GaussianBlur(
        cv2.createCLAHE(3, (8, 8)).apply(x.astype(np.uint8)), (0, 0), 1.5
    ).astype(np.float32)
    stop = (3, iterations, 1e-6)
    return cv2.findTransformECC(
        prepare(reference), prepare(moving), start.astype(np.float32), cv2.MOTION_AFFINE, stop, mask, 5
    )


def warp(image, m, size):
    return cv2.warpAffine(image, m, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def match_in_time(ours, scan, max_start=12, penalty=0.05):
    """Scan index of every frame: best monotone path with steps 0, 1 or 2."""

    def features(stack):
        rows = []
        for f in stack:
            f = cv2.resize(cv2.GaussianBlur(f, (0, 0), 3), (160, 118), interpolation=cv2.INTER_AREA)
            f = f[8:-8, 14:-14].astype(np.float32)
            rows.append(((f - f.mean()) / (f.std() + 1e-6)).ravel())
        return np.array(rows)

    a, b = features(ours), features(scan)
    score = a @ b.T / a.shape[1]
    n, m = score.shape
    best, step = np.full((n, m), -1e9), np.zeros((n, m), int)
    best[0, :max_start] = score[0, :max_start]
    for i in range(1, n):
        for j in range(m):
            options = [(best[i - 1, j - s] - (s != 1) * penalty, s) for s in (0, 1, 2) if j >= s]
            value, step[i, j] = max(options)
            best[i, j] = value + score[i, j]
    path = [int(best[-1].argmax())]
    for i in range(n - 1, 0, -1):
        path.append(path[-1] - step[i, path[-1]])
    path = np.array(path[::-1])
    return path, score[np.arange(n), path]


def window(shape, top, side):
    mask = np.zeros(shape, bool)
    mask[top:-top, side:-side] = True
    return mask


def edges(a, b, mask):
    grad = lambda x: np.hypot(*np.gradient(cv2.GaussianBlur(x.astype(np.float32), (0, 0), 1.0)))[mask]
    return float(np.corrcoef(grad(a), grad(b))[0, 1])


def structure(a, b, mask):
    a, b = a.astype(np.float32), b.astype(np.float32)
    blur = lambda x: cv2.GaussianBlur(x, (0, 0), 1.5)
    va, vb, cov = blur(a * a) - blur(a) ** 2, blur(b * b) - blur(b) ** 2, blur(a * b) - blur(a) * blur(b)
    c = (0.03 * 255) ** 2
    return float(((2 * cov + c) / (va + vb + c))[mask].mean())


def refine(job):
    ours, scan, m, mask = job
    h, w = ours.shape
    try:
        _, local = ecc(ours, warp(scan, m, (w, h)), np.eye(2, 3), mask, 60)
    except cv2.error:
        return None
    full = np.vstack([m, [0, 0, 1]]) @ np.vstack([local, [0, 0, 1]])
    return warp(scan, full[:2], (w, h))


def tones(name, stack, inputs, light_in):
    """What the network does to the tones of the film; ``inputs`` defines regions and strengths."""
    inner, row = window(inputs.shape[1:], 20, 60), {}
    rings = ((1, 5), (5, 12), (12, 26))
    values = {r: [] for r in rings}
    for k in range(52, 128, 3):
        black = cv2.morphologyEx(
            (cv2.medianBlur(inputs[k], 5) < 60).astype(np.uint8), cv2.MORPH_OPEN, np.ones((25, 25))
        )
        distance = cv2.distanceTransform(1 - black, cv2.DIST_L2, 5)
        for lo, hi in rings:
            values[lo, hi].append(stack[k][inner & (distance >= lo) & (distance < hi)].mean())
    row.update({f"edge_{lo}_{hi}px": float(np.mean(v)) for (lo, hi), v in values.items()})
    detail = lambda x: x - cv2.GaussianBlur(x, (0, 0), 12)
    pairs = []
    for a, b in SHOTS:
        b = min(b, 200)
        plate = np.median(inputs[a:b:2], 0).astype(np.float32)
        still = inner & (np.median(np.abs(inputs[a:b:2] - plate), 0) < 15)
        pairs.append((detail(plate)[still], detail(np.median(stack[a:b:2], 0).astype(np.float32))[still]))
    x, y = (np.concatenate(p) for p in zip(*pairs))
    for label, lo, hi in (("faint", 5, 15), ("medium", 15, 60), ("strong", 60, 255)):
        m = (x < -lo) & (x > -hi)
        row[f"kept_{label}"] = float((x[m] * y[m]).sum() / (x[m] ** 2).sum())
    light = (
        light_in
        if name == "input"
        else np.concatenate([exposure(stack[a:b].astype(np.float32)) for a, b in SHOTS])
    )
    level = light[:200][:, inner].mean(1)
    row["exposure_min"], row["exposure_sd"] = float(level.min()), float(level.std())
    row["level"] = float(stack.mean())
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--optical", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--results", nargs="+", default=[], metavar="NAME=FOLDER")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    scan, inputs = read_video(args.optical), read_roll(args.input, "frames")
    n, h, w = inputs.shape
    scan_shots = ((6, 126), (138, 214), (0, 131), (131, len(scan)))  # for the medians, then for the warp
    warped, maps = np.zeros((len(scan), h, w), np.uint8), []
    start = np.array([[scan.shape[2] / w, 0, 0], [0, scan.shape[1] / h, 0]])
    for i, (a, b) in enumerate(SHOTS):
        sa, sb = scan_shots[i]
        _, m = ecc(np.median(inputs[a:b:2], 0), np.median(scan[sa:sb:2], 0), start)
        maps.append(m.astype(float))
        for k in range(*scan_shots[i + 2]):
            warped[k] = warp(scan[k], m, (w, h))
    path, score = match_in_time(inputs, warped)

    result, ones = {"drift_px": {}}, np.ones((h - 20, w - 60), bool)
    for name, stack, at in (
        ("stabilized_ct", inputs, lambda k: k),
        ("optical_scan", warped, lambda k: path[k]),
    ):
        for a, b in ((0, 130), (130, SPLICE)):
            view = lambda k: (stack[at(k)].astype(np.float32)[16:-4, 20:-40], ones)
            result["drift_px"][f"{name}_{a}-{b}"] = 2 * summarize(shot_drift(view, a, b, 4))["rms"]

    good = [k for k in range(n) if score[k] >= MIN_MATCH]
    mask = window((h, w), 20, 60).astype(np.uint8) * 255
    with Pool(args.workers) as pool:
        optical = pool.map(refine, [(inputs[k], scan[path[k]], maps[k >= SHOTS[0][1]], mask) for k in good])
    good, optical = zip(*[(k, o) for k, o in zip(good, optical) if o is not None])
    region = window((h, w), 30, 60)
    light = np.concatenate([exposure(inputs[a:b].astype(np.float32)) for a, b in SHOTS])
    series = {}
    for name, folder in [("input", None), *(r.split("=", 1) for r in args.results)]:
        stack = inputs if folder is None else read_roll(folder)
        series[name] = {
            "structure": [structure(stack[k], o, region) for k, o in zip(good, optical)],
            "edges": [edges(stack[k], o, region) for k, o in zip(good, optical)],
        }
        row = {m: float(np.mean(v)) for m, v in series[name].items()}
        for m, v in series[name].items():
            if name != "input":
                reference = np.array(series["input"][m])
                row[f"{m}_higher_than_input"] = int((np.array(v) > reference).sum())
                row[f"{m}_p"] = float(wilcoxon(v, reference).pvalue)
        result[name] = {**row, **tones(name, stack, inputs, light)}
        print(
            name, json.dumps({k: round(v, 4) if v > 1e-3 else v for k, v in result[name].items()}), flush=True
        )
    result["frames_compared"] = len(good)
    result["optical_frame"] = [int(p) for p in path]
    print(json.dumps(result["drift_px"]), len(good), "frames compared")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
