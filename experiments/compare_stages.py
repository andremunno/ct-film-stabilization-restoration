"""Compare stabilization stages pair by pair.

A stage is given as NAME TRANSFORMS FIELDS (fields may be 'none'), e.g.

    python experiments/compare_stages.py \
        --stage andreas results/stabilized_ncc_locked/transforms.npz results/stabilized_ncc_recovery_full/local_fields.npy \
        --stage flowlock results/flow_stabilization/transforms.npz results/flow_stabilization/local_fields.npy \
        --source data/frames/gtfree_borderlock_padded --out results/compare.json

The defaults are the first strip (gtfree_borderlock), the only one the NCC baselines were run on.
All stages are rendered from the same --source frames (use the padded export so
no stage is penalised by the old 2% window). Metrics per pair, lower is better:
  ncc     the validation NCC (metrics.observed), on anchors common to all stages
  photo   |frame n+1 - frame n| in the picture interior (8% margins, characters
          dilated by 15 px excluded), relative to the 1-99% intensity range
  flow    raw-frame flow followed through each stage's maps (not independent
          for stages that were themselves estimated from the flow)
  area    valid fraction of the output canvas
--grids 158,164 also writes frame n / frame n+1 / |difference| images per stage.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

from vunroll.io.flow import load_flow
from vunroll.io.frames import load_frames
from vunroll.stabilization.flow_audit import flow_residual
from vunroll.stabilization.flowlock import Maps, half_grid, render
from vunroll.stabilization.metrics import observed


def untrusted_masks(flow, n_pairs, max_fraction=0.35, max_jump=0.2, window=2):
    """Pairs whose character mask is too large or jumps from its neighbours (iris-out, title card).

    Evaluation only: there the photometric metric uses no character exclusion.
    """
    frac = np.array([flow.pair(n)["characters"].mean() for n in range(n_pairs)])
    med = [np.median(frac[max(0, n - window) : n + window + 1]) for n in range(n_pairs)]
    return {n for n in range(n_pairs) if frac[n] > max_fraction or abs(frac[n] - med[n]) > max_jump}


def summarize(rows, names, groups):
    summary = {}
    for group, (a, b) in groups.items():
        for kind, flag in (("all", None), ("accepted", True), ("rejected", False)):
            g = [r for r in rows if a <= r["pair"] < b and flag in (None, r["affine_accepted"])]
            for metric in ("ncc", "photo", "flow"):
                gm = [r for r in g if metric in r]
                if gm:
                    summary.setdefault(f"{group}/{kind}", {})[metric] = {
                        "pairs": len(gm),
                        **{s: float(np.median([r[metric][s] for r in gm])) for s in names},
                    }
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--stage", nargs=3, action="append", required=True, metavar=("NAME", "TRANSFORMS", "FIELDS")
    )
    ap.add_argument("--frames", default="data/frames/gtfree_borderlock")
    ap.add_argument("--source", help="(padded) frames to render from; default --frames")
    ap.add_argument("--flow", default="data/flow/gtfree_borderlock")
    ap.add_argument(
        "--accepted",
        default="results/stabilized_ncc_locked/transforms.npz",
        help="npz with Andreas' 'valid_pairs' (affine NCC accepted/rejected)",
    )
    ap.add_argument(
        "--plan",
        default="results/flow_stabilization/plan.json",
        help="flowlock plan.json: shot cuts",
    )
    ap.add_argument("--split", default="configs/benchmark_split.json")
    ap.add_argument("--pairs", default="0:227")
    ap.add_argument("--grids", default="")
    ap.add_argument("--out", default="results/compare.json")
    args = ap.parse_args()

    frames, flow = load_frames(args.frames), load_flow(args.flow)
    source = load_frames(args.source or args.frames)
    pad = (source.meta.get("pad", {}).get("y", 0), source.meta.get("pad", {}).get("x", 0))
    shape = frames.shape[1:]
    stages = {name: Maps.load(t, f, shape) for name, t, f in args.stage}
    accepted = np.load(args.accepted)["valid_pairs"]
    h, w = shape
    interior = np.zeros(shape, bool)
    interior[int(0.08 * h) : -int(0.08 * h), int(0.08 * w) : -int(0.08 * w)] = True
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    plan = json.loads(Path(args.plan).read_text())
    cuts, no_mask = set(plan["cuts_after"]), untrusted_masks(flow, len(frames) - 1)
    groups = {k: tuple(v["frames"]) for k, v in json.loads(Path(args.split).read_text())["groups"].items()}
    grids = {int(g) for g in args.grids.split(",") if g}
    start, stop = map(int, args.pairs.split(":"))
    rows = []
    for n in range(start, stop):
        if n in cuts:
            continue
        pair = flow.pair(n)
        chars = cv2.resize(pair["characters"].astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
        if n in no_mask:
            chars[:] = 0
        points, (i, j) = half_grid(pair["reliable"].shape, 4)
        keep = pair["reliable"][i, j]
        points, f = points[:, keep], pair["flow"][:, i, j][:, keep].astype(float)
        anchors, diffs, masks, row = {}, {}, {}, {"pair": n, "affine_accepted": bool(accepted[n]), "area": {}}
        residuals, residual_ok, images = {}, {}, {}
        for name, maps in stages.items():
            out = []
            for k in (n, n + 1):
                coords = maps.coords(k)
                image, valid = render(source.frame(k), coords, pad)
                moving = map_coordinates(chars, coords, order=0, mode="constant") > 0.5
                out.append((image, valid, moving))
            (i0, v0, c0), (i1, v1, c1) = out
            images[name] = (i0, i1)
            anchors[name] = observed(i0, i1, c0 | c1 | ~v0 | ~v1)
            lo, hi = np.percentile(i0[v0], [1, 99])
            diffs[name] = np.abs(gaussian_filter(i1, 2) - gaussian_filter(i0, 2)) / (hi - lo)
            masks[name] = interior & v0 & v1 & ~cv2.dilate((c0 | c1).astype(np.uint8), disk).astype(bool)
            residuals[name], residual_ok[name] = flow_residual(
                points, f, maps.backward_map(n), maps.backward_map(n + 1), shape
            )
            row["area"][name] = float(v1.mean())
        common = set.intersection(*(set(a) for a in anchors.values()))
        if len(common) >= 10:
            row["ncc"] = {
                s: float(np.median([np.linalg.norm(anchors[s][q]) for q in common])) for s in stages
            }
        both = np.logical_and.reduce(list(masks.values()))
        if both.sum() > 20000:
            row["photo"] = {s: float(np.median(diffs[s][both])) for s in stages}
        ok = np.logical_and.reduce(list(residual_ok.values()))
        if ok.sum() >= 200:
            row["flow"] = {s: float(np.median(np.hypot(*residuals[s][:, ok]))) for s in stages}
        rows.append(row)
        if n in grids:
            write_grid(Path(args.out).with_name(f"pair_{n:03d}_grid.png"), images, diffs)
    result = {
        "stages": [s[0] for s in args.stage],
        "summary": summarize(rows, list(stages), groups),
        "pairs": rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(json.dumps(result["summary"], indent=1))


def write_grid(path, images, diffs, scale=0.4):
    """Rows = stages; columns = frame n, frame n+1, |difference| (shared colour scale)."""
    vmax = max(np.percentile(d, 99) for d in diffs.values())
    rows = []
    for name, (i0, i1) in images.items():
        lo, hi = np.percentile(i0, [1, 99])
        gray = [
            cv2.cvtColor((np.clip((x - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
            for x in (i0, i1)
        ]
        heat = cv2.applyColorMap(
            (np.clip(diffs[name] / vmax, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO
        )[:, :, ::-1]
        row = np.concatenate(gray + [heat], axis=1)
        cv2.putText(row, name, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 60, 60), 4)
        rows.append(cv2.resize(row, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
    Image.fromarray(np.concatenate(rows)).save(path)


if __name__ == "__main__":
    main()
