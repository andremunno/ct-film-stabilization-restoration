"""Nonrigid refinement, optional rejected-pair recovery, and matched evaluation."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from numpy.lib.format import open_memmap

from vunroll.io.flow import load_flow
from vunroll.io.frames import load_frames
from vunroll.stabilization.fields import compose_affine_field, sample
from vunroll.stabilization.metrics import observed, summarize_pairs
from vunroll.stabilization.ncc_baseline.ncc import warp_frame
from vunroll.stabilization.ncc_baseline.nonrigid import estimate_local, recover_rejected


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", type=int, default=130)
    ap.add_argument("--stop", type=int, default=200)
    ap.add_argument("--out", default="results/stabilized_ncc_nonrigid")
    ap.add_argument("--recover-rejected", action="store_true")
    ap.add_argument("--baseline", help="Previous nonrigid output for matched comparison")
    args = ap.parse_args()
    recovery = json.loads(Path("configs/ncc_baseline/recovery.json").read_text(encoding="utf-8-sig"))
    config = json.loads(Path("configs/ncc_baseline/nonrigid.json").read_text(encoding="utf-8-sig"))
    out = Path(args.out)
    if out.exists():
        raise ValueError("Output exists; preserve previous results")
    fs = load_frames("data/frames/gtfree_borderlock")
    locked = load_frames("results/stabilized_ncc_locked")
    fl = load_flow("data/flow/gtfree_borderlock")
    z = np.load("results/stabilized_ncc_locked/transforms.npz")
    masks = np.load("results/stabilized_ncc_locked/valid_masks.npy", mmap_mode="r")
    if not 0 <= args.start < args.stop <= len(fs):
        raise ValueError("Invalid frame range")
    count = args.stop - args.start
    h, w = fs.shape[1:]
    baseline = load_frames(args.baseline) if args.baseline else None
    if baseline is not None:
        baseline_start = baseline.meta["stabilization"]["source_frames"][0]
        baseline_masks = np.load(Path(args.baseline) / "valid_masks.npy", mmap_mode="r")
        baseline_fields = np.load(Path(args.baseline) / "local_fields.npy", mmap_mode="r")
    if baseline is not None and not baseline_start <= args.start < args.stop <= baseline_start + len(
        baseline
    ):
        raise ValueError("Baseline does not cover requested source frames")
    out.mkdir(parents=True)
    frames = open_memmap(out / "frames_uint16.npy", mode="w+", dtype=np.uint16, shape=(count, h, w))
    validity = open_memmap(out / "valid_masks.npy", mode="w+", dtype=bool, shape=(count, h, w))
    fields = open_memmap(out / "local_fields.npy", mode="w+", dtype=np.float32, shape=(count, 2, h, w))
    frames[0] = locked.raw[args.start]
    validity[0] = masks[args.start]
    fields[0] = 0
    records = []
    for n in range(args.start, args.stop - 1):
        i = n - args.start
        if n in (129, 199, 216):
            frames[i + 1] = locked.raw[n + 1]
            validity[i + 1] = masks[n + 1]
            fields[i + 1] = 0
            records.append(
                dict(pair=n, affine_accepted=False, local_accepted=False, scene_cut=True, anchors=0)
            )
            continue
        prev = frames[i].astype(np.float32) * fs.scale
        moving = locked.frame(n + 1)
        chars = (
            cv2.resize(fl.pair(n)["characters"].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            if n < 205
            else np.zeros((h, w), np.uint8)
        )
        ca, _ = warp_frame(chars, z["output_to_input"][n], order=0)
        cb, _ = warp_frame(chars, z["output_to_input"][n + 1], order=0)
        original_ca = ca.copy()
        ca, _ = sample(ca, fields[i], order=0)
        excluded = (ca > 0.5) | (cb > 0.5) | ~validity[i] | ~masks[n + 1]
        # Once recovery can add offsets, estimate small subsequent updates in
        # carried coordinates too, so accepted links do not erase those offsets.
        if z["valid_pairs"][n] and args.recover_rejected:
            incremental = {
                **config,
                "consensus_px": recovery["consensus_px"],
                "max_total_shift": recovery["max_total_shift"],
                "global_translation": False,
            }
            field, ok, count = recover_rejected(prev, moving, excluded, fields[i], incremental)
        elif z["valid_pairs"][n]:
            field, ok, count = estimate_local(prev, moving, excluded, config)
        elif args.recover_rejected and n < 205:
            field, ok, count = recover_rejected(prev, moving, excluded, fields[i], recovery)
        else:
            field, ok, count = fields[i].copy(), False, 0
        if not ok:
            field = fields[i].copy()
        fields[i + 1] = field
        # Compose local output->affine coordinates with affine output->raw map;
        # sample original data once, not the already resampled affine image.
        c = z["output_to_input"][n + 1]
        rawfield = compose_affine_field(c, field)
        image, support = sample(fs.frame(n + 1), rawfield)
        frames[i + 1] = np.clip(np.rint(image / fs.scale), 0, 65535).astype(np.uint16)
        validity[i + 1] = support
        # Compare both movies on common validation grid locations.
        rawmask = (
            (warp_frame(chars, z["output_to_input"][n], order=0)[0] > 0.5)
            | (cb > 0.5)
            | ~masks[n]
            | ~masks[n + 1]
        )
        if baseline is None:
            base = observed(locked.frame(n), moving, rawmask)
        else:
            bi = n - baseline_start
            bca, _ = sample(original_ca, baseline_fields[bi], order=0)
            bcb, _ = sample(cb, baseline_fields[bi + 1], order=0)
            base = observed(
                baseline.frame(bi),
                baseline.frame(bi + 1),
                (bca > 0.5) | (bcb > 0.5) | ~baseline_masks[bi] | ~baseline_masks[bi + 1],
            )
        warped_cb, _ = sample(cb, field, order=0)
        refined = observed(
            prev,
            frames[i + 1].astype(np.float32) * fs.scale,
            (ca > 0.5) | (warped_cb > 0.5) | ~validity[i] | ~support,
        )
        anchors = sorted(base.keys() & refined.keys())
        row = dict(
            pair=n,
            recovery_attempted=bool(args.recover_rejected and not z["valid_pairs"][n] and n < 205),
            affine_accepted=bool(z["valid_pairs"][n]),
            local_accepted=bool(ok),
            fit_patches=count,
            anchors=len(anchors),
        )
        if len(anchors) >= 10:
            row.update(
                baseline_px=float(np.median([np.linalg.norm(base[k]) for k in anchors])),
                nonrigid_px=float(np.median([np.linalg.norm(refined[k]) for k in anchors])),
            )
        records.append(row)
        print(json.dumps(row), flush=True)
    frames.flush()
    validity.flush()
    fields.flush()
    meta = dict(locked.meta)
    meta.update(
        shape=[args.stop - args.start, h, w],
        frames=[
            {**e, "source_index": args.start + i, "index": i}
            for i, e in enumerate(locked.meta["frames"][args.start : args.stop])
        ],
    )
    meta["stabilization"] = {
        "method": "affine_locked_plus_patch_nonrigid",
        "source_frames": [args.start, args.stop],
        "local_fields": "local_fields.npy",
        "recover_rejected": args.recover_rejected,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    summary = summarize_pairs(records)
    summary.update(
        local_accepted=sum(r["local_accepted"] for r in records),
        valid_area_mean=float(validity.mean()),
        valid_area_min=float(validity.mean(axis=(1, 2)).min()),
    )
    result = {
        "baseline": args.baseline or "results/stabilized_ncc_locked",
        "recovery_settings": recovery if args.recover_rejected else None,
        "settings": config,
        "summary": summary,
        "pairs": records,
    }
    result["splits"] = {}
    for label, start, stop in [("adapt", 0, 130), ("held_out", 130, 200), ("dark", 200, 228)]:
        selected = [r for r in records if start <= r["pair"] < stop - 1]
        if not selected:
            continue
        group = summarize_pairs(selected)
        group["recovery_attempted"] = sum(r.get("recovery_attempted", False) for r in selected)
        group["recovery_accepted"] = sum(
            r.get("recovery_attempted", False) and r["local_accepted"] for r in selected
        )
        lo, hi = max(start, args.start) - args.start, min(stop, args.stop) - args.start
        areas = validity[lo:hi].mean(axis=(1, 2))
        group["valid_area_mean"] = float(areas.mean())
        group["valid_area_min"] = float(areas.min())
        if baseline is not None:
            barea = baseline_masks[
                max(start, args.start) - baseline_start : min(stop, args.stop) - baseline_start
            ].mean(axis=(1, 2))
            group["baseline_valid_area_mean"] = float(barea.mean())
            group["baseline_valid_area_min"] = float(barea.min())
        result["splits"][label] = group
    (out / "evaluation.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
