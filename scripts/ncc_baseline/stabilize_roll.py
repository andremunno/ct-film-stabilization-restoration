"""Estimate NCC affine motion and write uint16 temporally stabilised frames.

Example: python scripts/ncc_baseline/stabilize_roll.py --frames data/frames/gtfree_borderlock \
    --flow data/flow/gtfree_borderlock --out results/stabilized_ncc_continuous
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from numpy.lib.format import open_memmap

from vunroll.io.flow import load_flow
from vunroll.io.frames import load_frames
from vunroll.stabilization.ncc_baseline.ncc import NCCConfig, build_trajectory, estimate_pair, warp_frame

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "ncc_baseline" / "ncc.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", default="data/frames/gtfree_borderlock")
    ap.add_argument("--flow", help="Optional precomputed flow directory; use character masks only")
    ap.add_argument("--out", required=True, help="New or empty output directory")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument(
        "--target-mode",
        choices=("smoothed", "locked"),
        help="Override config target: preserve slow motion or compensate all accepted affine motion",
    )
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, help="Exclusive frame stop")
    ap.add_argument(
        "--estimate-only", action="store_true", help="Save transforms/diagnostics without rendering frames"
    )
    args = ap.parse_args()
    settings = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    settings["target_mode"] = args.target_mode or settings.get("target_mode", "smoothed")
    if settings["target_mode"] == "locked":
        settings["trajectory_sigma"] = 0.0  # record the effective temporal filter setting
    cfg = NCCConfig(**settings["ncc"])
    fs = load_frames(args.frames)
    stop = len(fs) if args.stop is None else args.stop
    if not 0 <= args.start < stop <= len(fs):
        ap.error("require 0 <= start < stop <= number of frames")
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        ap.error("output directory must be empty (existing results are preserved)")
    flow = load_flow(args.flow) if args.flow else None
    out.mkdir(parents=True, exist_ok=True)
    count = stop - args.start
    matrices = np.repeat(np.eye(3)[None], max(0, count - 1), axis=0)
    valid = np.zeros(max(0, count - 1), bool)
    cut_set = set(settings["scene_cuts_after"])
    cuts = [i - args.start for i in cut_set if args.start <= i < stop - 1]
    rows = []
    for local, n in enumerate(range(args.start, stop - 1)):
        if n in cut_set:
            rows.append(
                {"pair": n, "status": "scene_cut", "patches": 0, "inliers": 0, "median_residual_px": None}
            )
            continue
        a, b = fs.pair(n)
        mask, mask_used = None, False
        if flow is not None and n < settings["ignore_character_masks_from_pair"]:
            try:
                small = flow.pair(n)["characters"]
                mask = cv2.resize(
                    small.astype(np.uint8), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST
                ).astype(bool)
                mask_used = True
            except KeyError:
                raise ValueError(f"flow character mask missing for pair {n}") from None
        fit = estimate_pair(a, b, cfg, exclude_mask=mask)
        matrices[local] = fit.transform
        valid[local] = fit.valid
        rows.append(
            {
                "pair": n,
                "status": fit.status,
                "patches": len(fit.patches),
                "inliers": int(fit.inliers.sum()),
                "character_mask_used": mask_used,
                "median_residual_px": (
                    float(np.median(fit.residuals[fit.inliers])) if fit.inliers.any() else None
                ),
            }
        )
        print(f"pair {n}: {fit.status}, {fit.inliers.sum()}/{len(fit.patches)} patches", flush=True)
    policy = settings.get("rejected_pair_handling", "continuous")
    paths, smooth, corrections = build_trajectory(
        matrices,
        sigma=settings["trajectory_sigma"],
        cuts_after=cuts,
        valid=valid,
        rejected_pair_handling=policy,
        target_mode=settings["target_mode"],
    )
    np.savez_compressed(
        out / "transforms.npz",
        pair_transforms=matrices,
        valid_pairs=valid,
        paths=paths,
        target_paths=smooth,
        output_to_input=corrections,
        source_frames=np.arange(args.start, stop),
    )
    diagnostics = {
        "source": str(Path(args.frames).resolve()),
        "source_frame_range": [args.start, stop],
        "config": {**settings, "ncc": asdict(cfg)},
        "pairs": rows,
        "accepted_pairs": int(valid.sum()),
        "failed_pairs": int(sum(r["status"] not in ("affine", "translation", "scene_cut") for r in rows)),
        "scene_cuts_skipped": len(cuts),
        "rejected_pair_handling": policy,
        "target_mode": settings["target_mode"],
        "coordinate_convention": "homogeneous (y,x); output_to_input matrices for backward sampling",
    }
    if not args.estimate_only:
        # Preserve original uint16 quantisation and scale; resample original data once.
        h, w = fs.shape[1:]
        stack = open_memmap(out / "frames_uint16.npy", mode="w+", dtype=np.uint16, shape=(count, h, w))
        masks = open_memmap(out / "valid_masks.npy", mode="w+", dtype=np.bool_, shape=(count, h, w))
        fractions = []
        if fs.scale <= 0:
            raise ValueError("frame scale must be positive")
        for i in range(count):
            image, support = warp_frame(fs.frame(args.start + i), corrections[i])
            stack[i] = np.clip(np.rint(image / fs.scale), 0, 65535).astype(np.uint16)
            masks[i] = support
            fractions.append(float(support.mean()))
        stack.flush()
        masks.flush()
        meta = {
            **fs.meta,
            "stack": "frames_uint16.npy",
            "shape": [count, h, w],
            "scale": fs.scale,
            "stabilization": {
                "method": "patch_ncc_affine",
                "source": str(Path(args.frames).resolve()),
                "source_frames": [args.start, stop],
                "valid_masks": "valid_masks.npy",
                "transforms": "transforms.npz",
                "target_mode": settings["target_mode"],
            },
        }
        if "frames" in fs.meta:
            # Geometry entries remain source provenance; index is output-local.
            meta["frames"] = [
                {**entry, "index": i, "source_index": entry.get("index", args.start + i)}
                for i, entry in enumerate(fs.meta["frames"][args.start : stop])
            ]
        meta["description"] = "NCC affine stabilised uint16 frames; source geometry retained as provenance."
        (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        diagnostics["valid_fraction_min"] = min(fractions)
        diagnostics["valid_fraction_mean"] = float(np.mean(fractions))
    (out / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    print(
        f"Saved {count} frames' transforms; accepted {valid.sum()}/{len(valid) - len(cuts)} "
        f"within-scene pair estimates ({len(cuts)} cuts skipped) to {out}"
    )


if __name__ == "__main__":
    main()
