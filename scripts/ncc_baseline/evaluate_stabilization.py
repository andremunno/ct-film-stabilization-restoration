"""Reproducible synthetic accuracy and held-out, ground-truth-free NCC audit.

Validation NCC uses a different grid (offset13,17; step80) from fitting(step64).
Motion is a background re-registration proxy, never a ground-truth error.
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from vunroll.io.flow import load_flow
from vunroll.io.frames import load_frames
from vunroll.stabilization.metrics import observed, summarize_pairs
from vunroll.stabilization.ncc_baseline.ncc import NCCConfig, estimate_pair, warp_frame
from vunroll.synthetic.warps import WarpParams, make_pair


def synthetic():
    rng = np.random.default_rng(37)
    base = gaussian_filter(rng.random((384, 480)), 2.0)
    base = ((base - base.min()) / np.ptp(base)).astype(np.float32)
    cfg = NCCConfig(patch_size=48, search_radius=12, step=32, sigma=1.5, min_patches=10, ransac_threshold=1.0)
    result = {}
    for name, extras in [
        ("affine", {}),
        (
            "photometric_objects",
            dict(
                gain_rms=0.03,
                offset_rms=0.01,
                noise_std=0.01,
                n_objects=2,
                object_radius=(35, 65),
                object_shift=(12, 20),
            ),
        ),
    ]:
        params = WarpParams(
            components=("affine", "objects"),
            max_shift=3,
            max_rot_deg=0.3,
            max_scale=0.005,
            max_shear=0.003,
            gain_rms=0,
            offset_rms=0,
            noise_std=0.002,
            **{},
        )
        for key, value in extras.items():
            setattr(params, key, value)
        medians, failures, supports = [], [], []
        for seed in range(20):
            a, b, gt, valid, objects = make_pair(base, params, seed, return_objects=True)
            fit = estimate_pair(a, b, cfg, exclude_mask=objects)
            if not fit.valid:
                failures.append(seed)
                continue
            yy, xx = np.indices(a.shape)
            pts = np.stack([yy, xx], -1)
            pred = pts @ (fit.transform[:2, :2] - np.eye(2)).T + fit.transform[:2, 2]
            e = np.linalg.norm(pred - np.moveaxis(gt, 0, -1), axis=-1)
            medians.append(float(np.median(e[valid & ~objects])))
            supports.append(int(fit.inliers.sum()))
        result[name] = {
            "seeds": 20,
            "accepted": len(medians),
            "failed_seeds": failures,
            "median_of_pair_background_epe_medians_px": float(np.median(medians)) if medians else None,
            "p95_of_pair_background_epe_medians_px": float(np.percentile(medians, 95)) if medians else None,
            "median_inlier_count": float(np.median(supports)) if supports else None,
        }
    return {
        "provenance": "procedural seeded texture, not CT frames; known synthetic affine ground truth",
        "ncc": asdict(cfg),
        "scenarios": result,
    }


def real(args):
    fs = load_frames(args.frames)
    stabil = load_frames(args.stabilized)
    fl = load_flow(args.flow)
    valid = np.load(Path(args.stabilized) / "valid_masks.npy", mmap_mode="r")
    z = np.load(Path(args.stabilized) / "transforms.npz")
    corrections = z["output_to_input"]
    source = z["source_frames"]
    local = {int(n): i for i, n in enumerate(source)}
    diagnostics = json.loads((Path(args.stabilized) / "diagnostics.json").read_text())
    baseline = load_frames(args.baseline_stabilized) if args.baseline_stabilized else None
    if baseline is not None:
        baseline_masks = np.load(Path(args.baseline_stabilized) / "valid_masks.npy", mmap_mode="r")
        baseline_z = np.load(Path(args.baseline_stabilized) / "transforms.npz")
        if not np.array_equal(source, baseline_z["source_frames"]):
            raise ValueError("baseline and current output must have the same source frames")
        if not np.array_equal(z["valid_pairs"], baseline_z["valid_pairs"]):
            raise ValueError("baseline comparison requires identical accepted/rejected pairs")
        if not np.array_equal(z["pair_transforms"], baseline_z["pair_transforms"]):
            raise ValueError("baseline comparison requires identical raw pair transforms")
    records = []
    for n in range(130, 199):
        i, j = local[n], local[n + 1]
        a, b = fs.pair(n)
        sa, sb = stabil.frame(i), stabil.frame(j)
        chars = cv2.resize(
            fl.pair(n)["characters"].astype(np.uint8),
            (a.shape[1], a.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
        raw = observed(a, b, chars)
        ca, _ = warp_frame(chars, corrections[i], order=0)
        cb, _ = warp_frame(chars, corrections[j], order=0)
        excluded = (ca > 0.5) | (cb > 0.5) | ~valid[i] | ~valid[j]
        after = observed(sa, sb, excluded)
        common = sorted(raw.keys() & after.keys())
        row = {
            "pair": n,
            "raw_patches": len(raw),
            "stabilized_patches": len(after),
            "matched_anchors": len(common),
            "production_pair_valid": bool(z["valid_pairs"][i]),
        }
        if len(common) >= 10:
            before = np.array([raw[k] for k in common])
            post = np.array([after[k] for k in common])
            row.update(
                raw_median_displacement_px=float(np.median(np.linalg.norm(before, axis=1))),
                stabilized_median_displacement_px=float(np.median(np.linalg.norm(post, axis=1))),
                raw_median_shift_dy_dx=np.median(before, axis=0).tolist(),
                stabilized_median_shift_dy_dx=np.median(post, axis=0).tolist(),
            )
        if baseline is not None:
            old_c = baseline_z["output_to_input"]
            old_ca, _ = warp_frame(chars, old_c[i], order=0)
            old_cb, _ = warp_frame(chars, old_c[j], order=0)
            old_excluded = (old_ca > 0.5) | (old_cb > 0.5) | ~baseline_masks[i] | ~baseline_masks[j]
            old = observed(baseline.frame(i), baseline.frame(j), old_excluded)
            triple = sorted(raw.keys() & after.keys() & old.keys())
            row["comparison_matched_anchors"] = len(triple)
            if len(triple) >= 10:
                row["comparison"] = {
                    label: float(np.median([np.linalg.norm(values[k]) for k in triple]))
                    for label, values in [("raw_px", raw), ("baseline_px", old), ("current_px", after)]
                }
        records.append(row)
        print(json.dumps(row), flush=True)
    ok = [r for r in records if "raw_median_displacement_px" in r]
    summary = {
        "provenance": "real CT frames130..199; pairs130..198; no ground-truth stability reference",
        "validation_ncc": "P96 R24 sig4 step80, grid offset(y13,x17); >=10 common valid masked anchors per pair; production step64",
        "pairs_total": 69,
        "pairs_evaluable": len(ok),
        "production_pairs_accepted": sum(r["production_pair_valid"] for r in records),
        "unevaluable_pairs": [r["pair"] for r in records if "raw_median_displacement_px" not in r],
    }
    summary["stabilized_output"] = str(args.stabilized)
    summary["target_mode"] = diagnostics.get("target_mode", "smoothed")
    summary["trajectory_sigma"] = diagnostics["config"]["trajectory_sigma"]
    summary["ncc_image_sigma"] = diagnostics["config"]["ncc"]["sigma"]
    if ok:
        before = np.array([r["raw_median_displacement_px"] for r in ok])
        after = np.array([r["stabilized_median_displacement_px"] for r in ok])
        summary.update(
            raw_median_of_pair_medians_px=float(np.median(before)),
            stabilized_median_of_pair_medians_px=float(np.median(after)),
            median_paired_change_px=float(np.median(after - before)),
            pairs_improved=int((after < before).sum()),
            median_matched_anchors=float(np.median([r["matched_anchors"] for r in ok])),
        )
        for label, flag in [("accepted", True), ("failed", False)]:
            subset = [r for r in ok if r["production_pair_valid"] == flag]
            if subset:
                summary[label] = {
                    "pairs": len(subset),
                    "before_px": float(np.median([r["raw_median_displacement_px"] for r in subset])),
                    "after_px": float(np.median([r["stabilized_median_displacement_px"] for r in subset])),
                }
    h, w = fs.shape[1:]
    corners = np.array([[0, 0, 1], [0, w - 1, 1], [h - 1, 0, 1], [h - 1, w - 1, 1]])

    def boundary_stats(matrices):
        jumps = [
            float(
                np.max(np.linalg.norm(corners @ (matrices[local[n + 1]] - matrices[local[n]])[:2].T, axis=1))
            )
            for n in range(130, 199)
            if not z["valid_pairs"][local[n]]
        ]
        return {
            "rejected_pairs": len(jumps),
            "median_corner_correction_jump_px": float(np.median(jumps)) if jumps else None,
            "max_corner_correction_jump_px": max(jumps) if jumps else None,
        }

    summary["rejected_boundary_corrections"] = boundary_stats(corrections)

    def model_residuals(matrices):
        errors = []
        for n in range(130, 199):
            i, j = local[n], local[n + 1]
            if z["valid_pairs"][i]:
                mapping = np.linalg.solve(matrices[j], z["pair_transforms"][i] @ matrices[i])
                errors.append(float(np.max(np.linalg.norm(corners @ mapping[:2].T - corners[:, :2], axis=1))))
        return {
            "accepted_pairs": len(errors),
            "median_max_corner_displacement_px": float(np.median(errors)) if errors else None,
            "max_corner_displacement_px": max(errors) if errors else None,
            "meaning": "predicted stabilized motion under the fitted affine model, not measured image error",
        }

    summary["accepted_affine_model_residual"] = model_residuals(corrections)
    if baseline is not None:
        summary["baseline_accepted_affine_model_residual"] = model_residuals(baseline_z["output_to_input"])
        summary["baseline_rejected_boundary_corrections"] = boundary_stats(baseline_z["output_to_input"])
        comparison = [r for r in records if "comparison" in r]
        summary["matched_baseline_comparison"] = {
            "baseline": str(args.baseline_stabilized),
            "pairs": len(comparison),
        }
        scores = [
            {**r["comparison"], "production_pair_valid": r["production_pair_valid"]} for r in comparison
        ]
        summary["matched_baseline_comparison"].update(
            summarize_pairs(
                scores, keys=("raw_px", "baseline_px", "current_px"), flag_key="production_pair_valid"
            )
        )
    return {"summary": summary, "pairs": records}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--frames", default="data/frames/gtfree_borderlock")
    ap.add_argument("--flow", default="data/flow/gtfree_borderlock")
    ap.add_argument("--stabilized", default="results/stabilized_ncc_continuous")
    ap.add_argument(
        "--baseline-stabilized",
        help="Optional previous output; compare raw/baseline/current on identical anchors",
    )
    args = ap.parse_args()
    start = time.perf_counter()
    result = {"synthetic": synthetic()}
    if args.real:
        result["real"] = real(args)
    result["seconds"] = time.perf_counter() - start
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result.get("real", {}).get("summary", result["synthetic"]), indent=2), flush=True)


if __name__ == "__main__":
    main()
