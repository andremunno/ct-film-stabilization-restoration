"""Attenuate slow rotation after non-rigid recovery; export and compare incrementally."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from numpy.lib.format import open_memmap

from vunroll.flow.patch_ncc import filter_excluded, patch_shifts
from vunroll.io.flow import load_flow
from vunroll.io.frames import load_frames
from vunroll.stabilization.fields import compose_affine_field, sample
from vunroll.stabilization.metrics import observed, summarize_pairs
from vunroll.stabilization.ncc_baseline.ncc import NCCConfig, estimate_pair, fit_affine, warp_frame
from vunroll.stabilization.ncc_baseline.tilt import (
    compose_rotation_field,
    orientation_trend,
    rotation_about_center,
    rotation_angle,
)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", default="results/stabilized_ncc_recovery_full")
    ap.add_argument("--out", default="results/stabilized_ncc_tilt_full")
    ap.add_argument("--config", default="configs/ncc_baseline/tilt.json")
    ap.add_argument(
        "--diagnose", action="store_true", help="Development orientation graph only; no exported stacks"
    )
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    out = Path(args.out)
    if out.exists():
        raise ValueError("Output exists; preserve previous results")
    basepath = Path(args.baseline)
    base = load_frames(basepath)
    source = load_frames("data/frames/gtfree_borderlock")
    if base.meta["stabilization"]["source_frames"] != [0, 228]:
        raise ValueError("Full-roll baseline required")
    fields = np.load(basepath / "local_fields.npy", mmap_mode="r")
    valid = np.load(basepath / "valid_masks.npy", mmap_mode="r")
    affine = np.load("results/stabilized_ncc_locked/transforms.npz")
    flow = load_flow("data/flow/gtfree_borderlock")
    if cfg["downsample"] != 2:
        raise ValueError("This calibrated configuration requires downsample=2")
    out.mkdir(parents=True)
    h, w = base.shape[1:]
    smallshape = ((w + 1) // 2, (h + 1) // 2)

    def character_mask(n):
        if n >= 205:
            return np.zeros((h, w), bool)
        chars = cv2.resize(
            flow.pair(min(n, 226))["characters"].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
        )
        return (
            sample(warp_frame(chars, affine["output_to_input"][n], order=0)[0], fields[n], order=0)[0] > 0.5
        )

    cache_stop = 130 if args.diagnose else 200
    images = []
    masks = []
    for n in range(cache_stop):
        images.append(cv2.resize(base.frame(n), smallshape, interpolation=cv2.INTER_AREA))
        masks.append(
            cv2.resize(
                (character_mask(n) | ~valid[n]).astype(np.uint8), smallshape, interpolation=cv2.INTER_NEAREST
            )
            > 0
        )
        if n % 50 == 0:
            print(json.dumps({"cached_frame": n}), flush=True)
    ncc = NCCConfig(**cfg["ncc"])
    angles = np.zeros(228)
    edge_records = []
    scene_records = []
    for start, stop in [(0, 130), (130, 200)]:
        if start >= cache_stop or start not in cfg["enabled_scene_starts"]:
            continue
        edges = []
        covered = set()
        for lag in cfg["lags"]:
            for n in range(start, stop - lag):
                fit = estimate_pair(images[n], images[n + lag], ncc, masks[n] | masks[n + lag])
                angle = rotation_angle(fit.transform)
                ok = fit.status == "affine" and abs(angle) <= cfg["max_edge_angle_deg"]
                edge_records.append(
                    dict(
                        start=n,
                        stop=n + lag,
                        status=fit.status,
                        accepted=bool(ok),
                        patches=len(fit.patches),
                        inliers=int(fit.inliers.sum()),
                        angle_deg=angle if ok else None,
                    )
                )
                if ok:
                    edges.append((n - start, n + lag - start, angle, min(1.0, fit.inliers.sum() / 50)))
                    covered.update([n, n + lag])
            print(
                json.dumps(
                    {"scene": start, "lag": lag, "accepted_edges": len(edges), "covered_frames": len(covered)}
                ),
                flush=True,
            )
        supported = len(covered) / (stop - start) >= cfg["minimum_covered_fraction"] and len(edges) >= 10
        if supported:
            angles[start:stop] = orientation_trend(stop - start, edges, **cfg["trend"])
        scene_records.append(
            dict(
                start=start,
                stop=stop,
                accepted_edges=len(edges),
                covered_frames=len(covered),
                supported=bool(supported),
                correction_min_deg=float(angles[start:stop].min()),
                correction_max_deg=float(angles[start:stop].max()),
            )
        )
    rotations = np.stack([rotation_about_center(a, (h, w)) for a in angles])
    result = dict(
        baseline=args.baseline,
        settings=cfg,
        scenes=scene_records,
        orientation_edges=edge_records,
        correction_degrees=angles.tolist(),
    )
    (out / "diagnostics.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(
        out / "post_transforms.npz",
        output_to_baseline=rotations,
        angle_degrees=angles,
        source_frames=np.arange(228),
    )
    if args.diagnose:
        print(json.dumps(scene_records), flush=True)
        return
    frames = open_memmap(out / "frames_uint16.npy", mode="w+", dtype=np.uint16, shape=base.shape)
    validity = open_memmap(out / "valid_masks.npy", mode="w+", dtype=bool, shape=base.shape)
    for n in range(228):
        if angles[n] == 0:
            frames[n] = base.raw[n]
            validity[n] = valid[n]
            continue
        combined = compose_rotation_field(rotations[n], fields[n])
        rawfield = compose_affine_field(affine["output_to_input"][n], combined)
        image, support = sample(source.frame(n), rawfield)
        oldvalid, inside = warp_frame(valid[n], rotations[n], order=0)
        support &= inside & (oldvalid > 0.5)
        image[~support] = 0
        frames[n] = np.clip(np.rint(image / source.scale), 0, 65535).astype(np.uint16)
        validity[n] = support
    frames.flush()
    validity.flush()
    meta = dict(base.meta)
    meta["stabilization"] = {
        "method": "nonrigid_recovery_plus_slow_rotation",
        "source_frames": [0, 228],
        "baseline": args.baseline,
        "post_transforms": "post_transforms.npz",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    current = load_frames(out)
    after = []
    after_masks = []
    for n in range(200):
        after.append(cv2.resize(current.frame(n), smallshape, interpolation=cv2.INTER_AREA))
        m = warp_frame(character_mask(n), rotations[n], order=0)[0] > 0.5
        after_masks.append(
            cv2.resize((m | ~validity[n]).astype(np.uint8), smallshape, interpolation=cv2.INTER_NEAREST) > 0
        )
    # Independent spacing, patch size, offset and longer lag than production.
    vc = NCCConfig(
        patch_size=56,
        search_radius=40,
        step=40,
        sigma=2.5,
        min_patches=10,
        ransac_threshold=2.5,
        min_inlier_fraction=0.4,
        max_linear_deviation=0.1,
        max_corner_displacement=80,
    )

    def validation_rows(a, b, mask):
        rows = patch_shifts(
            a[7:, 9:], b[7:, 9:], vc.patch_size, vc.search_radius, vc.step, vc.sigma, peak=vc.peak
        )
        rows[:, 2:] += [7, 9]
        rows = filter_excluded(rows, mask, vc.patch_size // 2 + vc.search_radius)
        return {(int(y), int(x)): (dy, dx, y, x) for dy, dx, y, x in rows}

    angular = []
    lag = cfg["validation_lag"]
    for start, stop in [(0, 130), (130, 200)]:
        for n in range(start, stop - lag):
            old = validation_rows(images[n], images[n + lag], masks[n] | masks[n + lag])
            new = validation_rows(after[n], after[n + lag], after_masks[n] | after_masks[n + lag])
            common = sorted(old.keys() & new.keys())
            row = {"start": n, "stop": n + lag, "anchors": len(common)}
            if len(common) >= 10:
                oldfit = fit_affine(np.array([old[k] for k in common]), images[n].shape, vc)
                newfit = fit_affine(np.array([new[k] for k in common]), images[n].shape, vc)
                if oldfit.status == newfit.status == "affine":
                    row.update(
                        baseline_deg=rotation_angle(oldfit.transform),
                        current_deg=rotation_angle(newfit.transform),
                    )
            angular.append(row)
    adjacent = []
    for n in range(130, 199):
        ma, mb = character_mask(n), character_mask(n + 1)
        old = observed(base.frame(n), base.frame(n + 1), ma | mb | ~valid[n] | ~valid[n + 1])
        new = observed(
            current.frame(n),
            current.frame(n + 1),
            (warp_frame(ma, rotations[n], order=0)[0] > 0.5)
            | (warp_frame(mb, rotations[n + 1], order=0)[0] > 0.5)
            | ~validity[n]
            | ~validity[n + 1],
        )
        common = sorted(old.keys() & new.keys())
        row = dict(pair=n, affine_accepted=bool(affine["valid_pairs"][n]), anchors=len(common))
        if len(common) >= 10:
            row.update(
                baseline_px=float(np.median([np.linalg.norm(old[k]) for k in common])),
                current_px=float(np.median([np.linalg.norm(new[k]) for k in common])),
            )
        adjacent.append(row)
    result["angular_validation"] = {
        "lag_frames": lag,
        "ncc": asdict(vc),
        "offset_yx": [7, 9],
        "pairs": angular,
        "splits": {},
    }
    for label, start, stop in [("adapt", 0, 130), ("held_out", 130, 200)]:
        selected = [
            row for row in angular if start <= row["start"] and row["stop"] < stop and "baseline_deg" in row
        ]
        summary = {"evaluable_pairs": len(selected), "possible_pairs": stop - start - lag}
        for key in ("baseline_deg", "current_deg"):
            values = np.array([row[key] for row in selected])
            summary[key] = {
                "median_absolute": float(np.median(abs(values))) if len(values) else None,
                "rms": float(np.sqrt(np.mean(values**2))) if len(values) else None,
            }
        result["angular_validation"]["splits"][label] = summary
    result["adjacent_held_out"] = {
        "summary": summarize_pairs(adjacent, keys=("baseline_px", "current_px")),
        "pairs": adjacent,
    }
    result["valid_area_held_out"] = {
        "baseline_mean": float(valid[130:200].mean()),
        "current_mean": float(validity[130:200].mean()),
        "baseline_min": float(valid[130:200].mean(axis=(1, 2)).min()),
        "current_min": float(validity[130:200].mean(axis=(1, 2)).min()),
    }
    (out / "evaluation.json").write_text(json.dumps(result, indent=2))
    print(
        json.dumps(
            {
                "angular": result["angular_validation"]["splits"],
                "adjacent": result["adjacent_held_out"]["summary"],
                "valid_area": result["valid_area_held_out"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
