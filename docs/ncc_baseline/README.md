# NCC stabilization stages (baselines)

These are the stages built before flowlock (Andreas Caeyman, November 2026). They are kept as
baselines: flowlock is compared against them, and it reuses two of their parts, `fit_field`
(local-field interpolation, now in `stabilization/fields.py`) and the validation NCC (`metrics.observed`).
The current method is described in [stabilization.md](../stabilization.md).

Code: `src/vunroll/stabilization/ncc_baseline/`, `scripts/ncc_baseline/`, settings in
`configs/ncc_baseline/`, measurements in [metrics/](metrics). Everything here was run on the first strip
(`data/frames/gtfree_borderlock`). The reports of the single stages ([affine](affine.md), [locked](locked.md),
[non-rigid](nonrigid.md), [tilt](tilt.md)) were written when each stage was built; their test counts refer to
that moment.

Order: **affine baseline -> continuous boundaries -> locked affine -> local non-rigid
refinement -> rejected-pair recovery -> slow-tilt experiment**. Each step addresses a
limitation of its predecessor.

## How the NCC stages evolved

All stages use **NCC on image pixels**, with spatial image smoothing before matching. There is no learned latent representation. Patch NCC finds where a background patch appears in another frame and returns its displacement. Character masks from the flow pipeline exclude moving figures from fitting; dense optical-flow vectors do not drive these corrections.

### 1. Affine baseline: explain the frame with one transformation

The first baseline fits a robust affine transformation to patch displacements. One affine map can translate, rotate, stretch and shear the whole frame. Accepted pair maps are composed into a trajectory rather than aligning every new frame independently. A temporally smoothed target trajectory retains gradual motion and removes faster jitter.

The original **v1** policy split the trajectory whenever an estimate failed, then smoothed each reliable segment independently. This avoided treating missing motion as measured motion, but neighboring segments could acquire different corrections. A rejected link could therefore receive an artificial jump in addition to its original motion.

Implementation: [ncc.py](../../src/vunroll/stabilization/ncc_baseline/ncc.py). Production NCC uses 96-pixel patches, radius 24, step 64 and spatial sigma 4. Robust fitting checks agreement, spatial support and plausible geometry; degenerate geometry can fall back to translation. Temporal target sigma is 5 frames.

The directories called `stabilized_ncc` and `stabilized_ncc_v2` are historical trials, not later recommended baselines: the former used initial strict thresholds; v2 was a boundary-projection experiment that enforced continuity but weakened reliable-pair stabilization. The selected lineage continues from v1 to the continuous method below.

### 2. Continuous boundaries: stop adding jumps at rejected links

The continuous method keeps the same accepted pair estimates. It aligns each reliable segment with one constant coordinate transformation so the two frames beside a rejected link receive **identical backward corrections**. It does not stitch across scene cuts.

This removes correction-induced jumps without claiming to know the missing motion. The held-out median corner change in the applied correction fell from **11.3884 pixels to zero**. Background motion at rejected links fell modestly, because their source motion was still unmeasured.

Implementation: `build_trajectory(..., rejected_pair_handling="continuous")`, the default in [ncc.json](../../configs/ncc_baseline/ncc.json). Set the policy to `split` to reproduce v1. See the [affine and continuity report](affine.md) for the alignment equations and historical measurements.

### 3. Locked affine: remove the slow affine target motion too

Continuous mode intentionally retains a slowly moving target. Locked mode replaces that target with a constant one inside each reliable segment. It uses the **same NCC measurements and acceptance decisions**, retains rejected-boundary alignment, and disables temporal Gaussian filtering.

The accepted affine motion is then canceled to numerical precision under the fitted model. Image patches can still move because real deformation is not exactly affine, NCC is imperfect, and characters move. A rejected link still has no new measurement. Setting the smoothing sigma to zero in ordinary smoothed mode is not equivalent to locking: it makes the target follow the measured path and therefore removes the correction.

Implementation: `build_trajectory(..., target_mode="locked")` and [locked.json](../../configs/ncc_baseline/locked.json). Spatial image smoothing for NCC remains enabled. See the [locked-versus-continuous report](locked.md).

### 4. Local non-rigid refinement: correct local deformation

One affine map cannot explain different background regions moving differently. The first non-rigid stage compares the previous refined frame with the next locked-affine frame, then interpolates reliable patch displacements into a smooth local sampling field. Spatial support tapering avoids strong extrapolation, and geometry checks reject folds or excessive deformation. Final rendering composes local and affine maps and samples the original frame once.

This version updates only on affine-accepted links. Rejected pairs and failed local fits carry the previous field unchanged: no correction reset, but no new measurement of their motion. The spatial Gaussian interpolation is not temporal smoothing.

Implementation: `estimate_local` in [nonrigid.py](../../src/vunroll/stabilization/ncc_baseline/nonrigid.py). Parameters and interpolation details are in the [non-rigid method notes](nonrigid.md).

### 5. Rejected-pair recovery: measure motion where affine fitting failed

An affine rejection means insufficient support for that model, not necessarily an absence of useful background matches. Recovery first applies the previous local field to the next locked frame for estimation, then uses a wider NCC search to measure the remaining increment. It requires enough spatially distributed matches, rejects neighbor-inconsistent vectors, and separates shared translation from smooth local residuals. Only the local residuals are tapered in weakly supported regions; otherwise even a consistently measured translation would be weakened.

Backward fields must be composed at the displaced location:

```text
F_new(p) = increment(p) + F_previous(p + increment(p))
```

A previous constant correction of 2 pixels plus a remaining shift of 10 gives 12 pixels. A spatially varying previous field must instead be evaluated at the shifted location. Later affine-accepted links also estimate small increments in carried coordinates, preserving recovered offsets.

Failure carries the previous field exactly, and recovery does not relabel the original affine rejection. Displacement and geometry guards can withhold an update even when NCC found matches. Fields reset at scene starts 0, 130, 200 and 217; recovery is disabled from pair 205 because character masks fail during the iris-out/title sequence.

Implementation: `recover_rejected` in [nonrigid.py](../../src/vunroll/stabilization/ncc_baseline/nonrigid.py), enabled by `--recover-rejected`. See the [method notes](nonrigid.md) for thresholds, safeguards and tests.

### 6. Slow-tilt experiment: check longer-term orientation, not just neighboring frames

This experimental variation addresses gradual tilting left after recovery. It measures background rotation between frames separated by 1, 4 and 8 frames, then jointly fits a slowly varying angle for each frame. The fit penalizes rapid changes in angular velocity and reduces the influence of inconsistent measurements. The scene mean fixes an arbitrary orientation reference. We **cancel this estimated slow trend**, rather than retain it as the smoothed target used in the original affine baseline.

Corrections rotate around the image center, are bounded to 1.5 degrees and 0.05 degrees change per frame, and are fitted separately within scenes. Missing links are interpolated by the smoothness prior, not treated as zero-motion measurements. The new rotation is composed with the existing recovery and affine maps before sampling the original source once. The dark frames 200-227 are copied unchanged. No additional full local-field stack is stored: the small post-transform file references the recovery stage.

Development checks selected this overlapping-comparison method after a fixed distant reference proved unreliable. Settings were frozen before the full evaluation. On held-out 16-frame comparisons, median absolute rotation decreased **1.8050 -> 1.4735 degrees (18.4%)**, but only **9 of 54** comparisons had sufficient matching support. Adjacent-frame median motion increased **3.6665 -> 3.9061 pixels (6.5%)**. This is an optional tilt-attenuation experiment, not an established replacement for recovery. Its video supports visual comparison of that trade-off.

Implementation: [tilt.py](../../src/vunroll/stabilization/ncc_baseline/tilt.py), [attenuate_tilt.py](../../scripts/ncc_baseline/attenuate_tilt.py), and [tilt.json](../../configs/ncc_baseline/tilt.json). See the [slow-tilt method and evaluation](tilt.md) for the objective, support limits, and measurements.

## What each increment changed numerically

The scene split is fixed in [benchmark_split.json](../../configs/benchmark_split.json): development frames **0-129**, held-out frames **130-199** (pairs 130-198), and dark frames **200-227**, reported separately. Scene cuts follow frames 129, 199 and 216.

The table gives **direct predecessor-versus-successor comparisons**, in pixels. Each number is the median across pairs of that pair's median background patch-displacement magnitude. Each row uses common valid validation anchors within that comparison. **Rows use different anchor intersections; they are not one shared ranking of all versions.**

| Increment | All pairs: before -> after | Affine accepted | Affine rejected | Evaluable pairs (all / accepted / rejected) |
|---|---:|---:|---:|---:|
| v1 -> continuous | 3.5950 -> 3.5646 | 2.6273 -> 2.6706 | 8.7047 -> 7.7808 | 67 / 37 / 30 |
| Continuous -> locked | 3.3363 -> 3.3520 | 2.5484 -> 2.3837 | 7.6008 -> 7.6346 | 67 / 37 / 30 |
| Locked -> local non-rigid | 3.4296 -> 2.3809 | 2.5597 -> 1.9720 | 8.4895 -> 8.5245 | 68 / 37 / 31 |
| Local non-rigid -> recovery | 2.4302 -> 2.4107 | 1.8335 -> 1.7040 | 8.2739 -> 5.7592 | 68 / 37 / 31 |
| Recovery -> slow-tilt experiment | 3.6665 -> 3.9061 | 2.3624 -> 2.3235 | 6.3647 -> 5.9907 | 68 / 37 / 31 |

Continuity fixed an artificial boundary jump. Locking canceled the accepted affine model but barely changed the overall image metric. Local refinement reduced accepted-pair motion. Recovery reduced rejected-pair median motion by **30.4%**, succeeded on 31 of 32 rejected links, and improved 53 of 68 evaluable pairs. Pair 157 remained unsupported. Accepted pair 192 worsened from 1.7940 to 2.8797 pixels, so a successful update is not a guarantee of improvement.

Why does recovery's overall median barely change? The 37 lower-motion accepted pairs already make up more than half of 68 pairs. Decreasing the larger rejected-pair values often leaves the middle two values almost unchanged. The median of individual paired changes was a 0.3358-pixel reduction; this differs from subtracting the overall medians because pair ordering changes.

Recovery's mean valid image area decreased from **96.6645% to 96.0363%**; the minimum decreased from **91.4445% to 90.9510%**. Stronger correction therefore exposes slightly more border. Accumulation can reach the 64-pixel guard on the longer development scene, withholding further updates. The dark group is not considered solved: only two of four early-dark recovery attempts succeeded, and recovery is disabled from pair 205.

The tilt comparison constructs character masks separately for each endpoint and intersects its own valid anchors; earlier recovery evaluation projected one pair mask into both frames. Together with changed warps, this changes the sampled background. Its baseline values therefore differ from the previous row. The tilt-specific long-interval angular metric is reported separately above; the pixel table measures adjacent motion. Mean held-out valid area changes from 96.0363% to 95.8859% with tilt attenuation.

Detailed snapshots: [continuous](metrics/continuous.json), [locked](metrics/locked.json), [non-rigid](metrics/nonrigid.json), [recovery](metrics/recovery.json), and [slow tilt](metrics/tilt.json).

![Held-out recovery comparison](figures/recovery_comparison.png)

### What these measurements can and cannot establish

Validation uses NCC on a separate grid (patch 96, radius 24, step 80, offset 13/17, image sigma 4), excluding characters and invalid borders, with at least ten common anchors per pair. It is a consistency proxy from the same estimator family as fitting, not independent ground-truth geometric accuracy. Equal output-grid coordinates can sample different physical points after different warps. This scene has already been inspected during earlier development; these are regression comparisons, not an untouched generalization test.

Synthetic tests check displacement recovery, sampling direction, map composition and failure handling against known warps. Their small errors on procedural texture are not CT accuracy claims. Geometry checks limit extreme maps but do not prove physical correctness. The smooth field applies to the whole frame, including masked-out characters, so foreground shape changes and genuine background/camera motion still require visual judgment.

## Reproduce the stages and compare their outputs

Run from the repository root. The frame-generating commands require new output directories and preserve previous results. If a listed stage already exists, use it as the baseline rather than generating another identical copy.

```bash
# Continuous affine baseline, then a matched comparison with an existing v1 archive.
python scripts/ncc_baseline/stabilize_roll.py --flow data/flow/gtfree_borderlock --out results/stabilized_ncc_continuous
python scripts/ncc_baseline/evaluate_stabilization.py --real --stabilized results/stabilized_ncc_continuous --baseline-stabilized results/stabilized_ncc_v1 --out results/stabilization_metrics_continuous.json

# Same pair estimates, fixed affine target without temporal smoothing.
python scripts/ncc_baseline/stabilize_roll.py --flow data/flow/gtfree_borderlock --config configs/ncc_baseline/locked.json --out results/stabilized_ncc_locked
python scripts/ncc_baseline/evaluate_stabilization.py --real --stabilized results/stabilized_ncc_locked --baseline-stabilized results/stabilized_ncc_continuous --out results/stabilization_metrics_locked.json

# Local refinement, then recovery, each compared with its predecessor.
python scripts/ncc_baseline/refine_nonrigid.py --start 0 --stop 228 --out results/stabilized_ncc_nonrigid_full
python scripts/ncc_baseline/refine_nonrigid.py --start 0 --stop 228 --recover-rejected --baseline results/stabilized_ncc_nonrigid_full --out results/stabilized_ncc_recovery_full

# Full-roll videos, preserving the original frame order.
python scripts/ncc_baseline/compare_nonrigid_video.py --refined results/stabilized_ncc_nonrigid_full
python scripts/ncc_baseline/compare_nonrigid_video.py --refined results/stabilized_ncc_recovery_full --baseline results/stabilized_ncc_nonrigid_full
python scripts/ncc_baseline/report_recovery.py

# Optional slow-tilt variation: compare only against the recovery predecessor.
python scripts/ncc_baseline/attenuate_tilt.py --baseline results/stabilized_ncc_recovery_full --out results/stabilized_ncc_tilt_full
python scripts/ncc_baseline/compare_nonrigid_video.py --refined results/stabilized_ncc_tilt_full --baseline results/stabilized_ncc_recovery_full --baseline-label "Pair recovery" --refined-label "Recovery + slow tilt"
```

Omit `--baseline-stabilized` for a standalone affine audit when the historical baseline is unavailable. `refine_nonrigid.py` without range arguments processes just held-out frames 130-199; `--stop` is exclusive. It currently expects the locked affine output at the path above. Full exports contain loader-compatible uint16 frames, metadata, validity masks, local fields or affine transforms, and diagnostics/evaluation records. The recovery evaluation's `baseline_px` means **previous non-rigid**, not locked affine.

| Stage | Canonical output | Comparison video |
|---|---|---|
| Continuous | `results/stabilized_ncc_continuous/` | `comparison_16fps.mp4`: original / v1 / continuous |
| Locked affine | `results/stabilized_ncc_locked/` | `heldout_comparison_16fps.mp4`: original / continuous / locked |
| Local non-rigid | `results/stabilized_ncc_nonrigid_full/` | `comparison_all_frames_16fps.mp4`: original / locked / non-rigid |
| Pair recovery | `results/stabilized_ncc_recovery_full/` | `comparison_all_frames_16fps.mp4`: original / non-rigid / recovery |
| Slow tilt (experimental) | `results/stabilized_ncc_tilt_full/` | `comparison_all_frames_16fps.mp4`: original / recovery / recovery + slow tilt |

Full-roll videos contain 228 frames at 16 fps (14.25 seconds); this playback rate is a visualization choice, not a historical frame-rate claim. Quantitative work uses the original-resolution NPY stacks.
