# Patch NCC affine stabilization

> Historical stage report. For the full method evolution, current commands and later non-rigid/recovery experiments, see the [baseline overview](README.md). Test counts and "final output" statements below refer to this report's stage.


Implementation and validation report, updated 15 November 2026.

16 November 2026: an additional fixed-reference target is now implemented and compared with this continuous baseline. See [locked versus continuous](locked.md). The default remains the temporally smoothed continuous mode; the full regression suite now has 28 passing tests.

The baseline fits background affine motion from patch NCC, smooths each reliable trajectory, and samples original uint16 CT frames once. The updated default aligns the coordinate systems of adjacent reliable segments so rejected links cannot introduce correction jumps. It retains failure flags and does not claim to estimate unknown motion. No optical reference is used for fitting. Nonrigid deformation and unmeasured raw jitter remain.

## Implementation

- `src/vunroll/stabilization/ncc_baseline/ncc.py`: robust pair fitting, trajectory composition, smoothing, segment alignment and backward warping.
- `configs/ncc_baseline/ncc.json`: frozen estimator settings, temporal scale, scene cuts and `rejected_pair_handling`.
- `scripts/ncc_baseline/stabilize_roll.py`: original-frame rendering, masks, transforms, provenance and diagnostics.
- `scripts/ncc_baseline/evaluate_stabilization.py`: synthetic accuracy, held-out NCC audit, boundary-correction audit and matched baseline comparison.
- `tests/test_stabilization.py`: estimator, geometry, temporal and continuity regression tests.

The shared `patch_shifts`, frame/flow loaders and synthetic generator are reused. Production NCC uses patch size 96, search radius 24, grid step 64, Gaussian sigma 4 and minimum correlation 0.8. Robust affine fitting requires at least 10 patches, 40% inliers within 3 px, adequate spatial support/rank and plausible orientation and displacement. Degenerate support can fall back to median translation. These estimator settings are unchanged from v1 and were checked on adaptation frames 0–129. Optional flow contributes character masks only, resized by nearest neighbor and ignored from pair 205 onward. Dense flow displacements do not determine the affine fit.

All matrices use homogeneous `(y, x, 1)` coordinates. A pair map `A[n]` takes raw frame n coordinates to raw frame n+1, consistent with `I0(y,x) approximately I1(y+dy,x+dx)`. Reliable paths compose as `P[n+1] = A[n] @ P[n]`; Gaussian smoothing with sigma 5 frames gives a target `S[n]` and preliminary backward correction `C[n] = P[n] @ inverse(S[n])`. Paths still restart at failed pairs, and scenes after frames 129, 199 and 216 remain independent.

## Rejected-pair continuity

Previously, independently smoothed segments had unrelated endpoint corrections. A failed pair could therefore receive an additional artificial jump even though its motion had not been measured.

For each scene, the updated method right-multiplies each reliable segment's corrections by one constant affine alignment `H`. At a segment start k, it solves `H = inverse(C[k]) @ corrected_C[k-1]`, then uses `corrected_C[n] = C[n] @ H` throughout that segment. Thus both frames at the rejected link receive exactly the same backward correction. Consecutive rejected links share the correction across the entire gap. A common final scene rebase centers the mean correction to reduce viewport offset. Scenes without failures retain their original corrections.

This preserves internal motion up to a coordinate change. If a stabilized pair map was `M = inverse(C[n+1]) @ A[n] @ C[n]`, after alignment it becomes `inverse(H) @ M @ H`. No independent endpoint adjustment or blending of reliable motion is needed. The returned effective target is recomputed so `corrected_C @ target == P` still holds. Nonfinite or singular corrections are rejected explicitly.

The guarantee is **zero change of applied correction at rejected links**, not zero actual image motion. Unknown raw jitter passes through a common coordinate transform. Character motion and nonrigid deformation remain. Scene cuts are never stitched. Set `rejected_pair_handling` to `split` to reproduce the old policy.

## Reproduction and outputs

Run from the repository root with the lossless frames and flow blocks in the README data directories:

```bash
python -m pip install -e ".[dev]"
python -B -m pytest -q -p no:cacheprovider
python scripts/ncc_baseline/stabilize_roll.py --frames data/frames/gtfree_borderlock --flow data/flow/gtfree_borderlock --out results/stabilized_ncc_continuous
python -B scripts/ncc_baseline/evaluate_stabilization.py --real --stabilized results/stabilized_ncc_continuous --baseline-stabilized results/stabilized_ncc_v1 --out results/stabilization_metrics_continuous.json
```

The optional baseline argument requires an existing v1 render and identical source-frame indices and acceptance flags; omit it for a standalone audit. The final run's pair transforms were also checked to be bit-for-bit identical to v1, isolating the trajectory-policy change.

Use a new or empty output directory. `--flow` is optional, `--estimate-only` skips rendering, and `--start`/`--stop` select an inclusive/exclusive frame interval. `--config` selects settings. For a legacy render, supply a config with `rejected_pair_handling: split`; do not overwrite archived v1 output.

The **final output is `results/stabilized_ncc_continuous/`**. It contains loader-compatible `frames_uint16.npy`/`meta.json`, `valid_masks.npy`, `transforms.npz`, and `diagnostics.json`. All 228 frames were checked for shape (228, 1175, 1593), uint16 dtype and zero pixels outside validity masks. Source intensity scale is preserved. Warping uses one bilinear sample followed by uint16 rounding; NPY storage avoids video compression but does not make interpolation numerically lossless. Subset metadata retains source indices.

Mean valid image area is **97.7072%**, with minimum **93.7443%**, compared with v1's 99.4022% mean and 96.8038% minimum. Maintaining scene-wide coordinate alignment allows accumulated offsets and costs border area. A common scene rebase reduces offset but cannot remove unknown drift. Invalid borders remain explicit rather than being filled or silently cropped.

`results/stabilized_ncc_v1/` is the archived independent-segment baseline. `results/stabilized_ncc_v2/` is a development projection trial that was not selected: it met continuity constraints but weakened reliable-pair stabilization. `results/stabilized_ncc/` is the initial strict-threshold trial. None is the final continuous output. Data/results remain ignored by Git. Changes remain uncommitted on `codex/patch-ncc-stabilization`.

## Tests and synthetic accuracy

**21 tests passed.** In addition to existing affine/outlier recovery, mask/blank failures, warp direction, matrix composition and temporal-filter tests, new cases verify identical frames receive identical corrections across rejected links; single, consecutive, leading, trailing and all-rejected gaps; sigma-zero behavior; scene independence; unchanged fully valid scenes; centered corrections; and preservation of reliable-segment motion under affine coordinate conjugation. Exact equality was separately verified at all **92** rejected links in the full real render. Accepted/rejected decisions and raw pair transforms match v1 exactly.

The numerical synthetic benchmark still accepts 40/40 procedural 384 × 480 texture pairs. The median of per-pair median background endpoint errors is 0.00834 px for 20 affine seeds and 0.01521 px for 20 seeds with photometric changes and moving masked blobs. The respective 95th percentiles across pair medians are 0.01526 and 0.03591 px. These use small-image settings (patch 48, search 12, grid 32, sigma 1.5, RANSAC 1 px), and are **not CT-film accuracy claims**. The analytic temporal test preserves a 0.08 px/frame drift while suppressing alternating jitter. The new continuity tests exercise the trajectory stage separately from pair estimation.

## Held-out scene rerun

Production accepts 132/224 within-scene pairs: adaptation 83/129, held-out 37/69, dark 12/26. Three scene cuts are skipped. Failed estimates remain failures; alignment does not increase measured coverage.

The audit covers pairs 130–198 (frames 130–199). It uses NCC with patch 96, search 24, sigma 4, a different step-80 grid offset by (13,17), character and border exclusion, and at least 10 common validation anchors per pair. This is a ground-truth-free consistency proxy using the same estimator family, not independent-modality accuracy. Common grid coordinates are not guaranteed to be identical physical points after warping; alignment, resampling and masks change the sampled content.

This scene was already inspected in v1 and is now reused for a requested regression repair. Although the NCC estimator settings remain frozen, the new trajectory policy is **not an untouched-test generalization result**. A fresh roll or reserved scene is needed for that claim.

### Current output versus raw frames

68/69 pairs are evaluable; pair 157 lacks sufficient anchors. A median of 62 common anchors per pair is used. Values below are medians across pairs of each pair's median individual patch-displacement magnitude.

| Group | Pairs | Raw (px) | Continuous (px) |
|---|---:|---:|---:|
| All evaluable | 68 | 6.9251 | 3.6824 |
| Accepted | 37 | 6.7989 | 2.8257 |
| Rejected | 31 | 7.9125 | 7.7806 |

The overall reduction is **46.8%**; 54/68 pairs improve, with median paired change −1.4371 px. The old standalone audit's 7.4993 → 4.0931 px used different surviving anchors, so comparing those numbers directly with this table would confound the version effect with sampling.

### Direct v1 comparison on identical anchors

The extended evaluator intersects raw, v1 and current anchor sets per pair. There are 67 evaluable triple comparisons: pairs 157 and 197 lack the required 10 triple-matched anchors. This isolates sampling differences between the version summaries as far as this grid-based proxy permits.

| Group | Pairs | Raw (px) | v1 split (px) | Continuous (px) |
|---|---:|---:|---:|---:|
| All matched | 67 | 7.1398 | 3.5950 | 3.5646 |
| Accepted | 37 | 6.6866 | 2.6273 | 2.6706 |
| Rejected | 30 | 8.0340 | 8.7047 | 7.7808 |

Rejected-pair displacement falls **10.6% versus v1**. Overall displacement remains similar (0.8% lower), while the accepted-group median is 1.6% higher. This is an aggregate result, not a guarantee of improvement on each pair; rejected pair 187 still has a large residual. No unknown motion has been recovered simply by changing the coordinate alignment.

### Direct boundary-correction audit

At each rejected held-out link, the evaluator measures the largest change of backward sampling position among the four image corners. This measures the added correction discontinuity, independently of whether NCC finds sufficient anchors.

| Correction change across 32 rejected links | v1 | Continuous |
|---|---:|---:|
| Median maximum-corner change | 11.3884 px | 0.0000 px |
| Worst maximum-corner change | 20.1950 px | 0.0000 px |

All 92 rejected links across the full roll have equal correction matrices on their two sides. Remaining visible jumps can come from unmeasured source motion, characters, nonrigid deformation, or intentional scene cuts.

![Matched motion audit and boundary corrections](figures/stabilization_validation.png)

The complete numerical snapshot is [stabilization_metrics_continuous.json](metrics/continuous.json), also saved under `results/`. A three-way original/v1/continuous preview is `results/stabilized_ncc_continuous/comparison_16fps.mp4` (228 frames). Its 16 fps is a display choice, not a historical frame-rate claim. The preview is resized, 8-bit and compressed; quantitative work uses NPY frames.

## Remaining scope

The update fixes correction-induced discontinuities without relaxing pair acceptance or treating failed estimates as measurements. It does not recover unknown motion at rejected links, guarantee optical-scan-level stability, remove nonrigid deformation, or establish generalization to new rolls. Coordinate alignment can accumulate viewport drift and expose borders. Dark-scene acceptance is reported separately, but dark-scene motion improvement has not been measured. Next steps are stronger background measurements for rejected links, explicit agreement with Suman on whether to retain original film wobble, and separately validated nonrigid refinement that excludes moving characters.

Earlier figures in `docs/flow_results.md` (CT global shifts across/along 2.6/1.9 px versus optical 1.2/1.3 px, and along-film residual after affine fitting 2.5 versus 0.75 px) remain prior motion/flow findings, not new stabilization results. Their global-shift metric differs from the individual-patch magnitude reported here.
