# Locked affine target versus temporally smoothed continuous stabilization

> Historical stage report. For the full method evolution, current commands and later non-rigid/recovery experiments, see the [baseline overview](README.md). Test counts and "final output" statements below refer to this report's stage.


Implementation and regression evaluation, 16 November 2026.

The new `locked` mode fully compensates accepted affine motion without temporal Gaussian filtering. Image smoothing for patch NCC remains unchanged at sigma 4 pixels. The existing continuous mode remains the default and retains temporal sigma 5 frames. Both modes keep the same rejected-link coordinate alignment, masks, scene cuts and failure flags.

## Definition and implementation

`build_trajectory(..., target_mode="smoothed")` constructs its preliminary target by Gaussian-filtering each reliable accumulated affine path. This retains slow motion. Sigma zero in this mode remains a no-op; it does not request full compensation.

`build_trajectory(..., target_mode="locked")` uses an identity target for every reliable segment, so the preliminary backward correction is the entire accumulated path: `C[n] = P[n]`. It never calls the temporal Gaussian filter. After the shared segment alignment and constant scene rebase, the effective target remains constant within each reliable segment. In the fitted model, an accepted output-to-output pair map is `inverse(C[n+1]) @ A[n] @ C[n] = identity`.

Rejected links receive identical correction matrices on their two sides, exactly as in the continuous baseline. Their motion has not been estimated and cannot be fully locked. Thus "locked" means a fixed affine target on reliable segments, not a guarantee that the complete film is motionless. The common scene rebase changes framing by one constant transform; it is not temporal smoothing. Scene cuts remain independent. Nonrigid deformation, moving content and estimation errors can leave image residuals even where the fitted affine model is fully compensated.

Implementation changes:

- Added `target_mode` to `build_trajectory`, retaining `smoothed` as the backward-compatible default.
- Added CLI `--target-mode locked` and a dedicated `configs/ncc_baseline/locked.json`.
- Recorded effective temporal sigma 0, target mode and unchanged NCC settings in diagnostics.
- Saved `target_paths` in `transforms.npz`. Historical exports also contained an identical `smoothed_paths` compatibility alias; current writers save only the canonical `target_paths`.
- Extended the evaluator with exact raw-transform equality checks and an affine-model residual audit.

The new config copies the previous estimator settings exactly. Raw pair transforms and acceptance flags in the two real runs were verified bit-for-bit identical. The existing continuous correction sequence was also reproduced bit-for-bit with the updated code. There was no NCC threshold tuning for the locked run.

## Reproduction

From the repository root, using an empty/new output directory:

```bash
python -B -m pytest -q -p no:cacheprovider
python scripts/ncc_baseline/stabilize_roll.py --frames data/frames/gtfree_borderlock --flow data/flow/gtfree_borderlock --config configs/ncc_baseline/locked.json --out results/stabilized_ncc_locked
python -B scripts/ncc_baseline/evaluate_stabilization.py --real --stabilized results/stabilized_ncc_locked --baseline-stabilized results/stabilized_ncc_continuous --out results/stabilization_metrics_locked.json
```

Alternatively, `--target-mode locked` overrides the default config and records temporal sigma 0. The spatial NCC sigma remains 4.

All 228 original frames were rendered to `results/stabilized_ncc_locked/`. Outputs include uint16 frames, loader-compatible metadata, validity masks, transforms and diagnostics. Shape (228, 1175, 1593), uint16 dtype and zero pixels outside the validity masks were verified. Original frames are sampled once with bilinear interpolation and rounded to uint16. No temporally averaged images are generated.

## Tests

**28 tests passed in 1.67 seconds.** Seven new cases verify that locked mode never invokes temporal Gaussian filtering, compensates noncommuting affine transforms, restores a static texture from translated images, distinguishes locked sigma-zero from smoothed sigma-zero, handles leading/trailing/consecutive/all-rejected links, preserves correction equality and keeps scene cuts independent. The existing estimator, spatial geometry and continuous-mode tests also pass.

The full-roll run accepted the same 132/224 within-scene pairs as continuous and skipped three scene cuts. On the held-out scene, the same 37/69 pairs were accepted and 32 were rejected. All 92 full-roll rejected boundaries retain exactly equal corrections.

## Held-out comparison

Both outputs cover the same frames 130–199, giving pairs 130–198. Validation uses NCC patch size 96, search radius 24, spatial sigma 4, step 80 and grid offset (13,17), separate from the fitting grid's step 64. Characters and invalid borders are excluded. Values are medians across pairs of per-pair median individual background patch-displacement magnitudes.

The direct comparison uses the intersection of raw, continuous and locked validation anchors, requiring at least 10 common anchors per pair. There are 67 triple-evaluable pairs: pair 157 has 5 common anchors and pair 187 has 9, so both are excluded from this table. The standalone raw/locked audit has 68 evaluable pairs, excluding only 157.

| Group on identical anchors | Pairs | Original (px) | Continuous (px) | Locked (px) |
|---|---:|---:|---:|---:|
| All matched | 67 | 7.1600 | 3.3363 | 3.3520 |
| Accepted affine fit | 37 | 6.8507 | 2.5484 | 2.3837 |
| Rejected affine fit | 30 | 7.9281 | 7.6008 | 7.6346 |

Locked mode reduces the accepted-group median by **6.5% versus continuous**, but the overall median is **0.5% higher**, and the rejected-group median is **0.4% higher**. These aggregate differences do not establish a statistically significant advantage. Rejected links remain a major limitation, and changing the target cannot recover their missing measurements. Some accepted and rejected pairs worsen individually.

The standalone raw/locked audit gives 7.1858 to 3.3817 px across 68 pairs, with 51/68 improving. That audit uses a different surviving anchor intersection; it must not be compared directly with the standalone continuous audit to infer a version effect. Use the matched table above.

![Locked versus continuous on shared validation anchors](figures/locked_vs_continuous.png)

## Geometric checks versus measured image residuals

For each accepted held-out pair, the evaluator computes the stabilized pair map under the fitted affine model and measures its maximum corner displacement.

| Affine-model residual over 37 accepted pairs | Continuous | Locked |
|---|---:|---:|
| Median maximum-corner displacement | 2.9384 px | approximately 0 px |
| Worst maximum-corner displacement | 3.9973 px | 5.1e-13 px |

This confirms full affine compensation numerically. It is an algebraic check of the applied model, not independent evidence of image accuracy. The remaining measured patch displacement reflects effects the fitted affine model does not fully explain, including nonrigid deformation, matching uncertainty and content changes.

Both modes have zero median and maximum correction-induced corner jump across all 32 rejected held-out links. Unknown raw movement at those links remains. A common affine correction can change its expression in output coordinates but supplies no new measurement of it.

## Framing and valid-area cost

| Valid image area | Continuous | Locked |
|---|---:|---:|
| Held-out frames: mean | 97.3716% | 96.6707% |
| Held-out frames: minimum | 93.7443% | 91.4670% |
| Full 228-frame roll: mean | 97.7072% | 96.4346% |

Full compensation removes slow accepted affine motion as well as jitter and can require larger warps. The fixed output canvas therefore loses more border area. Invalid regions remain zero with explicit masks, rather than being filled or silently cropped. Future work could evaluate a shared safe crop or a larger canvas, but neither was used here.

## Interpretation and artifacts

The experiment separates motion estimation from target choice: the estimator is unchanged, and only the desired affine trajectory changes. Locking reduces motion under the accepted affine model and slightly lowers the accepted-group image displacement. It does not improve the overall matched metric in this run. It may also remove genuine slow camera movement or original-film wobble that the continuous target intentionally retains. A lower displacement score alone does not prove that a target better represents the historical movie.

This remains a ground-truth-free NCC consistency audit using the same estimator family. Shared grid coordinates are not guaranteed to represent the exact same physical points after different affine warps. Border exclusions and resampling influence which anchors survive. The scene has already been inspected and reused for development; this is a regression comparison, not an untouched-test generalization result. No optical scan was used to establish absolute accuracy.

- Final locked data: `results/stabilized_ncc_locked/`.
- Numerical snapshot: [stabilization_metrics_locked.json](metrics/locked.json), also under `results/`.
- Three-way held-out preview: `results/stabilized_ncc_locked/heldout_comparison_16fps.mp4`, showing original, continuous and locked for frames 130–199. The 16 fps rate is a visualization choice. Quantitative work uses the original-resolution NPY outputs, not the resized/compressed preview.
- Continuous target and earlier version history: [stabilization.md](affine.md).

The locked mode is an additional explicit target; the default continuous smoothed target remains unchanged. No commit or PR was created.
