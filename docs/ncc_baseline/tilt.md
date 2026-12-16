# Slow-tilt attenuation after pair recovery

Implemented 17 November 2026; reviewed and completed 19 November 2026. This is an optional variation, with `stabilized_ncc_recovery_full` preserved as its predecessor. The [README](../../README.md) explains the full sequence of methods.

## What is different

Adjacent-pair corrections can leave a slow orientation fluctuation. A small rotation at each transition may be visually noticeable over many frames while contributing little to the median adjacent patch displacement. This stage estimates and cancels that slow angular component. It adds a global rotation only; it does not estimate another dense deformation or change the earlier recovery settings.

A fixed middle-frame reference was tried on the development scene, but only 8 of 26 sampled frames supported affine registration. We therefore use overlapping comparisons rather than force an unreliable distant reference. All selection occurred on development frames 0-129. The held-out scene was evaluated once with frozen settings; earlier work has already inspected this scene, so it is a regression experiment, not an untouched generalization test.

## Estimation and cancellation

1. Resize the recovery output to half resolution for measurement. Project character masks through its affine/local maps and exclude invalid borders. NCC uses 48-pixel patches, radius 32, step 32 and image sigma 2 at this resolution.
2. Match frame pairs separated by 1, 4 and 8 frames, without crossing scene cuts. Robust affine fits must pass support and geometry checks. Translation-only fits do not provide rotation observations. Extract the polar-rotation angle of each accepted affine linear block and reject observed angles above 2 degrees in magnitude.
3. Each accepted comparison gives a constraint `theta[j] - theta[i] ~= measured_angle[i,j]`. Solve jointly for one angle per frame. Inlier-count weights cap at 1; six reweighted least-squares iterations reduce the influence of residuals beyond 0.15 degrees. A squared second-difference penalty of weight 100 favors a slowly varying orientation curve. Center its scene mean at zero.
4. Scale the whole curve, when necessary, to keep absolute correction at most 1.5 degrees and its adjacent change at most 0.05 degrees. Scaling preserves smoothness rather than clipping individual angles. Require at least ten accepted edges and half the scene's frames touched by an accepted edge before enabling a scene correction.
5. Apply the estimated angle as a backward sampling rotation about the image center. In this convention, its positive sampling angle cancels the corresponding observed forward image rotation. Compose rotation, previous local field, and original affine map; sample original uint16 data once. Preserve and rotate support masks conservatively. The new stage stores only the small rotation maps plus rendered frames/masks, referencing the existing recovery fields.

The robust objective is, schematically:

```text
sum_edges weight * robust_loss(theta[j] - theta[i] - measured_angle)
    + 100 * sum_frames (theta[t+1] - 2*theta[t] + theta[t-1])**2
```

This temporal smoothness prior estimates the unwanted slow component **to cancel**. It is different from the original affine method, which retained a temporally smoothed target trajectory. It is not a Gaussian filter, and the regularization weight is not a precise frequency cutoff. Spatial smoothing before NCC remains enabled.

For example, if a background's estimated orientation is `[-0.3, -0.2, 0.0, 0.2, 0.3]` degrees relative to its scene mean, the new backward rotations use those angles to bring its visible orientation toward the common reference. The algorithm does not need an optical ground-truth frame to define that relative reference. It also cannot establish whether real camera or background rotation should be retained.

Development graph coverage was 125/130 frames, with 256 accepted comparisons. Held-out coverage was 70/70 frames, with 143 accepted comparisons. The estimated correction ranges were -0.7666 to +0.4406 degrees and -0.7009 to +0.7070 degrees, respectively. Coverage means involvement in an accepted fitting comparison, not independent validation of every orientation. Missing links and unsupported intervals are governed by the smoothness prior; no new motion measurement is claimed there. Dark scenes 200-227 are copied unchanged because their masks/content do not support the same assumptions.

## Direct comparison with recovery

The angular validation uses a different patch grid and lag: 16-frame spacing, half-resolution patch 56, radius 40, step 40, sigma 2.5 and offset (7,9). For each comparison, both outputs are fit at common matching patch centers and must support an affine fit. This is a separate NCC measurement from the fitting constraints, but is still the same estimator family and is not ground truth.

| Angular measure | Development | Held-out |
|---|---:|---:|
| Evaluable / possible 16-frame comparisons | 25 / 114 | **9 / 54** |
| Median absolute rotation, recovery -> tilt | 0.6699 -> 0.4193 degrees | **1.8050 -> 1.4735 degrees** |
| RMS rotation, recovery -> tilt | 0.8973 -> 0.6775 degrees | **2.1042 -> 1.7481 degrees** |

The held-out median decreases 18.4%, and RMS decreases 16.9%, on those nine measurable links. Sparse coverage can bias this result toward matchable background. A 16-frame rotation difference is a longer-interval consistency proxy, not a direct spectrum measurement or a guarantee that all slow tilt is removed.

| Adjacent held-out group | Pairs | Recovery | With slow tilt |
|---|---:|---:|---:|
| All | 68 | 3.6665 px | **3.9061 px** |
| Affine accepted | 37 | 2.3624 px | 2.3235 px |
| Affine rejected | 31 | 6.3647 px | 5.9907 px |

The overall adjacent median worsens by 6.5%, despite modest reductions in the two group medians. Medians depend on ordering and cannot be combined by averaging group medians. These measurements use a distinct common-anchor intersection from prior reports and per-frame endpoint masks; do not substitute an earlier baseline number into this comparison.

Mean valid held-out area changes from 96.0363% to 95.8859%; minimum from 90.9510% to 90.7892%. Angular suppression therefore comes with slightly greater border loss. Real background motion could be suppressed, global rotation cannot fix every local slant/shear, and frame-to-frame motion can increase. Keep this variation experimental and compare its full video with the recovery baseline.

![Slow tilt diagnostics](figures/tilt_comparison.png)

The left panel shows the applied sampling-angle trend, not independently measured residual orientation. The right shows all nine measurable held-out angular comparisons; below the diagonal means less measured rotation.

## Tests and artifacts

The full suite passes 48 tests. Six tilt tests cover noisy angular-graph recovery with outliers, unsupported/bounded paths, center preservation, noncommuting local-field composition, image-based rotation direction and correction, and invalid inputs. The known-rotation image test requires angle error below 0.03 degrees and corrected interior image error below 15% of the uncorrected error. Synthetic accuracy is not a claim about CT accuracy.

Artifact checks verified 228 nonblank output frames, exactly reproduced the saved angle curves and post-transforms, enforced the configured angular change bound, and confirmed all 28 dark frames are identical to recovery. The video contains 228 decoded frames at 16 fps, duration 14.25 seconds, showing original / recovery / recovery plus slow tilt.

- Implementation: `src/vunroll/stabilization/ncc_baseline/tilt.py`, `scripts/ncc_baseline/attenuate_tilt.py`.
- Frozen settings: `configs/ncc_baseline/tilt.json`.
- Canonical output: `results/stabilized_ncc_tilt_full/`.
- Full measurements: [stabilization_metrics_tilt.json](metrics/tilt.json).
- Reproduction commands and stage comparisons: [README](../../README.md).

No new full local-field stack is stored. The recovery output remains a dependency of this stage and must be retained with its post-transform provenance.
