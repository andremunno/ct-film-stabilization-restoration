# Local refinement and rejected-pair recovery: method notes

The [baseline overview](README.md) explains how these stages build on locked affine stabilization and gives the direct predecessor comparisons. This document records implementation details without repeating those results.

## Shared representation and rendering

Both stages operate on spatially smoothed pixel images, exclude moving-character masks and invalid borders, and reuse `flow.patch_ncc.patch_shifts`. Character masks come from the shared flow output; flow vectors are not fitted here. A field has shape `(2, H, W)` with full-resolution `(dy, dx)` displacements and backward-sampling convention `output(p) = input(p + field(p))`.

For estimation, images may be temporarily resampled. For delivery, the local backward map is composed with the saved affine backward map and the original source frame is sampled once. The output is uint16 on the source intensity scale with an explicit validity mask. Interpolation is not lossless. A field is applied to all pixels, including characters excluded from fitting, so a geometric guard is not a guarantee of foreground fidelity.

## First local refinement

Settings are in [nonrigid.json](../../configs/ncc_baseline/nonrigid.json):

| Parameter | Value |
|---|---:|
| Patch size / search radius / grid step | 64 / 12 / 48 pixels |
| Spatial image Gaussian sigma | 3 pixels |
| Minimum NCC peak | 0.8 |
| Maximum retained vector magnitude | 8 pixels |
| Minimum support | 10 patches |
| Spatial field bandwidth | 100 pixels |

The previous refined frame is compared directly with the next locked-affine frame on affine-accepted links. This estimates an absolute local field relative to affine coordinates. A failed fit or affine-rejected link carries the previous field unchanged.

`fit_field` deposits displacement sums and support counts on an 8-pixel grid. It smooths both with a spatial Gaussian and divides the smoothed sums by smoothed support. A support taper reduces the field where observations are sparse, before interpolation to the full frame. The local area Jacobian must remain in `[0.5, 1.5]`; otherwise the fit fails. This limits folds and extreme area changes, not every possible nonphysical deformation.

## Recovery variation

Settings are in [recovery.json](../../configs/ncc_baseline/recovery.json):

| Parameter | Value |
|---|---:|
| Patch size / search radius / grid step | 96 / 32 / 64 pixels |
| Spatial image Gaussian sigma | 4 pixels |
| Minimum NCC peak | 0.8 |
| Maximum retained incremental vector magnitude | 24 pixels |
| Minimum retained support | 12 patches |
| Neighbor consistency threshold | 6 pixels |
| Spatial field bandwidth | 120 pixels |
| Maximum total field magnitude | 64 pixels |

The next locked frame is temporarily sampled through the previous local field. Comparing it with the previous refined frame measures the remaining increment. Each patch vector is compared with the componentwise median of its seven nearest patch centers, including itself. Inconsistent vectors are rejected. Retained centers must span at least 20% of both image dimensions.

The componentwise median vector gives a shared translation. Subtract it, interpolate the local residuals with `fit_field`, and restore the translation. Tapering applies only to the local residuals; the shared translation is extrapolated across the image. Broad-support and neighbor checks reduce, but cannot eliminate, the risk of a biased global estimate.

Compose the new backward increment with the previous field at the shifted location:

```text
F_new(p) = delta(p) + F_previous(p + delta(p))
```

The composed field must be finite, have magnitude at most 64 pixels everywhere, and have area Jacobian in `[0.5, 1.5]`. A failed update returns an exact copy of the previous field. Subsequent affine-accepted links use the original small-search settings in carried coordinates, with neighbor/support checks and composition. Their entire increment is support-tapered; shared-translation extrapolation is used for rejected-pair recovery only.

There is no temporal Gaussian filtering in either stage. Local fields reset after cuts 129, 199 and 216. Recovery is disabled from pair 205, where character masks become unreliable; accepted-pair estimation continues without those masks. An affine rejection remains an affine rejection in reports even if recovery succeeds.

## Regression checks and limitations

The recovery stage's historical suite had 38 tests, including six recovery-specific additions. They cover a known large shift after an existing correction, blank/masked fallback, spatially varying map composition, total-displacement limits, concentrated support, isolated outliers and folded-map rejection. A deterministic procedural-texture case adds shift `(12, 4)` to a previous `(2, -1)` correction; median interior displacement error changes from 12.6491 to 0.0016 pixels. This checks direction and composition under idealized conditions, not CT-film accuracy.

The full recovery export was checked for 228 frames, zero fields at scene starts and exact carry at 32 failed/skipped non-cut links. The decoded full comparison contained 228 frames at 16 fps. Current test counts may be larger after later additions; run the suite from the README.

Weak texture, masks, large motion and accumulated geometry can still prevent recovery. The 64-pixel guard can be reached on the longer development scene. Matching errors can accumulate, and carrying a failed field preserves earlier errors. Use the README's matched-anchor measurements and validity-area comparisons together with the comparison video; neither a low NCC residual nor a successful fit establishes ground-truth physical correctness.
