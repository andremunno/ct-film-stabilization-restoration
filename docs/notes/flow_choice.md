# Optical flow: first results (12 Nov 2026)

> Lab log written during development (12 Nov 2026), on the first strip (`gtfree_borderlock`).
> Not updated since, except for file paths.

Data: frames 100-111 of the lossless GT-free export (`gtfree_borderlock`).
Benchmarks: `experiments/bench_synthetic.py`; real pairs: a script since replaced by `experiments/validate_flow_vs_ncc.py`.

## Synthetic pairs (EPE in px, mean over frames 0/4/8 of the sample)

| Scenario | Farnebäck win 31 + ST | Farnebäck win 15 + ST | TV-L1 λ=5 + ST | Farnebäck, no ST | TV-L1 λ=15, no ST |
|---|---|---|---|---|---|
| default (drift + smooth waves + seams) | **0.07** | 0.12 | 0.13 | 0.22 | 1.57 |
| photometric (stronger brightness drift) | **0.08** | 0.12 | 0.16 | 0.26 | 11.5 |
| scene motion, **background only** | 0.28 | 0.17 | **0.14** | 0.39 | – |

* Structure-texture decomposition is essential: 3-10x lower error, and TV-L1
  without it fails under brightness changes.
* TV-L1 (scikit-image, computed at half resolution): best λ ≈ 5; λ ≥ 40 diverges.
* With independently moving objects, Farnebäck's large window spreads object
  motion onto the background (0.07 -> 0.28 px); TV-L1 λ=5 is almost unaffected.

## Real consecutive pairs: the background does move

First reading (wrong): the flow gives 10-15 px on the static-looking wall, the
frame difference looks dark there, so the flow was judged contaminated by the
characters. A smooth bright wall only lights up the difference image on its
edges, so that reading was not valid.

Direct check: NCC on 96 px patches of the Gaussian-smoothed frames (σ = 4),
skipping strongly changing content (characters), search ±24 px, peak ≥ 0.8.

* At fine scale (raw or structure-texture) the wall does not correlate
  between frames (NCC ≈ 0.1 even at zero shift): its fine texture is noise
  that changes every frame. Only the coarse structure is usable.
* With smoothing the wall patches match well (NCC 0.8-0.9) at a non-zero
  shift. Across the film (dx) the patches agree (spread 0.5-2 px) and the
  median shift is 1-6 px per pair. Along the film (dy) the spread is 2-9 px:
  the wall features are mostly vertical lines, so dy is poorly constrained
  (aperture problem).
* Very few patches on the printed border pass the filters (0-11 per pair).

So the picture content moves by a few pixels between consecutive frames even
after border locking; TV-L1 finds the same direction, with larger magnitudes
(probably inflated near the characters).

## Same check on the optical scan (same scene, GT frames 99-117)

The CT frames 100-111 correspond to optical frames ~101-110 (the cartoon is
animated on twos, so pairs of CT frames match the same optical frame). Same
patch NCC on consecutive optical frames (`gt_perflock_picture.mp4`), shifts
converted to CT-frame pixels (×1.56):

| | median \|dx\| | largest \|dx\| | patch spread in dy |
|---|---|---|---|
| optical scan | ≈ 1.1 px | 3.4 px | 0.7-1.5 px |
| CT (border-locked) | ≈ 1.9 px | 6.3 px | 2-9 px |

* **The original film moves too**: 1-4 px between consecutive frames in the
  optical scan (gate weave / printing jitter; the scan is perforation-locked).
  A "perfectly still" CT video would be stiller than the original.
* **The CT adds motion on top**: larger jumps across the film, and along the
  film the patches of one frame pair disagree with each other (spread 2-9 px
  vs ~1 px in the optical scan on the same wall). A rigid shift cannot explain
  that: it points to local, non-rigid along-film distortion from the
  reconstruction, which is what the flow branch should target.
* Caveat: 12 frames of one scene. To be repeated on the whole roll.

## Whole roll (`experiments/compare_motion_ct_optical.py`)

CT 227 pairs (half-resolution export, shifts reported in full CT px), optical
218 pairs (7 repeated frames and pairs with too few patches excluded).
Figure: `results/ct_vs_optical/motion_ct_vs_optical.png`.

| | median \|dx\| | p90 \|dx\| | median \|dy\| | p90 \|dy\| | patch spread dx | patch spread dy |
|---|---|---|---|---|---|---|
| optical scan | 1.2 | 2.8 | 1.3 | 3.9 | 0.9 | 0.9 |
| CT, border-locked | 2.6 | 5.6 | 1.9 | 4.6 | 2.1 | **4.2** |

Method floor (CT frame, rigid shift, independent CT-level noise on both
frames): spread 0.15 px, error of the median shift 0.02 px. The CT spread is
therefore real, not measurement noise.

* Rigid jitter: the CT has about twice the optical jitter across the film,
  slightly more along the film.
* Patch disagreement along the film: 4.2 px (CT) vs 0.9 px (optical) after
  removing a translation. **Revised below: about a third of it is affine.**
* Per-frame CT→optical matching is unreliable (animation on twos, static
  shots): fine for distributions, not for frame-by-frame pairing. Use Kai
  Wen's frame_match for that.

### Revision: how much of it is affine

Per pair, a 2D affine was fitted to the patch shifts (robust median of the
residuals), every 3rd pair. Noise floor re-measured with *real* CT noise
(fine-scale residuals of other CT frames, streaky): spread 0.28 / 0.22 px.

| Remaining patch spread | after translation | after affine |
|---|---|---|
| CT, along film (dy) | 3.8 px | **2.5 px** |
| CT, across film (dx) | 2.2 px | 1.8 px |
| optical, dy | 0.9 px | 0.75 px |
| optical, dx | 1.0 px | 0.9 px |

* The most visible CT defect is rigid: per-frame translation about twice the
  optical jitter (2.6 vs 1.2 px across the film).
* An affine absorbs about a third of the along-film disagreement, likely
  along-film stretch (frame length varies: arc-length error, fixed-pitch cuts).
* A non-rigid residual remains, ~2.5 px along the film, ~3x the optical scan.
* Priority: (1) per-frame affine without GT (NCC baseline with an affine
  fit), (2) flow-based non-rigid refinement for the residual.

## Realistic synthetic benchmark (`bench_synthetic.py --ct`)

The first synthetic pairs warped the frame *with its noise*, so the noise
moved with the image and became easy texture. Real CT background noise
changes from frame to frame. New scenarios: the source is denoised
(σ = 1.5) and independent CT-level noise (std 0.027, measured on the frames)
is added to each frame; `ct_realistic` also composites dark, sharp-edged
silhouettes moving 10-60 px as a separate layer (occlusions excluded).

Background EPE (px), frames 0/4/8 of the sample:

| Config | ct_noise | ct_realistic |
|---|---|---|
| TV-L1 λ=5, structure-texture | 0.27 | **0.34** |
| TV-L1 λ=5, Gaussian σ=2 + ST | **0.22** | 0.39 |
| TV-L1 λ=5, Gaussian σ=2 only | 1.00 | 2.64 |
| Farnebäck win 31, ST | 0.36 | 3.07 |
| Farnebäck win 31, none | 0.89 | 1.93 |

* Farnebäck is ruled out: silhouettes contaminate the background by 2-4 px.
* Structure-texture is what matters; Gaussian smoothing alone fails (slow
  brightness drift). A light Gaussian before ST helps slightly with noise.
* No method recovers the silhouettes' own 10-60 px motion (overall p95
  25-45 px). Irrelevant for stabilisation, a limit for restoration (RAFT).

Chosen baseline: **TV-L1, λ = 5, Gaussian σ = 2 px + structure-texture**.

## Flow vs patch NCC on real frames (`validate_flow_vs_ncc.py`, 75 pairs)

| | correlation | median \|flow − NCC\| | per-patch disagreement |
|---|---|---|---|
| dx (across film) | 0.94 | 0.54 px | 1.0 px |
| dy (along film) | 0.70 | 0.50 px | 1.1 px |

Across the film the two independent methods agree: the flow is trustworthy
there. Along the film they mostly agree but some pairs differ by 4-5 px
(aperture problem: few horizontal structures). dy needs a better-constrained
measurement (printed border lines, frame lines, perforations).

## Next

1. Constrain dy: measure on horizontal structures (frame lines, printed
   border top/bottom, perforations), combine with the flow.
2. Decide with PSI the stability target (reproduce the original weave, or
   remove it); it sets the metric for all three branches.
3. From flow to correction: fit a smooth per-frame warp (affine + low-order
   spline) to the reliable flow, apply it in strip coordinates.
4. Cross-check against Lorenzo and Andreas' NCC baseline on the same frames.

## Confidence indicators (`vunroll.flow.confidence`, `eval_confidence.py`)

Indicators, all as uncertainties: forward-backward round-trip error (`fb`),
structure-tensor predicted std per component (`tensor_dy`, `tensor_dx`) and
smallest eigenvalue (`tensor_min`), photometric residual after warping
(`residual`), local temporal change (`change`). Scored with sparsification
curves (AUSE, lower is better) on CT-realistic synthetic pairs from 12 frames
spread over the roll; a linear model of log-error on log-indicators is fitted
on 6 frames and scored on the other 6.

Held-out AUSE, all valid pixels incl. moving silhouettes (mean error ~4 px):

| | EPE | dy | dx |
|---|---|---|---|
| random | 3.56 | 1.93 | 2.43 |
| fb | 0.38 | 0.28 | 0.27 |
| tensor (own direction) | 0.56 | 0.59 | 0.46 |
| residual | 1.88 | 1.21 | 1.22 |
| change | 6.01 | 3.59 | 3.91 |
| **learned combination** | **0.21** | **0.18** | **0.16** |

Mean error of the 50 % most confident pixels: learned 0.21 px, fb alone 0.34 px.

* Correction of an earlier claim: forward-backward is the best *single*
  indicator here, not "blind". Combining it with the tensor and the residual
  still nearly halves the AUSE.
* `change` is worse than random: large temporal change means texture, where
  the flow is accurate. Only useful as an explicit mask, not as a score.
* The per-direction tensor gets the right weights (dy model uses tensor_dy,
  dx model uses tensor_dx).

Real frames (`confidence_real_check.py`, 12 pairs over the roll, 2773 NCC
patches): flow-NCC disagreement on the confident half vs the uncertain half:
dy 0.64 vs 2.16 px, dx 0.64 vs 1.66 px (Spearman 0.51 / 0.34). The ranking
transfers to real data on the background.

Open: on a real pair with moving characters the map still calls the
characters reliable, and the NCC check cannot test them (its patches skip
moving content). Synthetic silhouettes are flat dark blobs; real characters
have outlines and inner lines. Next: moving layers cut from real characters,
and an explicit character/motion mask for stabilisation.

## Which indicators matter (`eval_confidence.py`, importance section)

Standardised coefficient = β × std(log indicator); drop-one = held-out AUSE
of the model refitted without that indicator (full model: EPE 0.208,
dy 0.175, dx 0.163).

| indicator | β·std (EPE) | AUSE increase without it (EPE / dy / dx) |
|---|---|---|
| fb | 1.02 | +0.069 / +0.038 / +0.046 |
| residual | 0.34 | +0.037 / +0.024 / +0.023 |
| change | −0.16 | +0.025 / +0.013 / +0.016 |
| tensor_min | 0.26 | +0.005 / +0.003 / +0.002 |
| tensor_dy, tensor_dx | ≤ 0.2 | ≈ 0 |

Reduced models (held-out AUSE, EPE / dy / dx):

| model | |
|---|---|
| all 6 | 0.208 / 0.175 / 0.163 |
| fb + residual + change + tensor_min | **0.207 / 0.175 / 0.163** |
| fb + residual + change | 0.249 / 0.204 / 0.186 |
| fb + residual | 0.375 / 0.273 / 0.273 |
| fb only | 0.382 / 0.282 / 0.272 |

* Forward-backward carries most of the information.
* The residual helps only together with `change`: alone with fb it adds
  nothing. `change` acts as a texture normaliser (a residual means more
  where the image barely changes); useless as a score on its own.
* The per-direction tensor indicators are redundant with tensor_min
  (correlation 0.82 and 0.62). A 4-indicator model is as good as all 6.

## Character mask (`vunroll.flow.masks`)

Rule: large dark regions (intensity < 0.20) in either frame that move relative to
the background. The global background shift (median patch NCC) is removed
first; a region is kept if changed area / perimeter ≥ 2.5 px (an apparent
displacement, independent of the region's size); regions lying mostly in the
outer 7 % band (printed border, film edge) are dropped; dilation 15 px.

What did not work, and why:
* fraction of the region that changes: a large uniform black character
  shifted by a few px changes only along its outline (synthetic recall 0.18);
* fraction of the *interior* that changes: same problem;
* whole-frame phase correlation for the global shift: pulled by the
  characters and stripes (10-18 px instead of 1-6 px);
* threshold 0.30 for "dark": vignetted background at the frame sides
  enters, and its brightness drift marks a third of the frame.

Synthetic silhouettes (12 frames): mean recall 0.68, 0.98-1.00 on 7 of 12
frames; misses on the dark title card (no contrast) and when a silhouette
merges with a static dark region. Real pairs: moving characters masked, static ones
and borders not, except where a character touches a dark static structure
(the merged region is masked).

Next: fit the per-frame affine to the flow with the mask (and with/without
confidence weights) and measure whether the weights change the result.

## Frozen baseline on the whole roll

Settings: `configs/flow_baseline.json` (confidence model refitted on all 12
synthetic frames with 4 indicators: fb, residual, change, tensor_min).
Entry point `vunroll.flow.pipeline.flow_pair`; all 227 pairs computed with
`scripts/run_flow_roll.py` (~20 s per pair, half-resolution float16 output,
~650 MB), loaded with `vunroll.io.flow.load_flow`.

Comparing roll-wide *medians* of the flow (over all reliable pixels) with
the NCC median (over the background patches NCC keeps) is misleading: on the
first 40 pairs the dy correlation was only 0.29. At the *same locations*
(flow sampled at the NCC patch centres) they agree: correlation 0.92 (dy)
and 0.93 (dx), median difference 0.5 / 1.1 px. The flow median over all
reliable pixels differs from the flow at the NCC patches by 1.5 px in dy:
the along-film motion varies across the frame (the non-rigid part), so
different pixel sets give different medians.

Whole-roll results (`experiments/summarize_flow_roll.py`, `results/flow_roll/`):

* 227 pairs, all values finite; one pair without enough NCC patches.
* Flow vs NCC at the same locations (every 6th pair, 37 pairs): correlation
  0.91 (dy) / 0.93 (dx), median difference 0.40 / 0.43 px.
* Reliable pixels (no character, predicted error < 1 px): median 41 % of the
  frame, 10th percentile 17 %.
* Character mask: median 5 % of the frame, 90th percentile 21 %.
* **Known failure: the end title card** (dark background, pairs 205-226):
  the whole dark background passes the "dark" threshold and the mask covers
  50-90 % of the frame (pairs 205, 207, 209, 211, 213, 215, 216, 226).
  Ignore the mask there; the title card is static anyway.
* Pairs with < 10 % reliable pixels: 0, 49, 89, 111, 128, 129 and the title
  card. The along-film median of the flow has isolated spikes (up to ~20 px,
  e.g. pairs 47, 110, 123, 128) that the NCC median does not show: either
  locally different motion or flow errors; to inspect before using dy there.
