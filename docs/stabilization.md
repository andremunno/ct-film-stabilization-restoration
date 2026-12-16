# Stabilization: flowlock

Code: `src/vunroll/stabilization/flowlock.py` (cuts, pair affines, local field, rendering),
`pathsolve.py` (global path), `fields.py` (smooth local fields); runner `scripts/stabilize_flow.py`;
settings [stabilization_flow.json](../configs/stabilization_flow.json). Metrics: `drift.py`,
`metrics.py`, `flow_audit.py`. The earlier patch-NCC method is in [ncc_baseline](ncc_baseline/README.md).

| Step | What | Code |
|---|---|---|
| 0 | Margin around every frame | `scripts/export_frames.py --pad-y --pad-x` |
| 1 | Shot cuts, detected from the flow | `flowlock.find_cuts` |
| 2 | A RANSAC affine per pair, chained within each shot to one fixed reference | `flowlock.pair_affine`, `locked_affines` |
| 3 | Global path: long-range flow ties every frame to the others, removing drift | `pathsolve.py` |
| 4 | Damped local field for the non-affine wobble | `flowlock.update_field` |
| 5 | Margin check and one final resampling of the source frames | `flowlock.required_padding`, `render` |

Coordinates are `(y, x)`: `y` along the film, `x` across it. A backward field `F` samples
`output(p) = input(p + F(p))`; affines are homogeneous `(y, x, 1)` matrices.

## Method

Each frame n is mapped to the output by a backward map `B_n(p) = A_n(p + F_n(p))`: an affine
`A_n` for the global motion and a smooth field `F_n` for what an affine cannot explain. Every shot
is locked to one fixed reference, so the oscillation is removed rather than smoothed. All motion
is estimated from optical flow; patch NCC is used only to evaluate.

**0. A margin around every frame.** The frames are cut from the strip at a fixed pitch, but the
real frame spacing differs by about 2 px per frame. Once a shot is locked, the cut runs out of
picture and black wedges appear at the frame edges. `export_frames.py --pad-y --pad-x` re-exports
the same pixels (bit-identical) with a margin; step 4 prints the margin a roll needs.

**1. Shot cuts.** A pair is a cut when almost none of its flow is reliable and the image gradients
of the two frames are decorrelated. On this roll: after frames 129 and 216 (the old manual cut at
199 is the same shot; the iris-out starts there).

**2. Pair motion.** For every pair, a RANSAC affine is fitted to the TV-L1 flow at pixels whose
predicted error is below 1 px. Unlike patch NCC, this also works on flat, dark or fast-changing
frames: on the pairs where the affine NCC fit was rejected (about 41%), 48% of the background
still has reliable flow. The affines are chained within each shot, and a constant reference per
shot is chosen to keep the frame boundary as still as possible (`shot_reference`).

**3. Global path.** A chain lets a small error per pair add up: about 0.3 px per pair became
20-40 px of slow drift over a 130-frame shot, invisible to consecutive-pair metrics. The frames
are therefore pre-stabilized with the chained affines, and dense flow (DIS) is measured between
frames 1, 2, 4, ..., 64 apart. Points are kept where forward and backward flow agree, the image has
texture and the motion follows a common affine; an interior margin cuts away film-fixed features
(frame edges). One correction affine per frame is then solved for all these measurements at once
(sparse robust least squares, Huber loss), so every frame is tied to frames far away and the error
cannot accumulate. All thresholds are fractions of the frame diagonal.

**4. Local wobble.** For each pair, the flow is followed through the current maps; what remains is
interpolated into a smooth field (`fields.fit_field`) and added to the previous
field, damped by `rho = 0.9` per frame so it cannot drift either. Updates that fold or move more
than 64 px are rejected.

**5. Output.** The affine and the field are composed and each source frame is sampled once.

No character mask is used. Moving figures fail the RANSAC consensus of steps 2-3 and the
neighbour consensus of step 4; an ablation confirmed that removing the masks changes nothing
measurable (below).

## Results on the first strip (method development)

These numbers come from the first strip (`gtfree_borderlock`), the one the NCC baselines were run on;
the results on the current input are [below](#results-on-the-restitched-roll-current-input).

Measured on full-resolution frames; all numbers are in
[stabilization_metrics.json](stabilization_metrics.json). v1 is the method without step 3 (and with
character masks), v2 the current one.

**Long-range drift** (`vunroll.stabilization.drift`): every 4th frame is matched against the middle
frame of its shot with large patches and a wide search; RMS of the background trajectory around
its mean, and its peak.

| Shot | Raw frames | v1: chained affines | v2: global path |
|---|---|---|---|
| Frames 0-129 | 36.0 px (70 px peak) | 20.7 px (41 px) | **1.9 px (4.8 px)** |
| Frames 130-216 | 37.6 px (69 px) | 6.8 px (12 px) | **1.3 px (2.3 px)** |

The raw values are a lower bound: the search window is ±79 px.

**Consecutive pairs**, with the validation NCC (median over pairs of the median background
displacement, on anchors common to both stages; groups from
[benchmark_split.json](../configs/benchmark_split.json)):

| Group | v1 | v2 |
|---|---|---|
| Development (frames 0-129) | 1.93 px | **1.74 px** |
| Held-out (130-199) | 2.25 px | **2.19 px** |
| Dark (200-227) | 2.12 px | **2.00 px** |

Compared with the unstabilized frames, v1 had already brought the pairs the affine NCC fit
rejects from 5.28 to 2.66 px (held-out, better on 27 of 28 pairs), from 4.64 to 2.52 px
(development) and from 9.29 to 3.76 px (dark). The output covers 100% of the frame area.

**Character masks.** Removing them from the affines, the local field or both changed the NCC by
less than 0.1 px in every group, so the current method uses none and makes no assumption about
cartoons.

The first strip needs explicit paths, since the scripts default to the restitched roll:

```bash
G=data/frames/gtfree_borderlock; S=results/flow_stabilization
python scripts/stabilize_flow.py all --frames $G --flow data/flow/gtfree_borderlock --source ${G}_padded --out $S
python experiments/drift_eval.py --raw --frames $G --source ${G}_padded --plan $S/plan.json \
    --stage v2 $S/transforms.npz $S/local_fields.npy --out results/drift.json
python experiments/compare_stages.py --source ${G}_padded --out results/compare.json \
    --stage recovery results/stabilized_ncc_locked/transforms.npz results/stabilized_ncc_recovery_full/local_fields.npy \
    --stage v2 $S/transforms.npz $S/local_fields.npy
```

## Results on the restitched roll (current input)

PSI provided a restitched version of the same roll (`wholeroll_restitch_healouter_tw3_bandfix_16bit.tif`:
restitched tomogram, healed outer ends, band correction). Its frames are cut at the same positions (old and
new frames differ by at most ~3 px), and the whole pipeline runs with the same settings. The vertical streaks
of the first frames are mostly gone. Shot cuts are identical (after frames 129 and 216); path residuals
0.86 / 0.86 / 0.67 px.

| Drift (RMS / peak, px) | shot 0-129 | shot 130-216 |
|---|---|---|
| Raw frames | 36.3 / 70.9 | 37.2 / 68.0 |
| v2, first strip | 1.85 / 4.8 | 1.27 / 2.3 |
| v2, restitched roll | 1.85 / 3.8 | 0.98 / 2.0 |

Differences of a few tenths of a pixel are within run-to-run variation (the path step sees the
padded frames, so the padding width alone moves these numbers by ~0.1-0.3 px). Measured with:

```bash
python experiments/drift_eval.py --raw --out results/drift_restitch.json --stage flowlock \
    results/flow_stabilization_restitch/transforms.npz results/flow_stabilization_restitch/local_fields.npy
```

Two references, with the same drift measure:

| Drift (RMS, px) | shot 0-129 | shot 130-216 |
|---|---|---|
| vid.stab (ffmpeg), `smoothing=0` | 27.6 | 9.4 |
| vid.stab, tripod mode | 35.4 | 18.3 |
| Optical scan of the same film, locked on its perforations (half resolution, frames up to 193) | 4.3 | 6.4 |
| flowlock, measured in the same way as the scan | 2.3 | 0.7 |

The raw frames are already corrected by the border lock of K. Li, which fixes the width of the picture. The picture weaves with
respect to the perforations, so a perfect perforation lock would leave more motion than flowlock.

## A public film

`experiments/public_film.py` runs the same code and settings on two shots of a US military film of the 1950s (example clip of
[siggraphasia2019_remastering](https://github.com/satoshiiizuka/siggraphasia2019_remastering), enlarged 3 times). All values are RMS in px
([public_film.json](public_film.json)).

- **Trucks** (140 frames) cross a desert; the picture is unsteady by itself. The true motion is unknown, so the motion left is measured on the
  bushes in the foreground, where no truck passes. The usual drift measure cannot be used here: most of its patches are on the trucks.
- **Sign** (74 frames), almost steady, is moved by a known map (drift 18 and 8 px, jitter, rotation, scale, a wobble) plus noise, so the
  true error can be computed. The trucks were also run with such a shake.

| | Trucks, as it is | Trucks, shaken | Sign, shaken: true error |
|---|---|---|---|
| Input | 19.6 | 23.4 | 19.9 |
| vid.stab, tripod / `smoothing=0` | 25.7 / 40.0 | 20.5 / 42.5 | 12.7 / 3.0 |
| Step 2, chained affines | 12.1 | 26.8 | 6.4 |
| Step 3, global path | **0.9** | **3.1** | 2.7 |
| Step 4, local field | 4.5 | 5.9 | **1.9** |

The global path does most of the work, also with large objects moving in front. The local field helps where the picture is bent (CT roll, shaken
sign) and harms where it is not: next to the trucks it takes part of their motion. For ordinary film, stop after step 3.

## What these measurements can and cannot show

On the CT roll the true motion is unknown: both metrics measure consistency between frames of the same output. The
NCC metric uses a patch matcher independent of the flow the method is fitted to, and the drift
metric uses another one with a wider search, but the same scene was used during development. Shot
cuts and the affine and local-field settings were chosen on this roll (the description in the config
says which); the global path uses only relative thresholds.

## Limits and next steps

- **One roll.** Everything was developed on the Mickey roll. Next: run the method unchanged on a
  second roll.
- **Local field and moving objects.** On the public film the field follows part of the motion of the trucks. It should be used only for strips
  that are bent, or learn to leave out regions that move apart.
- **Static camera.** Locking a shot assumes the camera did not move. A real pan or zoom would be
  cancelled too; a "smooth trajectory" mode for such shots is not implemented.
- **Pixel settings.** Cuts, pair affines and local field still use thresholds in pixels or chosen
  on this roll; making them relative and testing on synthetic drift with known ground truth is next.
