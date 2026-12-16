# Optical flow benchmark: reference numbers for the classical baseline

> Lab log written during development (12 Nov 2026), on the first strip (`gtfree_borderlock`).
> Not updated since, except for file paths.

Fixed benchmark, `configs/benchmark_split.json`. The roll has few scenes,
split at frame cuts:

| group | frames | content | use |
|---|---|---|---|
| adapt | 0-129 | wide shot, two characters | adapting learned methods (RAFT) |
| **test** | **130-199** | close-up, one character | **all reported comparisons** |
| dark | 200-227 | iris-out and title card on dark background | reported separately |

Limitation: one roll, two usable scenes. The test scene is unseen content
for a method adapted on the adapt scene, so it also measures generalisation
across shots, but not across rolls.

## Synthetic pairs (`experiments/bench_roll.py`)

One pair per frame and scenario, regenerated deterministically from
(frame, scenario, seed = 100000 + 10·frame + scenario index). Scenarios:
`ct_noise` (denoised source, independent CT-level noise per frame, affine +
smooth waves + seam bands) and `ct_realistic` (the same plus three dark
silhouettes moving 10-60 px). Background = valid pixels outside silhouettes.

**Test group (70 frames)**

| method | bg EPE ct_noise | bg EPE ct_realistic | bg > 1 px (realistic) | silhouettes EPE | s / pair |
|---|---|---|---|---|---|
| zero flow | 3.39 | 3.50 | 94.1 % | 35.0 | - |
| **TV-L1 baseline** | **0.236** | **0.425** | **6.5 %** | **31.2** | 7.4 (CPU) |

Other groups (TV-L1): adapt 0.227 / 0.421; dark 0.472 / 0.574.

## Real pairs (`experiments/real_agreement_roll.py`)

Flow sampled at the centres of the background patches kept by patch NCC
(independent estimate); NCC is not ground truth, so this is agreement, not
error.

**Test group (70 pairs, 9869 patches)**

| method | corr. per pair dy / dx | median diff per pair dy / dx | median diff per patch dy / dx | patches within 1 px |
|---|---|---|---|---|
| **TV-L1 baseline** | 0.94 / 0.98 | 0.51 / 0.42 px | 1.24 / 0.90 px | 29 % |

Other groups: adapt 0.80 / 0.91 corr.; dark 0.31 / 0.96 (dy unreliable on
the dark background).

## Reading

* On the background TV-L1 removes ~93 % of the error of doing nothing; its
  remaining error is sub-pixel.
* It does not follow large independent motion (silhouettes: 31 px vs 35 px
  for zero flow). This is where a learned method should gain, and what the
  restoration branch needs.
* For RAFT (pretrained, then adapted on the adapt group only), report the
  same columns on the test group.
