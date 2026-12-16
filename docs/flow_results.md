# Optical flow: results

Measured in November 2026 on the first strip (`gtfree_borderlock`), in pixels of the full-resolution frame. Test group = frames 130-199.

## Motion in the CT frames vs the optical scan (whole roll, patch NCC)

| | typical shift across / along | patch disagreement along, after affine |
|---|---|---|
| Optical scan | 1.2 / 1.3 px | 0.75 px |
| CT, border-locked | 2.6 / 1.9 px | 2.5 px |

The CT jitters about twice as much as the original, mostly affine (per-frame
translation and stretch), plus a non-rigid residual ≈ 3× the original.

![](figures/motion_ct_vs_optical.png)

## Flow baseline (TV-L1), test group

| | background, CT noise | background, + moving silhouettes | silhouettes | time / pair |
|---|---|---|---|---|
| Zero flow | 3.39 | 3.50 | 35.0 | – |
| **TV-L1** | **0.24** | **0.43** | **31.2** | 7.4 s |

Real frames, flow vs patch NCC at the same locations (70 pairs):
correlation 0.94 (dy) / 0.98 (dx), median difference 0.51 / 0.42 px.

Confidence: on the 50 % most confident pixels the error drops to 0.21 px
(0.34 px with forward-backward alone).

![](figures/flow_roll.png)

## Why TV-L1 for stabilisation: comparison with RAFT

Added in December 2026 (`experiments/bench_raft.py`, [flow_raft_tvl1.json](flow_raft_tvl1.json)): the same kind of synthetic pairs, made from
18 stabilized 8-bit frames of the test shot (130-196). RAFT is the network inside MambaOFR; both methods work at half resolution.

| | background, CT noise | background, + moving silhouettes | silhouettes | time / pair (2 CPU cores) |
|---|---|---|---|---|
| Zero flow | 3.16 | 3.61 | 37.0 | - |
| **TV-L1** | **0.23** | **0.34** | 33.5 | 7.1 s |
| RAFT | 0.45 | 0.45 | **5.1** | 6.0 s |
| RAFT, smoothed input | 0.43 | 0.44 | 5.2 | 6.1 s |
| RAFT, input of TV-L1 (blur + texture) | 0.54 | 0.56 | 5.1 | 8.8 s |

TV-L1 is more precise on the background (18 and 16 of 18 pairs, p < 1e-4), which is all that stabilisation needs; RAFT is far better on
what moves, which is why restoration is tested with both ([restoration.md](restoration.md)).

## Known issues

- Silhouettes / characters' large motion not followed (room for RAFT).
- dy less constrained; spikes on pairs 47, 110, 123, 128.
- Character mask fails on dark backgrounds (pairs 205-226).
- One roll, two usable scenes.
