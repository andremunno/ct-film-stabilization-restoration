# Results on the CT roll of PSI (228 frames)

These are our results on the CT roll. The film belongs to PSI and cannot be published, so they can be repeated only with the data of PSI
(commands at the end of this page). What anybody can repeat is in the [README](../README.md). There is no clean or perfectly still version of
this film, so the tables are no-reference measurements.

**Stabilization.** Drift: RMS distance of the background from its shot reference. Pairs: median motion left
between consecutive frames, on 174 pairs, and on the 38 of them where patch matching finds no valid affine. All in
pixels (frames are 1175 x 1593 px). Details: [docs/stabilization.md](stabilization.md),
numbers: [stabilization_ablation.json](stabilization_ablation.json).

| | Drift, frames 0-129 | Drift, 130-216 | Pairs, all | Pairs, NCC fails |
|---|---|---|---|---|
| Input, border lock of K. Li | 36.3 | 37.2 | 6.26 | 8.55 |
| vid.stab (ffmpeg) | 27.6 | 9.4 | - | - |
| Baseline: patch NCC, locked affine | 18.4 | 16.1 | 2.19 | 8.30 |
| Flow affines, chained | 13.9 | 8.0 | 2.29 | 3.71 |
| + global path | **1.5** | **1.0** | 2.47 | 3.99 |
| + local field (**flowlock**) | 1.9 | **1.0** | **1.78** | **2.58** |

The method in one page: [src/vunroll/stabilization/README.md](../src/vunroll/stabilization/README.md). On an unsteady public film it reduces the
motion of the background from 19.6 to 0.9 px ([details](stabilization.md#a-public-film)).

**Restoration.** Network and flow used at inference; lower is better. "Moving black faded" is the share of the black
areas of moving characters that the network turns grey; the other columns are measured inside the picture (without the film
edge) and only see still pixels or whole frames.
Details: [docs/restoration.md](restoration.md), all numbers and tests:
[restoration_metrics.json](restoration_metrics.json).

| Network | Flow at inference | Defects left (%) | Change between frames | Flicker | Moving black faded (%) |
|---|---|---|---|---|---|
| Input (stabilized, not restored) | - | 5.74 | 8.74 | 7.82 | - |
| MambaOFR, authors' recipe (90k iterations) | RAFT | 0.43 | 2.99 | 2.23 | 5.8 |
| | TV-L1 | 0.40 | **2.93** | 2.15 | 16.1 |
| Fine-tuned with RAFT | RAFT | 0.38 | 3.04 | 1.91 | 6.4 |
| | TV-L1 | **0.36** | 3.06 | **1.84** | 15.7 |
| Fine-tuned with TV-L1 | RAFT | 0.53 | 3.78 | 2.06 | **3.8** |
| | TV-L1 | 0.52 | 3.80 | 2.04 | 7.0 |
| Fine-tuned with RAFT and decoys | TV-L1 | 0.41 | 3.30 | 2.06 | 8.7 |

At inference RAFT is the better flow: on the still background the two score almost the same, and TV-L1 fades 1.8 to 2.8 times as much of the moving
characters. Its slightly lower mean of defects comes from six frames (49-54) with flying stars, which RAFT keeps, TV-L1 erases and the metric
counts as defects. In training there is a trade-off: the network fine-tuned with TV-L1 leaves more defects and fades less of the moving black. We recommend RAFT at inference, with the network
fine-tuned with RAFT for a cleaner picture, or the one fine-tuned with TV-L1 where losing a drawing is worse than leaving some dust.
Known costs, checked against an optical scan of the same film ([details](restoration.md#what-restoration-changes-against-the-optical-scan)): drawn stars
and action lines can disappear, black areas that move fast can turn grey, and faint background drawing loses about 10 % of its contrast.

## Commands

From the repository root. Every script has `--help`; the defaults are the paths used here.

```bash
# 1. Frames from the strip: lossless uint16, without and with the margin stabilization needs (2.3 GB)
STRIP=wholeroll_restitch_healouter_tw3_bandfix_16bit.tif; TRACK=border_track.npz
python scripts/export_frames.py --strip $STRIP --track $TRACK --out-dir data/frames/restitch_borderlock
python scripts/export_frames.py --strip $STRIP --track $TRACK --pad-y 260 --pad-x 150 \
    --out-dir data/frames/restitch_borderlock_padded

# 2. TV-L1 flow of the 227 consecutive pairs (about 20 s per pair on one core; --start/--stop to parallelize)
python scripts/run_flow_roll.py

# 3. Stabilization (about 4 min), then the stabilized frames in results/flow_stabilization_restitch/
PADDED=data/frames/restitch_borderlock_padded
python scripts/stabilize_flow.py all --source $PADDED
python scripts/stabilize_flow.py render --source $PADDED

# 4. Stabilization table, and a side-by-side video
S=results/flow_stabilization_restitch
python experiments/stabilization_ablation.py --out results/stabilization_ablation.json
python scripts/compare_video.py --source $PADDED --stage flowlock $S/transforms.npz $S/local_fields.npy \
    --out results/comparison.mp4

# 5. Input of the restoration: 8-bit frames per shot and TV-L1 flows in both directions
python scripts/restoration/prepare_mambaofr.py frames --out data/restoration/png
python scripts/restoration/prepare_mambaofr.py flows --out data/restoration/flows

# 6. Restoration (GPU, in the MambaOFR environment). --flow ours --flows data/restoration/flows: our TV-L1 instead
python scripts/restoration/run_mambaofr.py --mambaofr ~/MambaOFR --weights mambaofr_ft_raft_16k_G.pth \
    --frames data/restoration/png/mickey --flow raft --out results/restoration/ft_raft_raft

# 7. Restoration table; add name=folder for other runs and a:b to compare two of them
python scripts/restoration/roll_metrics.py --input data/restoration/png/mickey \
    --results ft_raft_raft=results/restoration/ft_raft_raft --out results/restoration/roll_metrics.json
```
