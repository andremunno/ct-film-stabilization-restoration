# The simulated roll

PSI lists [tomographic data of film rolls](https://doi.org/10.16907/3f83988b-a2eb-4bec-a251-536a8fe2410c), but for no scan, ours included, are the true motion and the clean film known. Li's thesis (ETH, 2026)
also winds a known strip into a spiral, to test the unrolling, and gives it grey levels directly; here the projections, the photon noise and the reconstruction are simulated too, and the frames move by known maps.
`experiments/simulated_ct.py` makes a roll where both are: an open cartoon is damaged, shaken, wound up, scanned by a
simulated CT and unrolled. flowlock and the restoration networks then run on it with the settings of the real roll.

## Sources

| What | Where | Version | Licence |
|---|---|---|---|
| Big Buck Bunny, first 30 s, 1080p | [bower-media-samples/big-buck-bunny-1080p-30s](https://github.com/bower-media-samples/big-buck-bunny-1080p-30s), `video.mp4` | commit `bbe70105`, SHA-256 `07b756a4c7b481829776645c153167ca14c9df802ddbea7dffda3d817aa5261a` | (c) 2008 Blender Foundation, [CC BY 3.0](https://peach.blender.org/about/) |
| Scans of empty, dirty 35 mm frames, with outlined artefacts | [daniela997/FilmDamageSimulator](https://github.com/daniela997/FilmDamageSimulator), `scans/` (Ivanova, Williamson, Henderson, Computer Graphics Forum 42(2), 2023) | commit `bffc4655` | MIT |

Neither source was used to train the networks or to choose any setting.

## Commands

```bash
export PYTHONPATH=src:experiments; D=data/simct
python experiments/simulated_ct.py make --video video.mp4 --scans FilmDamageSimulator/scans --out $D   # 6 min, needs a C compiler
python scripts/run_flow_roll.py --frames $D/frames --out $D/flow                                       # 10 min
python scripts/stabilize_flow.py all --frames $D/frames --source $D/frames_padded --flow $D/flow --out $D/stab
python experiments/simulated_ct.py measure --out $D      # true error of every step, and of vid.stab (needs ffmpeg)
python experiments/simulated_ct.py export --out $D       # what the networks read, and the truth in the same coordinates
# restoration on a GPU: FRAMES=$D/export/frames FLOWS=$D/export/flows scripts/restoration/kuma/infer.sbatch
python experiments/score_simulated_ct.py $D/export NAME=<folder of restored PNG> ...
```

All random numbers have fixed seeds: two runs of `make` on one machine gave identical files (`frames/frames_uint16.npy`: SHA-256
`8f2c0961...`). Another processor can round differently.

## Stabilisation: true error in px (RMS)

| | whole frame | where the background has edges (15 %) |
|---|---|---|
| input | 20.2 | 20.2 |
| step 2, chained affines | 12.9 | 9.6 |
| **step 3, global path** | **4.2** | **2.8** |
| step 4, local field | 9.1 | 6.9 |
| vid.stab, `tripod` | 20.7 | 20.7 |
| vid.stab, `smoothing=0` | 17.4 | 17.2 |

Step 4 is made for bent strips; this one is not bent, and the field follows the bird. As on the [public film](stabilization.md#a-public-film)
it should be left out, so `export` uses step 3. That vid.stab fails was checked with the patch drift (`drift.py`), which does not use the known maps: 12-19 px.

## Restoration: against the clean film

`score_simulated_ct.py` on all 120 frames ([simulated_ct_restoration.json](simulated_ct_restoration.json), with the values per frame and the paired Wilcoxon tests):

| Network | Flow at inference | Damage left (%) | - on still parts | - on the moving bird | Moving parts altered (%) | PSNR (dB) |
|---|---|---|---|---|---|---|
| Input (stabilized, not restored) | - | 100 | 100 | 100 | 1.8 | 27.7 |
| MambaOFR, authors' recipe (90k iterations) | RAFT | 15.1 | 5.9 | 45.9 | 6.2 | 30.0 |
| | TV-L1 | 12.6 | 4.3 | 43.6 | 6.8 | 29.8 |
| Fine-tuned with RAFT | RAFT | 10.4 | 2.7 | 37.2 | 5.8 | 30.1 |
| | TV-L1 | **8.4** | **1.5** | **35.0** | 6.3 | 29.9 |
| Fine-tuned with TV-L1 | RAFT | 15.7 | 6.4 | 46.7 | **4.5** | 30.2 |
| | TV-L1 | 12.4 | 3.7 | 44.8 | 4.6 | **30.3** |

- **Where.** On still parts 94-98 % of the damage goes, on the moving bird 53-65 %: there the neighbouring frames are harder to align.
- **Flow at inference.** TV-L1 leaves less damage than RAFT with all three networks (in 95, 96 and 107 of 119 frames, p < 1e-12), on the still
  parts (p < 1e-12) and on the bird (p < 1e-4). It alters the bird about as much as RAFT: RAFT is
  better over all the pixels, but not frame by frame (TV-L1 is better in 63, 53 and 57 of 120 frames; p = 0.71, 0.02, 1.0). On the CT roll the defects of the still background
  are equal and the moving black is very different (6 against 16 %). Two differences: there the clean film is unknown and the defects are estimated from the neighbouring frames, and
  the characters are black on white and move fast, while the bird is grey and soft.
- **Network.** The trade-off of the CT roll is the same: fine-tuning with RAFT removes more damage than 90k (113 of 119 frames, p = 2e-20) and than
  fine-tuning with TV-L1 (114 of 119, p = 7e-21), which alters less of what moves (113 of 120 frames, p = 5e-19).
- **Cost.** All the networks alter what moves more than the input does (4.5-6.8 against 1.8 %).

## What is simplified

The spiral is perfect and known (a real roll is deformed, and its unrolling is the hard part), the beam is monochromatic, the detector ideal.
The shake is added to the strip, it does not come from errors of the unrolling. The photon count was set so that the noise is that of the roll.
