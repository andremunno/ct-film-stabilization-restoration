# Optical-flow stabilization and restoration of film scanned by X-ray CT

CS-433 (EPFL) Project 2, with SDSC and PSI. Team: Andrea Munno, Lorenzo Redighieri, Andreas Caeyman.

Old film sticks until its roll can no longer be opened, but it can be scanned closed, with X-rays. A 16 mm cartoon roll was scanned with
synchrotron CT at PSI and unrolled virtually by Kai Wen Li (ETH/PSI master's thesis, 2026). We start from the unrolled strip and

1. **stabilize** it: cut out the frames losslessly, measure their motion with optical flow and remove
   the jitter, drift and local wobble that the unrolling adds (*flowlock*: joint alignment of the frames of a shot, as in image mosaics, adapted to this film);
2. **restore** it: remove scratches, specks and noise with MambaOFR, which we trained ourselves (the
   authors publish no weights), and study which optical flow it should align frames with.

## Results that anybody can reproduce

The CT roll belongs to PSI and cannot be published. The same code, with the same settings, runs here on two films that can be shown;
`bash scripts/reproduce_public.sh` downloads or makes them and repeats every number below.

![One frame, and the mean of the shot before and after stabilization](docs/figures/public_films.png)
*In the mean of a whole shot, what stands still is sharp. Bottom: Big Buck Bunny, (c) 2008 Blender Foundation, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/),
damaged and scanned by us.*

**A simulated CT roll.** 120 frames of an open cartoon are damaged with dust, hairs and scratches from scans of real film, moved by known maps, wound into a
spiral, projected with photon noise, reconstructed and unrolled. So the true motion and the clean film are known
([how it is made, sources, licences](docs/simulated_ct.md)). **An unsteady public film**: trucks crossing a desert, 1950s; we measure the motion of the bushes in
the foreground ([details](docs/stabilization.md#a-public-film)).

Stabilization, RMS error in px:

| | Simulated roll, where the background has edges | Simulated roll, whole frame | Public film |
|---|---|---|---|
| Input | 20.2 | 20.2 | 19.6 |
| vid.stab (ffmpeg), the better of two modes | 17.2 | 17.4 | 25.7 |
| flowlock, step 2: chained affines | 9.6 | 12.9 | 12.1 |
| **flowlock, step 3: global path** | **2.8** | **4.2** | **0.9** |
| flowlock, step 4: local field | 6.9 | 9.1 | 4.5 |

Step 4 is made for strips that are bent, like the CT roll. Here it follows part of the large moving objects: on such film stop after step 3.

Restoration of the stabilized roll, against the clean film. Both columns in % count pixels that are wrong by more than 25 grey levels: among those with added
damage, and among those of the moving bird:

| Network | Flow at inference | Damage left (%) | - on still parts | - on the moving bird | Moving parts altered (%) | PSNR (dB) |
|---|---|---|---|---|---|---|
| Input (stabilized, not restored) | - | 100 | 100 | 100 | 1.8 | 27.7 |
| MambaOFR, authors' recipe (90k iterations) | RAFT | 15.1 | 5.9 | 45.9 | 6.2 | 30.0 |
| | TV-L1 | 12.6 | 4.3 | 43.6 | 6.8 | 29.8 |
| Fine-tuned with RAFT | RAFT | 10.4 | 2.7 | 37.2 | 5.8 | 30.1 |
| | TV-L1 | **8.4** | **1.5** | **35.0** | 6.3 | 29.9 |
| Fine-tuned with TV-L1 | RAFT | 15.7 | 6.4 | 46.7 | **4.5** | 30.2 |
| | TV-L1 | 12.4 | 3.7 | 44.8 | 4.6 | **30.3** |

![The simulated roll restored, next to the clean film](docs/figures/simulated_restored.png)
*Network fine-tuned with RAFT. On the still parts the damage goes; on the moving head some stays. Big Buck Bunny, (c) 2008 Blender Foundation, CC BY 3.0.*

Every network removes 84-92 % of damage that it never saw in training: 94-98 % on the still parts, but only 53-65 % on the moving bird. Every one also alters what
moves. TV-L1 cleans better than RAFT here; in what they alter the two are close, because the bird is soft and grey. On the line drawings of the CT roll, where black areas move fast, TV-L1 erases far more
([why](docs/roll_results.md)), and there we recommend RAFT.

**On the CT roll of PSI** flowlock reduces the drift of the background from 36-37 px to 1-2 px. All its results, with the choice of the optical flow for the
restoration and what the restoration erases: [docs/roll_results.md](docs/roll_results.md).

## Setup

Python 3.10 or later:

```bash
git clone https://github.com/andremunno/ct-film-stabilization-restoration
cd ct-film-stabilization-restoration
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest -q                # about 30 s
```

The tests need no data: `tests/test_pipeline.py` runs flow, stabilization and the restoration input
end to end on a small synthetic film. Tests that need PyTorch are skipped without it
(`pip install -e ".[dev,restoration]"` adds it). Stabilization runs on a CPU. MambaOFR needs an
NVIDIA GPU and its own environment ([docs/restoration.md](docs/restoration.md)).

## Data and weights

The CT roll comes from PSI and is not in this repository, nor are frames of it. Repeating our results on it needs two files
from the PSI team:

| File | Content |
|---|---|
| `wholeroll_restitch_healouter_tw3_bandfix_16bit.tif` | The unrolled strip (restitched version, 2361 x 259301 px, 16 bit) |
| `border_track.npz` | Position of every frame on the strip, measured by Kai Wen Li |

The generators we trained (34 MB each) are attached to the [release](../../releases) of this repository. They were
trained on REDS clips and synthetic defects only, never on the film:

| File | SHA-256 | Use |
|---|---|---|
| `mambaofr_90k_G.pth` | `8df2afbb8df317e8e5d978c271e2afaf99b351d64ffd1579651924d3c54f4486` | MambaOFR, authors' recipe, iteration 90k |
| `mambaofr_ft_raft_16k_G.pth` | `a822ad7b3316f213567657cf61aafcaaa1f81bd7e460aaf80efc010ad1e19646` | **Recommended**: fine-tuned with RAFT |
| `mambaofr_ft_tvl1_16k_G.pth` | `f1e7717b5a932eb69a40bee9c7d22e3b6fc54a67e7a71c4f5cf4eb38fbd9df19` | Fine-tuned with TV-L1 |

## Reproduce the results

**Without the PSI data** (CPU, about 45 minutes on two cores; needs git, curl, a C compiler, and ffmpeg for the baseline):

```bash
bash scripts/reproduce_public.sh             # download the sources, make the roll, stabilize, measure, draw the figure
```

The sources are pinned by commit and checksum, and all the random numbers by seed. Everything goes to `data/`. One step alone:
`bash scripts/reproduce_public.sh roll` (or `download`, `film`, `figure`).

**Restoration** (NVIDIA GPU, a few minutes). Make the MambaOFR environment ([docs/restoration.md](docs/restoration.md)), download the weights of the release, then:

```bash
MAMBAOFR=~/MambaOFR WEIGHTS=~/weights bash scripts/reproduce_public.sh restore
```

It runs the three networks with both flows on the simulated roll and scores them against the clean film.

**On your own film**, the same steps one by one:

```bash
# frames: a folder with frames_uint16.npy (frames, rows, columns) and meta.json; see save_stack in experiments/public_film.py
python scripts/run_flow_roll.py --frames FRAMES --out FLOW                                                    # TV-L1 flow
python scripts/stabilize_flow.py all --frames FRAMES --source FRAMES_WITH_MARGIN --flow FLOW --out STAB       # flowlock
python scripts/stabilize_flow.py render --frames FRAMES --source FRAMES_WITH_MARGIN --flow FLOW --out STAB
python scripts/restoration/prepare_mambaofr.py frames --stack STAB --plan STAB/plan.json --out PNG            # input of the network
python scripts/restoration/run_mambaofr.py --mambaofr ~/MambaOFR --weights mambaofr_ft_raft_16k_G.pth \
    --frames PNG/mickey --flow raft --out RESTORED
```

**With the PSI data**: [docs/roll_results.md](docs/roll_results.md#commands).

Training and fine-tuning MambaOFR (4 GPUs, SLURM) is described step by step in
[docs/restoration.md](docs/restoration.md).

## Repository

| Location | Content |
|---|---|
| `src/vunroll/io/` | Frame and flow loaders: the interface between all the parts |
| `src/vunroll/flow/` | TV-L1 flow, its predicted error, character masks, patch NCC ([notes](docs/flow.md)) |
| `src/vunroll/stabilization/` | flowlock and the stabilization metrics; `ncc_baseline/` is the earlier patch-NCC method |
| `src/vunroll/restoration/` | Our flow inside MambaOFR, fine-tuning dataset, decoys, restoration metrics |
| `src/vunroll/synthetic/` | Frame pairs with a known flow, for tests and benchmarks |
| `scripts/` | The steps above; `restoration/` (with the SLURM jobs in `kuma/`), `ncc_baseline/` |
| `experiments/` | Comparisons behind our choices ([index](experiments/README.md)) |
| `configs/` | Settings and the benchmark split |
| `docs/` | Methods, saved measurements, lab notes |
| `tests/` | Unit tests and the end-to-end test |

Minimal use of the loaders:

```python
from vunroll.io.flow import load_flow
from vunroll.io.frames import load_frames

frames = load_frames("data/frames/restitch_borderlock")
image0, image1 = frames.pair(104)  # float32 in [0, 1], on one intensity scale
pair = load_flow("data/flow/restitch_borderlock").pair(104)
flow, reliable = pair["flow"], pair["reliable"]  # (dy, dx) in full-resolution px, on the half-resolution grid
```

## External code, models and data

- **Kai Wen Li**, virtual unrolling (ETH/PSI, 2026): the strip and the position of the frames on
  it, which are our input. None of his code is included here.
- **MambaOFR** (Mao et al., CVPR 2025), [MaoAYD/MambaOFR](https://github.com/MaoAYD/MambaOFR) at commit `0a53f6d`:
  network, training code and degradation model. Not copied here: `scripts/restoration/kuma/` downloads and patches it.
- **RAFT** (Teed and Deng, ECCV 2020): the flow network inside MambaOFR, with its published weights.
- **TV-L1** (Zach et al., 2007) from scikit-image; **DIS** flow and RANSAC from OpenCV.
- **REDS** (Nah et al., CVPRW 2019): training clips.
- **Big Buck Bunny**, (c) 2008 Blender Foundation, CC BY 3.0; **FilmDamageSimulator** (Ivanova et al., Computer Graphics Forum 2023), MIT: film and damage of the
  simulated roll. The public film comes from the examples of **DeepRemaster** (Iizuka and Simo-Serra, SIGGRAPH Asia 2019). They are downloaded, not copied here.

The code is under the [MIT license](LICENSE).

## AI tools

We used Claude (Anthropic) to write, refactor and document a large part of this code. We checked it, ran the experiments and take responsibility for it.
