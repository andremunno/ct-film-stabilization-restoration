# Restoration: MambaOFR with RAFT or with our optical flow

Question: does MambaOFR (Mao et al., CVPR 2025, old-film restoration) restore our CT film
better when its frame alignment uses our TV-L1 flow instead of RAFT?

The authors publish code and RAFT weights but no trained MambaOFR, so we train it with their
recipe (REDS clips + synthetic old-film degradations), then run the *same* weights on our
stabilized frames twice: with RAFT and with our flow. The outputs differ only by the flow.

| Piece | Where |
|---|---|
| Flow swap (MambaOFR's `comp_flow` reads our flows) | `src/vunroll/restoration/mambaofr.py`, tests in `tests/test_restoration_mambaofr.py` |
| Our frames and flows in MambaOFR's form | `scripts/restoration/prepare_mambaofr.py` |
| Inference, `--flow raft` or `--flow ours` | `scripts/restoration/run_mambaofr.py` |
| Metrics of the restored roll and paired tests | `src/vunroll/restoration/metrics.py`, `scripts/restoration/roll_metrics.py` |
| Patches to MambaOFR + config for Kuma | `scripts/restoration/kuma/patch_mambaofr.py` |
| Environment and job scripts | `scripts/restoration/kuma/setup_env.sh`, `scripts/restoration/kuma/` |

Checked on CPU before any GPU time: our flows map to MambaOFR's directions and channels
(a known 2 px / 1 px shift gives the same vectors from RAFT and from our TV-L1), the full
inference runs end to end with our flows and never calls RAFT, and the patched training
data loader reads the sampled frames.

**Patch to know about.** Upstream, training clips always start at frame 0 of the REDS clip,
whatever centre frame was drawn (the file list is indexed by position in the window). We fix
this, so our training sees all of REDS; it is a (small) departure from the authors' runs.

## Steps on Kuma

Kuma is the GPU cluster of SCITAS (EPFL); access is through the CS-433 course. The scripts use two folders,
both set by environment variables (the defaults are our group's folders, in `kuma/setup_env.sh` and
`kuma/common.sh`):

- `WORK=/work/cs-433/gruppo-munno` (scripts read `MAMBAOFR_WORK`, not `$WORK`, which SCITAS sets to
  the course folder `/work/cs-433` inside jobs): code, environment, our data and results. Shared by
  the group; the course has 1 TB in total under `/work/cs-433`, so keep large
  datasets out of it.
- `DATA=/scratch/munno/mambaofr-data` (override with `MAMBAOFR_DATA`): REDS and the other training data (scratch is large but
  purges files that are not used for a while; re-download if needed).

Slurm picks the course account automatically; with more than one account add `--account=<name>` to `sbatch`.

**1. Code and our data.** Clone our repository into `$WORK/virtual-unrolling`, then copy the
data that is not in git:

```bash
rsync -av data/frames/restitch_borderlock data/frames/restitch_borderlock_padded <user>@kuma.hpc.epfl.ch:/work/cs-433/gruppo-munno/virtual-unrolling/data/frames/
rsync -av results/flow_stabilization_restitch/{transforms.npz,local_fields.npy,plan.json} <user>@kuma.hpc.epfl.ch:/work/cs-433/gruppo-munno/virtual-unrolling/results/flow_stabilization_restitch/
```

**2. Training data** (into `$DATA`):
- `REDS/train_sharp/000 … 239/` with `00000000.png …`: REDS "train_sharp", from the REDS dataset page (https://seungjunnah.github.io/Datasets/reds.html).
- `REDS_val_degraded/{gt,lq}`: the authors' degraded REDS validation set, `gdown 1LCSyr0fJGSKi_NZ6--rbniaO1n59pGBO`; unzip and point `gt`/`lq` at its clean and degraded folders (or re-run `patch_mambaofr.py` with the right paths).
- `noise_data/`: scratch/dust templates. The ones of "Bringing Old Films Back to Life" are no longer
  downloadable (their link returns 404, issue #33 there), so `setup_env.sh` generates ours with
  `make_noise_data.py`: same folder layout (`001` … `012`), defect types taken from the restitched
  Mickey roll (thin vertical segments, specks and dirt, vertical striation, horizontal ripples and
  bands) plus generic film dirt. Scores on the authors' validation set are therefore not exactly
  comparable with the paper (their validation clips were degraded with the original templates).

**3. Environment** (login node, once): `bash scripts/restoration/kuma/setup_env.sh`. It ends by
printing `mamba_ssm ok`; if the prebuilt `mamba_ssm` wheel does not match the Python version,
it says how to build it on a GPU node.

**4. Our frames and flows** (~15 min): `sbatch scripts/restoration/kuma/prepare_ours.sbatch`.
Renders the stabilized stack if needed, writes 8-bit PNG clips per shot and the TV-L1 flows in
both directions (225 files).

**5. Benchmark** (30 min, 1 L40S): `sbatch scripts/restoration/kuma/bench.sbatch`. Read the
time per iteration in the log and the GPU memory at the end. The full run is 120k iterations on
4 GPUs (20 epochs x 24 000 samples / 4); multiply to get the hours. The course QOS `academic` allows 4 GPUs per user and 3 days per
job, on the L40S partition only (no H100).

**6. Training** (4 L40S): `sbatch scripts/restoration/kuma/train.sbatch`. Checkpoints every
5000 iterations in `$WORK/MambaOFR/OUTPUT/RNN_Swin_4_kuma/models`. If the job reaches its time
limit: `MAMBAOFR_RESUME=latest sbatch scripts/restoration/kuma/train.sbatch` (or a given iteration).
Training images (`training_show_*.png`: clean / degraded / restored) appear in the same folder.

**7. Our frames, two flows**: `ITER=<iteration> sbatch scripts/restoration/kuma/infer.sbatch`
writes `$WORK/results/mambaofr_<ITER>_raft` and `..._ours` (PNG per frame, one `.npy` per shot).
`ours` means our TV-L1 flow. Score them with `scripts/restoration/roll_metrics.py` ([roll_results.md](roll_results.md#commands), step 7).

## Flow fine-tuning: training with the flow used at test time

Above, one network trained with RAFT is run with RAFT and with our TV-L1: the TV-L1 run is at
a disadvantage (the network never saw TV-L1 flows), and with more training the gap shrank
(defects left with TV-L1 / RAFT: 0.58 / 0.77 at 50k, 0.62 / 0.71 at 90k, film edge included). Here both flows get
the same chance: two fine-tunings from the same checkpoint on the same samples, one aligning
frames with RAFT (control), one with our TV-L1; each is then run on the roll with its own flow.

TV-L1 cannot run inside the data loader (already CPU-bound by the degradation model; ~3 s per
REDS-size pair on one core), so the samples are made once: 7 frames, one 256 px crop, upstream
degradation with our templates, TV-L1 both ways on the degraded frames with the roll's settings
(about 3 s per sample on one core, ~1 MB on disk). Fixed degradations mean less variety than
upstream's on-the-fly ones, which is acceptable for a fine-tuning. Pieces:
`scripts/restoration/make_fixed_reds.py`, `src/vunroll/restoration/fixed_reds.py` (dataset, flips
and transposes applied to frames and flows together; tests in `tests/test_fixed_reds.py`),
`scripts/restoration/kuma/patch_finetune.py`, `kuma/make_fixed.sbatch`, `kuma/finetune.sbatch`.

**8. Fixed samples** (4 array tasks of 1 L40S / 8 cores, ~1 h; ~16 GB in `$DATA/fixed_reds`, plus the
TV-L1 of the validation clips in `$DATA/fixed_reds_val_flows`):
`COUNT=16000 sbatch scripts/restoration/kuma/make_fixed.sbatch`

**9. Patch** (login node, once, after `patch_mambaofr.py`):
`python scripts/restoration/kuma/patch_finetune.py $WORK/MambaOFR --fixed $DATA/fixed_reds --val-flows $DATA/fixed_reds_val_flows`
It adds the `REDS_fixed` dataset, the per-batch TV-L1 flows (training and periodic validation),
`MAMBAOFR_INIT=<models folder>:<iteration>` (weights of G and D, new optimizers) and writes
`configs/RNN_Swin_4_ft_raft.yaml` / `RNN_Swin_4_ft_tvl1.yaml` (constant learning rate 5e-5,
checkpoints every 2000 iterations, validation every 4000), identical except for `flow`.

**10. Fine-tunings** (4 L40S each, 4 epochs = 16k iterations, ~11 h; one per user fits the quota):
`FLOW=tvl1 sbatch scripts/restoration/kuma/finetune.sbatch` and `FLOW=raft sbatch scripts/restoration/kuma/finetune.sbatch`.
They start from iteration 90000 of the main run (`INIT=...` to change it).

**11. On our roll**: `RUN=RNN_Swin_4_ft_tvl1 ITER=16000 sbatch scripts/restoration/kuma/infer.sbatch`
and the same with `RUN=RNN_Swin_4_ft_raft`. The comparison that answers the question is
`ft_tvl1` with `ours` against `ft_raft` with `raft`; the other two runs show how much each
network depends on the flow it was trained with.

Result (roll, 228 frames; table in [roll_results.md](roll_results.md), all numbers in
[restoration_metrics.json](restoration_metrics.json)). Defects, change and flicker are measured inside the picture.

- *Flow at inference, still background: almost the same scores.* With 90k and the RAFT fine-tuning, TV-L1 leaves 7 % fewer defects on average
  (0.40 against 0.43 %, 0.36 against 0.38 %), but RAFT is lower in 150 and 159 of 222 frames, and 87 and 94 % of the gain comes from
  frames 49-54, where stars fly off: RAFT keeps them, TV-L1 erases them, and a drawing that lasts one frame counts as a defect.
  Without these frames the means are 0.383 and 0.379 (90k), 0.332 and 0.330 (RAFT fine-tuning). With the film edge included, as we measured
  until 15 Dec, TV-L1 seemed 13-15 % better: about 70 % of that difference was outside the picture.
- *Flow at inference, moving characters: RAFT.* TV-L1 fades 16 % of the moving black, against 6 % with RAFT (p < 1e-5; `black_faded` in
  `roll_metrics.py`), and erases a drawn star that RAFT keeps (`roll_marks.py`). The TV-L1 fine-tuning behaves in the same way (7.0 against 3.8 %).
- *Flow in training: a trade-off.* The RAFT fine-tuning leaves 11 % fewer defects than 90k (189 of 222 frames, p = 7e-25). The TV-L1
  fine-tuning leaves 38 % more than the RAFT one (0.53 against 0.38 %, more in 213 of 222 frames), but with either flow it fades 40-55 % less moving black than the RAFT one: probably it learned to trust the neighbouring frames less.

We recommend RAFT at inference; the choice of the network is between a cleaner picture (RAFT fine-tuning) and the
fewest losses (TV-L1 fine-tuning). What the latter does to the stars and the action lines was not checked with RAFT at inference.
The fine-tuned RAFT network darkens the roll by about 5 grey levels (mean level 137.7, input 142.2); nothing here corrects it.

## Decoys: remove what lasts one frame, keep what persists

On the roll the network also erases real drawn marks (e.g. the lines around Mickey's face near
frame 134): in training, everything that looks like a template is a defect. The fix is in the
data: some samples also get a **decoy**, a template blended into the clean frames that persists
and moves with the scene, so it is in the input *and* in the target. The network can then only
learn "remove what does not follow the scene", not "remove what looks like dust".
`src/vunroll/restoration/decoys.py`:

- same templates, same blending (`addition` / `subtract` / `multiply`) and same stage as the
  defects (on the clean frame, before upstream's blur, noise, JPEG and downsampling), so
  appearance cannot tell decoys from defects; never from folders 001 (moving lines) and 008 (CT
  fields): those are frame-fixed and persistent, and must still be removed;
- carried by the scene: TV-L1 of the clean crops, maps composed so the layer is resampled once;
  a draw is kept only if at least 20 mark pixels stay in view in every frame;
- its own random generator, so a sample with a decoy has exactly the same clip, crop, defects
  and degradation as without one (checked: equal defect masks, LQ differences only near the decoy);
- `degrade_clip` without a decoy is upstream `degradation_video_list_4` bit for bit (test).

**12. Samples with decoys** (same seeds as step 8, half the samples with a decoy):
`DECOYS=0.5 FIXED=fixed_reds_decoys COUNT=16000 sbatch scripts/restoration/kuma/make_fixed.sbatch`

**13. Fine-tuning**: patch again with `--fixed $DATA/fixed_reds_decoys --tag decoys` (writes
`configs/RNN_Swin_4_ft_{raft,tvl1}_decoys.yaml`), then
`FLOW=raft TAG=decoys sbatch scripts/restoration/kuma/finetune.sbatch`. It is compared with
`RNN_Swin_4_ft_raft` (same start, same samples apart from the decoys, same iterations).

**14. Decoy benchmark** (`kuma/decoy_bench.sbatch`): 20 validation clips × 15 frames, 448 px,
templates generated with another seed (`make_noise_data.py --seed 1`), so no model has seen them;
each clip has a new defect in every frame and one decoy. Every model is run with both flows and
scored by `scripts/restoration/decoy_bench_metrics.py` with T = sharpened clean + decoy (the target):
*defects removed* = 1 − mean|out − T| / mean|with defect − T| on the defect pixels,
*decoys kept* = 1 − mean|out − T| / mean|clean − T| on the decoy pixels (1 = kept, 0 = erased as a
defect). These two also reward the noise and blur a model removes around the mark, so the
script reports *contrast* versions too: how much of the mark is left along its own direction
(darker or brighter than the background), 1 = as in the target, 0 = background level, plus the
worst clip. References: the input, and "erase-all" (clean frames without the decoy, the score of a
model that removes every mark). Add a model later with `RUNS="RNN_Swin_4_ft_raft_decoys:16000"`.

Result: on the benchmark nothing changes (contrast of decoys kept 0.86 with and without them in training, defects
removed 0.87 against 0.89): it has only thin marks on natural video. On the roll, with TV-L1 at inference, the decoys
reduce the moving black that fades from 15.7 to 8.7 % (p = 7e-22) and bring back part of a drawn star (contrast kept at
frame 47: 0.35 against 0.04), and leave 16 % more defects (0.41 against 0.36 %).

## Limits to keep in mind

- The model learns old-film degradations (scratches, dust, noise, blur) and, through our
  templates, the roll's thin vertical lines, striation and bands; CT noise is only covered by
  MambaOFR's Gaussian noise (5-10/255, measured ~6.5/255 on the roll).
- RAFT is frozen inside MambaOFR and the network was trained with its flow, so swapping the
  flow at inference tests robustness to the flow source; the flow fine-tuning above removes that bias.
- The optical scan of the same roll is used only to evaluate (next section), never as a target: rolls that need
  virtual unrolling have none.

## What restoration changes, against the optical scan

`experiments/optical_reference.py` matches the restored frames with the optical scan and measures the tones; numbers in
[optical_reference.json](optical_reference.json) (computed from the half-resolution comparison videos).

- **Closer in structure, farther in edges.** Local structure (contrast-structure part of SSIM) rises from 0.73 to 0.82: the
  noise is gone. The correlation of gradients falls from 0.76 to 0.72, in 195 of 197 frames: edges are sharper than in the scan,
  and some drawing is lost.
- **Stars and action lines** that disappear are in the optical scan: they are drawings, not dust. That restoration erases what moves fast is
  known as a failure on "pathological motion" (Rares et al. 2001; Corrigan, Harte and Kokaram 2008).
- **Moving black turns grey** (nose, ears, feet; sometimes only on one side, like a halo). It happens mostly to black areas that are in neither
  neighbouring frame at that place: 19 % of them fade with RAFT and 46-51 % with TV-L1, against 4-5 and 13 % of the other moving black. It looks like an average of the black with the light background seen in the
  neighbours; we did not look inside the network.
- **The picture looks brighter**, but its mean level is the same (142.2 in the input, 142.7 with 90k, 137.7 with the RAFT
  fine-tuning). What changes: (1) frames that the film's flicker made darker are lifted, the darkest from 62 to 78-79 % of the
  level of its shot; (2) the grey blur around black shapes goes, +10 levels within 5 px of them; (3) strong contrasts grow by 7-9 %
  and faint background drawing loses 9-12 % of its contrast, which is a real loss of detail.

Possible remedies, not tried: no weight to the neighbours where they disagree with the current frame; a flow chosen per pixel by
reliability; a mask of salient marks checked by a restorer; matching the low-frequency tone to the input; a loss on faint contrast.
