#!/bin/bash
#SBATCH --job-name=mambaofr-ft
#SBATCH --partition=l40s
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=176G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out
# Flow fine-tuning: start from the weights of a trained run and continue on the fixed samples,
# aligning frames with RAFT (control) or with our precomputed TV-L1. Same samples, same steps.
#   FLOW=tvl1 sbatch scripts/restoration/kuma/finetune.sbatch
#   FLOW=raft sbatch scripts/restoration/kuma/finetune.sbatch
#   FLOW=raft TAG=decoys sbatch scripts/restoration/kuma/finetune.sbatch   # samples with decoys
# INIT=<models folder>:<iteration> (default: iteration 90000 of the main run); EPOCHS x len/4 iterations
# (16000 samples, 4 GPUs: 4000 per epoch). If the job stops: MAMBAOFR_RESUME=latest with the same FLOW.
WORK=${MAMBAOFR_WORK:-/work/cs-433/gruppo-munno}  # not $WORK: SCITAS sets it to the course folder (/work/cs-433) in jobs
source "${REPO:-$WORK/virtual-unrolling}/scripts/restoration/kuma/common.sh"
FLOW=${FLOW:?set FLOW=raft or FLOW=tvl1}
NAME=RNN_Swin_4_ft_$FLOW${TAG:+_$TAG}  # TAG: configs written by patch_finetune.py --tag (e.g. decoys)
export MAMBAOFR_INIT=${INIT:-$WORK/MambaOFR/OUTPUT/RNN_Swin_4_kuma/models:90000}
cd "$WORK/MambaOFR"
[ -f "configs/$NAME.yaml" ] || { echo "configs/$NAME.yaml missing: run scripts/restoration/kuma/patch_finetune.py"; exit 1; }
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu --format=csv -l 300 \
  > "$SLURM_SUBMIT_DIR/gpu-$SLURM_JOB_ID.csv" &
if [ "${MAMBAOFR_RESUME:-}" = latest ]; then
  MAMBAOFR_RESUME=$(ls "$WORK/MambaOFR/OUTPUT/$NAME/models"/optimizer_*.pth 2>/dev/null \
    | sed 's/.*optimizer_0*\([0-9][0-9]*\)\.pth/\1/' | sort -n | tail -1)
  [ -n "$MAMBAOFR_RESUME" ] || { echo "MAMBAOFR_RESUME=latest: no checkpoint found"; exit 1; }
  export MAMBAOFR_RESUME
  echo "resuming from iteration $MAMBAOFR_RESUME"
fi
archive_output "$NAME"
# checkpoints on /scratch (the course quota on /work filled up and broke a checkpoint write): a link keeps the path
OUTDIR="$WORK/MambaOFR/OUTPUT/$NAME"
if [ ! -e "$OUTDIR" ]; then
  mkdir -p "${SCRATCH_OUT:-/scratch/$USER/mambaofr-output}/$NAME"
  ln -s "${SCRATCH_OUT:-/scratch/$USER/mambaofr-output}/$NAME" "$OUTDIR"
fi
echo "output: $(readlink -f "$OUTDIR")"
run_ranks VP_code/main_gan.py --name "$NAME" --model_name RNN_Swin_4 --epoch "${EPOCHS:-4}" \
  --nodes 1 --discriminator_name discriminator_v2 --which_gan hinge
status=$?
kill $(jobs -p) 2>/dev/null
exit "$status"
