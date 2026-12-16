#!/bin/bash
#SBATCH --job-name=mambaofr-train
#SBATCH --partition=l40s
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=176G
#SBATCH --time=72:00:00
#SBATCH --output=%x-%j.out
# Full training with the authors' recipe (REDS + synthetic old-film degradations), 4 x L40S:
# the course QOS 'academic' allows 4 GPUs per user, 3 days per job, and no H100.
# An L40S node has 8 GPUs, 64 cores and 371 GB, so 8 cores and ~44 GB per GPU.
# Checkpoints every 5000 iterations in $WORK/MambaOFR/OUTPUT/RNN_Swin_4_kuma/models.
# If the job hits its time limit, resubmit with:  MAMBAOFR_RESUME=latest sbatch train.sbatch
# (or queue it in advance: MAMBAOFR_RESUME=latest sbatch --dependency=afterany:<job> --time=12:00:00 train.sbatch)
WORK=${MAMBAOFR_WORK:-/work/cs-433/gruppo-munno}  # not $WORK: SCITAS sets it to the course folder (/work/cs-433) in jobs
source "${REPO:-$WORK/virtual-unrolling}/scripts/restoration/kuma/common.sh"
cd "$WORK/MambaOFR"
# GPU memory of the 4 GPUs every 5 minutes, next to the log (the L40S runs close to full)
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu --format=csv -l 300 \
  > "$SLURM_SUBMIT_DIR/gpu-$SLURM_JOB_ID.csv" &
# GPU memory and processes every 2 s for the first 10 minutes (where an out-of-memory would show)
timeout 600 nvidia-smi --query-compute-apps=timestamp,gpu_bus_id,pid,used_memory --format=csv -lms 2000 \
  > "$SLURM_SUBMIT_DIR/gpuproc-$SLURM_JOB_ID.csv" &
# MAMBAOFR_RESUME=latest: the last iteration with a saved optimizer state (checkpoints every 5000)
if [ "${MAMBAOFR_RESUME:-}" = latest ]; then
  MAMBAOFR_RESUME=$(ls "$WORK/MambaOFR/OUTPUT/RNN_Swin_4_kuma/models"/optimizer_*.pth 2>/dev/null \
    | sed 's/.*optimizer_0*\([0-9][0-9]*\)\.pth/\1/' | sort -n | tail -1)
  [ -n "$MAMBAOFR_RESUME" ] || { echo "MAMBAOFR_RESUME=latest: no checkpoint found"; exit 1; }
  export MAMBAOFR_RESUME
  echo "resuming from iteration $MAMBAOFR_RESUME"
fi
archive_output RNN_Swin_4_kuma
run_ranks VP_code/main_gan.py --name RNN_Swin_4_kuma --model_name RNN_Swin_4 --epoch 20 \
  --nodes 1 --discriminator_name discriminator_v2 --which_gan hinge
status=$?
kill $(jobs -p) 2>/dev/null  # the nvidia-smi loggers, so that the job ends with the training
exit "$status"
