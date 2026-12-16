#!/bin/bash
#SBATCH --job-name=make-fixed
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --array=0-3
#SBATCH --output=%x-%A_%a.out
# CPU work (the GPU is only what Kuma requires to get cores; 8 cores per GPU, 4 GPUs per user):
# fixed degraded REDS samples + their TV-L1 flows, one quarter of COUNT per array task;
# task 0 also writes the TV-L1 flows of the validation clips. Existing files are skipped, so a
# task that hits its time limit can simply be resubmitted.
#   COUNT=16000 sbatch scripts/restoration/kuma/make_fixed.sbatch
#   DECOYS=0.5 FIXED=fixed_reds_decoys COUNT=16000 sbatch ...   # same samples, half of them with a decoy
WORK=${MAMBAOFR_WORK:-/work/cs-433/gruppo-munno}  # not $WORK: SCITAS sets it to the course folder (/work/cs-433) in jobs
source "${REPO:-$WORK/virtual-unrolling}/scripts/restoration/kuma/common.sh"
DATA=${MAMBAOFR_DATA:-/scratch/munno/mambaofr-data}
COUNT=${COUNT:-16000}
N=${SLURM_ARRAY_TASK_COUNT:-1}
I=${SLURM_ARRAY_TASK_ID:-0}
export OMP_NUM_THREADS=1
cd "$REPO"
python scripts/restoration/make_fixed_reds.py train --reds "$DATA/REDS/train_sharp" --noise "$DATA/noise_data" \
  --out "$DATA/${FIXED:-fixed_reds}" --decoys "${DECOYS:-0}" --count "$COUNT" --start $((I * COUNT / N)) --stop $(((I + 1) * COUNT / N)) --workers 8
if [ "$I" -eq 0 ]; then
  python scripts/restoration/make_fixed_reds.py val --lq "$DATA/REDS_val_degraded/lq" \
    --out "$DATA/fixed_reds_val_flows" --workers 8
fi
ls "$DATA/${FIXED:-fixed_reds}" | grep -c '^sample_.*\.npz$'
