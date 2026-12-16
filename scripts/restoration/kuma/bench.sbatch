#!/bin/bash
#SBATCH --job-name=mambaofr-bench
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=44G
#SBATCH --time=00:45:00
#SBATCH --output=%x-%j.out
# 30 minutes of real training on one L40S (the course QOS 'academic' has no H100 access), to measure the time per iteration before the full run.
# Read "time" in the lines printed every 100 iterations; full run on 4 GPUs = 20 epochs x 24000 / 4 = 120k iterations.
WORK=${MAMBAOFR_WORK:-/work/cs-433/gruppo-munno}  # not $WORK: SCITAS sets it to the course folder (/work/cs-433) in jobs
source "${REPO:-$WORK/virtual-unrolling}/scripts/restoration/kuma/common.sh"
cd "$WORK/MambaOFR"
timeout 30m python VP_code/main_gan.py --name RNN_Swin_4_kuma --model_name RNN_Swin_4 --epoch 20 \
  --nodes 1 --gpus 1 --discriminator_name discriminator_v2 --which_gan hinge || true
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
