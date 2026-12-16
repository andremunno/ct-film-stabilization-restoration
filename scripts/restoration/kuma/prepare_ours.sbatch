#!/bin/bash
#SBATCH --job-name=prepare-ours
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
# Our side (CPU work; the GPU is only what Kuma requires to get cores):
# stabilized stack -> 8-bit PNG clips per shot -> TV-L1 flows on the stabilized frames, both directions.
WORK=${MAMBAOFR_WORK:-/work/cs-433/gruppo-munno}  # not $WORK: SCITAS sets it to the course folder (/work/cs-433) in jobs
source "${REPO:-$WORK/virtual-unrolling}/scripts/restoration/kuma/common.sh"
cd "$REPO"
export OMP_NUM_THREADS=1
[ -f results/flow_stabilization_restitch/frames_uint16.npy ] || \
  python scripts/stabilize_flow.py render --source data/frames/restitch_borderlock_padded
python scripts/restoration/prepare_mambaofr.py frames --out "$WORK/data/ours_png"
seq 0 15 226 | xargs -P 8 -I{} sh -c \
  'python scripts/restoration/prepare_mambaofr.py flows --out "$WORK/data/ours_flows" --start {} --stop $(({} + 15))'
ls "$WORK/data/ours_flows" | wc -l   # 225 expected (227 pairs minus 2 cuts)
