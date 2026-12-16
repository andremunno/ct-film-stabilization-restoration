#!/bin/bash
#SBATCH --job-name=mambaofr-infer
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=44G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
# The same trained MambaOFR on our stabilized frames, twice: with its RAFT and with our TV-L1 flow.
#   ITER=120000 sbatch infer.sbatch
#   RUN=RNN_Swin_4_ft_tvl1 ITER=16000 sbatch infer.sbatch   # a fine-tuned run (output names get the run suffix)
# WINDOW (frames per pass, default 20) lowers GPU memory; OUT (default $WORK/results) the output folder;
# FRAMES / FLOWS another set of shots and their TV-L1 flows (default: the roll), e.g. the decoy benchmark.
WORK=${MAMBAOFR_WORK:-/work/cs-433/gruppo-munno}  # not $WORK: SCITAS sets it to the course folder (/work/cs-433) in jobs
source "${REPO:-$WORK/virtual-unrolling}/scripts/restoration/kuma/common.sh"
RUN=${RUN:-RNN_Swin_4_kuma}
WEIGHTS="$WORK/MambaOFR/OUTPUT/$RUN/models/net_G_$(printf %05d "${ITER:?set ITER}").pth"
TAG=$([ "$RUN" = RNN_Swin_4_kuma ] && echo "" || echo "${RUN#RNN_Swin_4_}_")
for FLOW in raft ours; do
  python "$REPO/scripts/restoration/run_mambaofr.py" --mambaofr "$WORK/MambaOFR" --weights "$WEIGHTS" \
    --frames "${FRAMES:-$WORK/data/ours_png/mickey}" --flow $FLOW --flows "${FLOWS:-$WORK/data/ours_flows}" \
    --window "${WINDOW:-20}" --out "${OUT:-$WORK/results}/mambaofr_${TAG}${ITER}_${FLOW}"
done
