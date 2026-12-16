#!/bin/bash
#SBATCH --job-name=decoy-bench
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=44G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.out
# Decoy benchmark: build it once (templates no model has seen, clean validation clips), run every
# model in RUNS with both flows, score defects removed / decoys kept.
#   sbatch scripts/restoration/kuma/decoy_bench.sbatch
#   RUNS="RNN_Swin_4_ft_raft_decoys:16000" sbatch ...     # add a model later: the benchmark is reused
# REDS_VAL: clean validation clips (default $DATA/REDS_val_degraded/gt, one folder of frames per clip).
WORK=${MAMBAOFR_WORK:-/work/cs-433/gruppo-munno}  # not $WORK: SCITAS sets it to the course folder (/work/cs-433) in jobs
source "${REPO:-$WORK/virtual-unrolling}/scripts/restoration/kuma/common.sh"
DATA=${MAMBAOFR_DATA:-/scratch/munno/mambaofr-data}
BENCH=$DATA/decoy_bench
OUT=$WORK/results/decoy_bench
REDS_VAL=${REDS_VAL:-$DATA/REDS_val_degraded/gt}
[ -d "$REDS_VAL" ] || { echo "no clean validation clips in $REDS_VAL: set REDS_VAL"; exit 1; }
RUNS=${RUNS:-"RNN_Swin_4_kuma:90000 RNN_Swin_4_ft_raft:16000 RNN_Swin_4_ft_tvl1:16000"}
cd "$REPO"
export OMP_NUM_THREADS=1
[ -d "$DATA/noise_data_bench" ] || python scripts/restoration/make_noise_data.py --out "$DATA/noise_data_bench" --seed 1
python scripts/restoration/make_decoy_bench.py --reds "$REDS_VAL" \
  --noise "$DATA/noise_data_bench" --out "$BENCH" --clips 20 --frames 15 --size 448 --workers 8
results=()
for r in $RUNS; do
  RUN=${r%%:*}; ITER=${r##*:}
  W="$WORK/MambaOFR/OUTPUT/$RUN/models/net_G_$(printf %05d "$ITER").pth"
  for FLOW in raft ours; do
    name=${RUN#RNN_Swin_4_}_${ITER}_${FLOW}
    [ -d "$OUT/$name" ] || python scripts/restoration/run_mambaofr.py --mambaofr "$WORK/MambaOFR" --weights "$W" \
      --frames "$BENCH/frames" --flow $FLOW --flows "$BENCH/flows" --out "$OUT/$name"
    results+=("$name=$OUT/$name")
  done
done
python scripts/restoration/decoy_bench_metrics.py --bench "$BENCH" --results "${results[@]}" \
  --out "$OUT/metrics_$(date +%Y%m%d_%H%M).json"
