# Sourced by the job scripts.
WORK=${MAMBAOFR_WORK:-/work/cs-433/gruppo-munno}
REPO=${REPO:-$WORK/virtual-unrolling}
module load gcc python
source "$WORK/venv/bin/activate"
export PYTHONPATH="$WORK/MambaOFR:$REPO/src:${PYTHONPATH:-}"
export NO_ALBUMENTATIONS_UPDATE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # less fragmentation: the 48 GB L40S runs close to full

# One process per GPU, each seeing only its own GPU (with mp.spawn every rank also opens a CUDA
# context on GPU 0, which runs it out of memory). Usage: run_ranks VP_code/main_gan.py <args, no --gpus>
# RANK_TIMEOUT (e.g. 5m) stops them early. Rank 0 writes to the job log, the others to rank<i>-<job>.log.
run_ranks() {
  local ids pids=() i status=0
  IFS=, read -ra ids <<< "${CUDA_VISIBLE_DEVICES:?no GPUs allocated}"
  export MAMBAOFR_DIST_URL="tcp://127.0.0.1:$((20000 + SLURM_JOB_ID % 10000))"
  for i in "${!ids[@]}"; do
    if [ "$i" -eq 0 ]; then
      CUDA_VISIBLE_DEVICES=${ids[$i]} MAMBAOFR_RANK=$i timeout "${RANK_TIMEOUT:-0}" python "$@" --gpus "${#ids[@]}" &
    else
      CUDA_VISIBLE_DEVICES=${ids[$i]} MAMBAOFR_RANK=$i timeout "${RANK_TIMEOUT:-0}" python "$@" --gpus "${#ids[@]}" \
        > "$SLURM_SUBMIT_DIR/rank$i-$SLURM_JOB_ID.log" 2>&1 &
    fi
    pids+=($!)
  done
  wait -n "${pids[@]}" || status=$?
  [ "$status" -eq 0 ] || kill "${pids[@]}" 2>/dev/null  # one rank died: the others would wait forever
  wait "${pids[@]}"  # only the ranks: a bare `wait` also waits for the nvidia-smi loggers, which never end
  return "$status"
}

# Archive the output folder of a previous run (run_ranks processes do not rename it themselves)
archive_output() {
  local d="$WORK/MambaOFR/OUTPUT/$1"
  [ -z "${MAMBAOFR_RESUME:-}" ] && [ -d "$d" ] && mv "$d" "${d}_archived_$(date +%Y%m%d_%H%M%S)"
  return 0
}
