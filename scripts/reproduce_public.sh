#!/bin/bash
# Everything that can be reproduced without the PSI data: a simulated CT roll and a public film, from the download to the tables.
#   bash scripts/reproduce_public.sh [all | download roll film figure | restore]     (default: all = the first four)
# CPU only, about 45 minutes on two cores; needs git, curl, a C compiler and ffmpeg (for the vid.stab baseline).
# 'restore' needs an NVIDIA GPU, the MambaOFR environment (docs/restoration.md) and the weights of the release:
#   MAMBAOFR=~/MambaOFR WEIGHTS=~/weights bash scripts/reproduce_public.sh restore
# OUT: where the data go (default data). Finished flow files are kept, so an interrupted run continues.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src:experiments:${PYTHONPATH:-}"
OUT=${OUT:-data}; SRC=$OUT/sources; CT=$OUT/simct; FILM=$OUT/public_film

fetch() {  # url file sha256
  [ -f "$2" ] || curl -fL --retry 3 -o "$2" "$1"
  echo "$3  $2" | sha256sum -c -
}

download() {
  mkdir -p "$SRC"
  fetch https://raw.githubusercontent.com/bower-media-samples/big-buck-bunny-1080p-30s/bbe70105f55cf103c25b92fe061a2ab28e9dd23a/video.mp4 \
    "$SRC/big_buck_bunny_30s.mp4" 07b756a4c7b481829776645c153167ca14c9df802ddbea7dffda3d817aa5261a
  fetch https://raw.githubusercontent.com/satoshiiizuka/siggraphasia2019_remastering/60b418c6e5dd35f2c46eab0a441ea122b8588c26/example/a-bomb_blast_effects_part.mp4 \
    "$SRC/a-bomb_blast_effects_part.mp4" e09d803584b7eaeed6e5c992146d1fdd2c4109502fcdee9eeed8e11f8cec748e
  [ -d "$SRC/FilmDamageSimulator" ] || git clone -q https://github.com/daniela997/FilmDamageSimulator.git "$SRC/FilmDamageSimulator"
  git -C "$SRC/FilmDamageSimulator" checkout -q bffc46553a3255d8bc4432a1a3102a0fec3dce7a
}

stabilize() {  # frames padded flow out
  python scripts/run_flow_roll.py --frames "$1" --out "$3"
  python scripts/stabilize_flow.py all --frames "$1" --source "$2" --flow "$3" --out "$4"
}

roll() {
  [ -f "$CT/truth.npz" ] || python experiments/simulated_ct.py make --video "$SRC/big_buck_bunny_30s.mp4" \
    --scans "$SRC/FilmDamageSimulator/scans" --out "$CT"
  stabilize "$CT/frames" "$CT/frames_padded" "$CT/flow" "$CT/stab"
  python experiments/simulated_ct.py measure --out "$CT"
  python experiments/simulated_ct.py export --out "$CT"
}

film() {
  python experiments/public_film.py prepare --video "$SRC/a-bomb_blast_effects_part.mp4" --out "$FILM"
  for s in native shaken; do stabilize "$FILM/$s" "$FILM/${s}_padded" "$FILM/flow_$s" "$FILM/stab_$s"; done
  python experiments/public_film.py evaluate --out "$FILM"
}

figure() { python experiments/public_figure.py --data "$OUT" --out "$OUT/public_films.png"; }

restore() {
  : "${MAMBAOFR:?folder of the MambaOFR repository}" "${WEIGHTS:?folder of the .pth files of the release}"
  runs=()
  for w in 90k ft_raft_16k ft_tvl1_16k; do
    for f in raft ours; do
      python scripts/restoration/run_mambaofr.py --mambaofr "$MAMBAOFR" --weights "$WEIGHTS/mambaofr_${w}_G.pth" \
        --frames "$CT/export/frames" --flow $f --flows "$CT/export/flows" --out "$CT/restored/${w}_$f"
      runs+=("${w}_$f=$CT/restored/${w}_$f/shot_000_119")
    done
  done
  python experiments/score_simulated_ct.py "$CT/export" "${runs[@]}"
  python experiments/restored_figure.py --export "$CT/export" --raft "$CT/restored/ft_raft_16k_raft/shot_000_119" \
    --tvl1 "$CT/restored/ft_raft_16k_ours/shot_000_119" --out "$OUT/simulated_restored.png"
}

[ $# -gt 0 ] && [ "$1" != all ] || set -- download roll film figure
for step in "$@"; do "$step"; done
