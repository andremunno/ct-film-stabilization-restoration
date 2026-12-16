#!/bin/bash
# One-time setup on the Kuma login node: Python environment, MambaOFR checkout (patched), pretrained weights.
#   bash scripts/restoration/kuma/setup_env.sh
# WORK: code, environment, results (the CS-433 group folder, shared with Andreas; 1 TB for the whole course).
# DATA: REDS and other large training data (personal scratch: large, but files unused for a while are purged).
set -euo pipefail
WORK=${MAMBAOFR_WORK:-/work/cs-433/gruppo-munno}
DATA=${MAMBAOFR_DATA:-/scratch/$USER/mambaofr-data}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$WORK" "$DATA"

module load gcc python   # SCITAS software stack; if the names differ: module spider python
python -m venv "$WORK/venv"
source "$WORK/venv/bin/activate"
pip install --upgrade pip

# PyTorch 2.3 + CUDA 12.1, as in the MambaOFR requirements
pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
# Mamba selective-scan kernels: prebuilt wheel for torch 2.3 / CUDA 12
PY=$(python -c "import sys; print(f'cp{sys.version_info.major}{sys.version_info.minor}')")
pip install "https://github.com/state-spaces/mamba/releases/download/v2.2.2/mamba_ssm-2.2.2+cu122torch2.3cxx11abiFALSE-${PY}-${PY}-linux_x86_64.whl" \
  || echo ">>> no prebuilt mamba_ssm wheel for $PY: on a GPU node run 'module load cuda; pip install mamba_ssm==2.2.2 --no-build-isolation'"
# The rest, pinned where MambaOFR breaks otherwise (albumentations 1.4.14 needs albucore 0.0.13; torch 2.3 needs numpy 1.x)
pip install "numpy<2" "opencv-python-headless==4.10.0.84" "albumentations==1.4.14" "albucore==0.0.13" \
  einops==0.8.1 timm==1.0.21 lpips==0.1.4 piq==0.8.0 PyYAML scipy scikit-image tqdm imageio matplotlib seaborn flow_vis gdown
# mamba_ssm 2.2.2 imports transformers.generation names removed in recent releases (which also need torch>=2.6)
pip install "transformers==4.40.2"
pip install -e "$HERE/../../.."   # our package (vunroll), for preparing our data and running inference

# Scratch templates: the RTN ones can no longer be downloaded, so we generate ours (~350 MB, ~1 min)
[ -d "$DATA/noise_data" ] || python "$HERE/../make_noise_data.py" --out "$DATA/noise_data"

# MambaOFR at the commit we tested, then our patches and config (data paths: edit below if needed)
[ -d "$WORK/MambaOFR" ] || git clone https://github.com/MaoAYD/MambaOFR.git "$WORK/MambaOFR"
git -C "$WORK/MambaOFR" checkout 0a53f6d
python "$HERE/patch_mambaofr.py" "$WORK/MambaOFR" \
  --reds-train "$DATA/REDS/train_sharp" \
  --reds-val-gt "$DATA/REDS_val_degraded/gt" --reds-val-lq "$DATA/REDS_val_degraded/lq" \
  --noise "$DATA/noise_data"

# Compute nodes may have no internet: fetch the VGG19 (perceptual loss) and AlexNet (LPIPS) weights now
python -c "import torchvision; torchvision.models.vgg19(weights='IMAGENET1K_V1'); import lpips; lpips.LPIPS(net='alex')"
python -c "import torch, mamba_ssm; print('torch', torch.__version__, 'mamba_ssm ok')"
