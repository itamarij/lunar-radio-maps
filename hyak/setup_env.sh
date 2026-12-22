#!/bin/bash
# One-time Python setup on Hyak, following hyak.uw.edu/docs/guides/software/conda-python.
# `module` only works on compute nodes, so first get one (a GPU node, so the last line can check CUDA):
#   salloc --account=stf --partition=ckpt-g2 --gpus=1 --cpus-per-task=4 --mem=16G --time=1:00:00
#   bash hyak/setup_env.sh
# The env goes in home (10 GB quota; torch with CUDA takes about 5-7 GB). Not /gscratch/stf: on Dec 14 2026
# it was at 98% of its disk and 100% of its file quota. Not scrubbed: its 21-day purge can break an env.
# Download caches go to scrubbed so they don't eat the home quota.
set -euo pipefail
ENV=$HOME/envs/lunar
export CONDA_PKGS_DIRS=/gscratch/scrubbed/$USER/conda_pkgs
module load conda
eval "$(conda shell.bash hook)"
[ -d "$ENV" ] || conda create -y --prefix "$ENV" python=3.10
conda activate "$ENV"
# Same versions as the Mac. The Linux torch wheel from PyPI bundles CUDA.
pip install --no-cache-dir torch==2.14.1 numpy==2.2.6 pandas==2.3.3
cd "$(dirname "$0")/.."
pip install --no-cache-dir -e .
du -sh "$ENV"
python -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU on this node')"
