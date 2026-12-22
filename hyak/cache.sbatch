#!/bin/bash
# Build the full ray-tracing cache (every train and val map) on one GPU. On ckpt-g2 a preemption restarts it
# from the beginning (it is not resumable); use -p gpu-l40s to avoid that if RCC's GPUs are free:
#   sbatch hyak/cache.sbatch
# Writes $CACHE/{train,val}, by default data/physics_rt31 in the repo. About 5.2 MB per map:
# roughly 135 GB for train's 25,720 maps and 12 GB for val's 2,330.
#SBATCH --job-name=lunar-cache
#SBATCH --account=stf
#SBATCH --partition=ckpt-g2
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --open-mode=append
set -euo pipefail
source hyak/common.sh
python -W ignore scripts/precompute_physics.py --physics rt --split train --out "$CACHE" --device cuda
python -W ignore scripts/precompute_physics.py --physics rt --split val --out "$CACHE" --device cuda
