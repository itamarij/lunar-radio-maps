#!/bin/bash
# Run the submission predictor on a GPU: the organizers' run_submission.py on part of val (checks the
# CUDA path end to end and its time per map), then the per-width timing.
#   sbatch hyak/predict_check.sbatch runs/h_check/best.pt
# Needs the organizers' run_submission.py at $RUNNER (unmodified; the same path as in the Mac checkout).
#SBATCH --job-name=lunar-predict
#SBATCH --account=stf
#SBATCH --partition=ckpt-g2
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=1:00:00
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
source hyak/common.sh
CKPT=${1:?pass a checkpoint, e.g. runs/h_check/best.pt}
RUNNER=${RUNNER:-reference/lunar-radiomap-challenge/final_submission/run_submission.py}
OUT=outputs/check_$SLURM_JOB_ID
python -W ignore "$RUNNER" --split val --data-root data --predictor submission/predictor.py \
    --out "$OUT" --limit 100 --opt models="$CKPT"
python -W ignore submission/time_widths.py --ckpt "$CKPT" --widths 24,32,48,64
