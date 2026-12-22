#!/bin/bash
# Test blending our U-Net(s) with Asaf's network(s) on the whole val split, through the organizers' runner:
#   1. our group alone and his group alone, each written as a full val prediction set
#   2. scripts/blend.py: per-band weights, their cross-validated score, and bootstrap intervals
#   3. both groups blended with those weights on 100 samples, for the time per map
#   sbatch hyak/blend_check.sbatch runs/f_w64_e60_ema/best.pt asaf_runs/cnn_res_blur_ft/best.pt
# Either argument can be a comma-separated list (averaged within the group). Optional third and fourth
# arguments are our per-band checkpoints (models415, models58; "" to skip one), used for that band. Use train-only checkpoints,
# so the val scores and weights are honest.
#SBATCH --job-name=lunar-blend
#SBATCH --account=stf
#SBATCH --partition=ckpt-g2
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
source hyak/common.sh
OURS=${1:?pass our checkpoint(s), e.g. runs/f_w64_e60_ema/best.pt}
ASAF=${2:?pass Asaf\'s checkpoint(s)}
BANDOPT=()
[ -n "${3:-}" ] && BANDOPT+=(--opt models415="$3")
[ -n "${4:-}" ] && BANDOPT+=(--opt models58="$4")
RUNNER=${RUNNER:-reference/lunar-radiomap-challenge/final_submission/run_submission.py}
OUT=outputs/blend_$SLURM_JOB_ID
RUN="python -W ignore $RUNNER --split val --data-root data --predictor submission/predictor.py"

$RUN --out "$OUT/ours" --opt models="$OURS" ${BANDOPT[@]+"${BANDOPT[@]}"} --opt asaf=none --opt amp=bf16
$RUN --out "$OUT/asaf" --opt models=none --opt asaf="$ASAF" --opt amp=bf16
python scripts/blend.py --data-root data ours="$OUT/ours" asaf="$OUT/asaf" --out "$OUT/blend.json"
$RUN --out "$OUT/both" --limit 100 --opt models="$OURS" ${BANDOPT[@]+"${BANDOPT[@]}"} --opt asaf="$ASAF" --opt blend="$OUT/blend.json" \
    --opt amp=bf16
