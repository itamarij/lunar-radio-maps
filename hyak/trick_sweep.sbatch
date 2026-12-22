#!/bin/bash
# Small-scale A/B tests of the model tricks, on one GPU: width 16, 15 epochs, the Mac's 2,000 train and
# 300 val maps, two seeds per arm, each scored against a baseline with the same seed.
#   sbatch hyak/trick_sweep.sbatch
# It copies just those maps from the full cache into a small cache on the node's SSD, then runs the arms
# one after another. A requeued job skips finished arms and restarts unfinished ones from scratch.
# The table at the end lists each arm's best val score (2 = physics alone, lower is better).
#SBATCH --job-name=lunar-sweep
#SBATCH --account=stf
#SBATCH --partition=ckpt-g2
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=6:00:00
#SBATCH --requeue
#SBATCH --output=slurm-%x-%j.out
#SBATCH --open-mode=append
set -euo pipefail
source hyak/common.sh
echo "=== $(date) sweep start or resume"

SMALL=/tmp/$USER/sweep_small
if [ ! -f "$SMALL/.complete" ]; then
    rm -rf "$SMALL"
    python scripts/make_subset_cache.py --src "$CACHE" --rows hyak/sweep_rows.json --out "$SMALL"
fi

ARMS=(
  "base|"
  "film|--film"
  "res|--block res"
  "cnx|--block convnext"
  "sdown|--down conv"
  "mech|--extra best_mech"
  "edge|--extra lit_edge"
  "mix|--mix"
  "msg|--grad-scales 1,2,4"
  "pmse|--pool-mse 0.5"
  "hub|--huber-frac 0.5"
)
COMMON=(--cache "$SMALL" --width 16 --epochs 15 --band-weights equal
        --drop lit_q0,lit_q1,lit_q2,lit_q3,log1p_edge_dist --grad-loss 0.5)
for seed in 0 1; do
    for arm in "${ARMS[@]}"; do
        tag=${arm%%|*}; extra=${arm#*|}
        name=sw_${tag}_s$seed
        if grep -q "^15," "runs/$name/log.csv" 2>/dev/null; then echo "skip $name (done)"; continue; fi
        rm -rf "runs/$name"
        echo "=== $(date) $name: $extra"
        # shellcheck disable=SC2086
        python -W ignore scripts/train.py --name "$name" "${COMMON[@]}" --seed $seed $extra > "runs/$name.log" 2>&1 \
            || echo "$name FAILED (see runs/$name.log)"
        grep -hE "params|^epoch  15|best val" "runs/$name.log" || true
    done
done

python - <<'EOF'
import csv
arms = ["base", "film", "res", "cnx", "sdown", "mech", "edge", "mix", "msg", "pmse", "hub"]
best = {}
for a in arms:
    for s in (0, 1):
        try:
            rows = list(csv.DictReader(open(f"runs/sw_{a}_s{s}/log.csv")))
            best[a, s] = min(float(r["val_score"]) for r in rows if int(r["epoch"]) > 0)
        except (OSError, ValueError):
            best[a, s] = float("nan")
print(f"\n{'arm':<8}{'seed 0':>9}{'seed 1':>9}{'mean':>9}{'vs base':>10}")
b = (best["base", 0] + best["base", 1]) / 2
for a in arms:
    m = (best[a, 0] + best[a, 1]) / 2
    print(f"{a:<8}{best[a, 0]:9.4f}{best[a, 1]:9.4f}{m:9.4f}{m - b:+10.4f}")
EOF
