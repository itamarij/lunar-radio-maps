#!/bin/bash
# Train one model on one GPU. Everything after the script name goes to scripts/train.py:
#   sbatch hyak/train.sbatch --name w32_full --width 32 --epochs 60
# Default partition ckpt-g2: idle L40 / L40S GPUs anywhere on klone, free, but stopped and requeued every
# 8-9 hours (or sooner if the owner needs them). A requeued job reruns this script, sees runs/<name>/last.pt,
# and resumes. RCC's own GPUs never preempt but were all busy on Dec 14: sbatch -p gpu-l40s hyak/train.sbatch ...
#SBATCH --job-name=lunar-train
#SBATCH --account=stf
#SBATCH --partition=ckpt-g2
#SBATCH --gpus=1
#SBATCH --cpus-per-task=9
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=slurm-%x-%j.out
#SBATCH --open-mode=append
set -euo pipefail
source hyak/common.sh
NAME=""
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do [ "${args[i]}" = "--name" ] && NAME="${args[i+1]}"; done
[ -n "$NAME" ] || { echo "pass --name"; exit 1; }
echo "=== $(date) start or resume $NAME"

# Copy the cache to the node's SSD (/tmp) once, then train from there. Reading the memory-mapped cache
# in random order straight from gscratch ran at about 9 MB/s (epoch 1 took 20 min for 2000 maps on Dec 14),
# while a plain sequential copy is fast. Several of our jobs on one node share one copy: the lock makes the
# second job wait for the first one's copy, and .complete marks a finished one. Slurm wipes /tmp after our
# last job on the node ends. LOCAL_COPY=0 skips this and reads from gscratch.
if [ "${LOCAL_COPY:-1}" = 1 ]; then
    LOCAL=/tmp/$USER/$(basename "$CACHE")
    mkdir -p /tmp/$USER
    exec 9>/tmp/$USER/cache.lock
    flock 9
    if [ -f "$LOCAL/.complete" ]; then
        echo "cache already on this node's SSD: $LOCAL"
    else
        rm -rf "$LOCAL"
        need_kb=$(du -sk --apparent-size "$CACHE" | cut -f1)
        free_kb=$(df -Pk /tmp | awk 'NR == 2 {print $4}')
        echo "cache $((need_kb / 1048576)) GB, node SSD free $((free_kb / 1048576)) GB"
        if [ "$free_kb" -gt $((need_kb + 20 * 1048576)) ]; then
            t0=$SECONDS
            if cp -r "$CACHE" "$LOCAL"; then
                touch "$LOCAL/.complete"
                echo "copied the cache to $LOCAL in $((SECONDS - t0)) s"
            else
                echo "copy failed; reading the cache from gscratch (slow)"
                rm -rf "$LOCAL"; LOCAL=""
            fi
        else
            echo "not enough SSD space here; reading the cache from gscratch (slow)"
            LOCAL=""
        fi
    fi
    flock -u 9
    if [ -n "$LOCAL" ]; then export LUNAR_CACHE_LOCAL=$LOCAL; fi
fi

if [ -f "runs/$NAME/last.pt" ]; then
    python -W ignore scripts/train.py --name "$NAME" --resume
else
    python -W ignore scripts/train.py --cache "$CACHE" --drop lit_q0,lit_q1,lit_q2,lit_q3,log1p_edge_dist "$@"
fi
python -W ignore scripts/train.py --name "$NAME" --eval --tta
