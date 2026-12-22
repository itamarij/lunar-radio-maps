#!/bin/bash
# Build the final submission package and run it end to end through the organizers' runner:
#   sbatch hyak/package.sbatch OURS ASAF BLEND [OURS415 [OURS58]]
#   sbatch hyak/package.sbatch runs/f_w64_e60_ema/best.pt,runs/final_w64_e40/best.pt \
#       asaf_release_dl/cnn_K2_LAP.pt outputs/blend_44395991/blend.json
# OURS and ASAF are comma-separated checkpoint lists (averaged within each group), BLEND the per-band
# weights from scripts/blend.py. OURS=none ships no shared checkpoints of ours (then both OURS415 and
# OURS58 are required). OURS415 / OURS58 (optional, "" to skip one) are our per-band checkpoints
# (fine-tuned on one band's loss): they go to weights/415/ and weights/58/, and the predictor uses them
# for that band in place of OURS. Steps, all from the package's own copy of the code, run from a folder
# outside the repo so nothing can be imported from the repo by accident:
#   1. a 20-sample val smoke test (the organizers' own check), 2. full val, 3. full test,
#   4. Iron-Jobes_code.zip (without the test predictions) and Iron-Jobes_predictions.zip.
# team_info.json and README.md are added to the code zip afterwards.
#SBATCH --job-name=lunar-package
#SBATCH --account=stf
#SBATCH --partition=ckpt-g2
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
source hyak/common.sh
OURS=${1:?pass our checkpoint(s)}
ASAF=${2:?pass Asaf\'s checkpoint(s)}
BLEND=${3:?pass the blend weights json}
OURS415=${4:-}
OURS58=${5:-}
TEAM=Iron-Jobes
REPO=$PWD
B=$REPO/build/package_$SLURM_JOB_ID
PKG=$B/${TEAM}_code
RUNNER=$REPO/reference/lunar-radiomap-challenge/final_submission/run_submission.py
DATA=$REPO/data
[ -f "$DATA/test_index.csv" ] || { echo "no $DATA/test_index.csv: copy the test release into data/ first"; exit 1; }

echo "=== $(date) building $PKG"
mkdir -p "$PKG/code/scripts" "$PKG/weights/asaf" "$PKG/outputs"
cp submission/predictor.py "$PKG/code/"
cp -r lunar submission/lunar_asaf "$PKG/code/"
find "$PKG/code" -name __pycache__ -type d -prune -exec rm -rf {} +
cp scripts/train.py scripts/precompute_physics.py scripts/blend.py scripts/compare_runs.py \
   hyak/train.sbatch hyak/common.sh "$PKG/code/scripts/"
if [ "$OURS" = none ]; then          # only per-band checkpoints of ours ship
    [ -n "$OURS415" ] && [ -n "$OURS58" ] || { echo "OURS=none needs both OURS415 and OURS58"; exit 1; }
else
    IFS=, read -ra ours <<< "$OURS"
    for p in "${ours[@]}"; do cp "$p" "$PKG/weights/$(basename "$(dirname "$p")").pt"; done
fi
IFS=, read -ra theirs <<< "$ASAF"
for p in "${theirs[@]}"; do cp "$p" "$PKG/weights/asaf/"; done
cp "$BLEND" "$PKG/weights/blend.json"
for band in 415 58; do
    v=OURS$band; spec=${!v:-}
    [ -n "$spec" ] || continue
    mkdir -p "$PKG/weights/$band"
    IFS=, read -ra pb <<< "$spec"
    for p in "${pb[@]}"; do cp "$p" "$PKG/weights/$band/$(basename "$(dirname "$p")").pt"; done
done
python - > "$PKG/code/requirements.txt" <<'EOF'
import importlib, sys
print(f"# Python {sys.version.split()[0]}")
import torch
print(f"# CUDA {torch.version.cuda}, cuDNN {torch.backends.cudnn.version()}")
for m in ("torch", "numpy", "pandas", "triton"):
    try:
        print(f"{m}=={importlib.import_module(m).__version__.split('+')[0]}")   # no +cu130: PyPI has no such version
    except ImportError:
        pass
EOF
cat "$PKG/code/requirements.txt"
ls -laR "$PKG/weights"

cd "$B"            # outside the repo
RUN="python -W ignore $RUNNER --data-root $DATA --predictor $PKG/code/predictor.py"
echo "=== $(date) smoke test: val, 20 samples"
$RUN --split val --limit 20 --out "$B/smoke"
echo "=== $(date) full val"
$RUN --split val --out "$PKG/outputs/val"
rm -rf "${PKG:?}/outputs/val/predictions"       # the code zip needs only runtime.json and run_info.json
echo "=== $(date) full test"
$RUN --split test --out "$PKG/outputs/test"
n=$(ls "$PKG/outputs/test/predictions" | wc -l)
echo "test predictions: $n files (expected 9900)"

echo "=== $(date) zips"
mv "$PKG/outputs/test/predictions" "$B/predictions"
python - "$B" "$TEAM" <<'EOF'
import shutil, sys
b, team = sys.argv[1], sys.argv[2]
shutil.make_archive(f"{b}/{team}_code", "zip", root_dir=b, base_dir=f"{team}_code")
shutil.make_archive(f"{b}/{team}_predictions", "zip", root_dir=b, base_dir="predictions")
EOF
ls -la "$B"/*.zip
cat "$PKG/outputs/val/runtime.json" "$PKG/outputs/test/runtime.json"
echo "=== $(date) done: $B"
