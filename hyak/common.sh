# Sourced by the sbatch scripts: activate the env, go to the repo, say which GPU we got.
module load conda
eval "$(conda shell.bash hook)"
conda activate $HOME/envs/lunar
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1
CACHE=${CACHE:-data/physics_rt31}       # inside the repo, which lives in /gscratch/scrubbed/$USER
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
export TRITON_CACHE_DIR=/tmp/$USER/triton
export TORCHINDUCTOR_CACHE_DIR=/tmp/$USER/inductor
