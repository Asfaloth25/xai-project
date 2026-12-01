#!/bin/bash
# Training sweep (scripts/sweep.py): 6 configurations x 3 seeds, one after another.
#   sbatch scripts/dgx/sweep.sbatch          # re-submitting resumes: finished runs are skipped
#
# The #SBATCH lines are guesses: check them with `sinfo` (see scripts/dgx/README.md).
#SBATCH --job-name=xai-sweep
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=runs/slurm/%x_%j.log
# #SBATCH --partition=CAMBIAR
# #SBATCH --account=CAMBIAR

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p runs/slurm
export PATH="$HOME/.local/bin:$PATH"

echo "host=$(hostname) job=${SLURM_JOB_ID:-local} gpus=${CUDA_VISIBLE_DEVICES:-none}"
nvidia-smi --query-gpu=name,memory.total --format=csv

uv sync --frozen
uv run python -u scripts/sweep.py "$@"
