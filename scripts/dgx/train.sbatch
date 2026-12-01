#!/bin/bash
# Train on the DGX through SLURM.
#   sbatch scripts/dgx/train.sbatch                                  # base config
#   CONFIG=configs/otro.yaml sbatch scripts/dgx/train.sbatch          # another config
#   sbatch scripts/dgx/train.sbatch --epochs 30                       # extra args for xai.train
#
# The #SBATCH lines below are guesses: check them with `sinfo` (see scripts/dgx/README.md).
#SBATCH --job-name=xai-train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=runs/slurm/%x_%j.log
# #SBATCH --partition=CAMBIAR      # uncomment if the cluster requires a partition
# #SBATCH --account=CAMBIAR        # uncomment if the cluster requires an account

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p runs/slurm
export PATH="$HOME/.local/bin:$PATH"   # where the uv installer puts uv

echo "host=$(hostname) job=${SLURM_JOB_ID:-local} gpus=${CUDA_VISIBLE_DEVICES:-none}"
nvidia-smi --query-gpu=name,memory.total --format=csv

uv sync --frozen
uv run python -m xai.train --config "${CONFIG:-configs/base.yaml}" "$@"
