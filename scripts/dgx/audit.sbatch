#!/bin/bash
# Annotation audit (scripts/audit_annotations.py) on the DGX through SLURM.
#   sbatch scripts/dgx/audit.sbatch                                         # new audit, 8 folds x 4 epochs
#   RESUME=runs/audit_20261201-144813 sbatch scripts/dgx/audit.sbatch       # finish the interrupted one
#
# The #SBATCH lines are guesses: check them with `sinfo` (see scripts/dgx/README.md).
#SBATCH --job-name=xai-audit
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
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
# A full DGX GPU has room for the training batch size (64); the laptop needed 32.
ARGS=(--folds 8 --epochs 4 --batch-size 64 --top-sheets 24)
if [[ -n "${RESUME:-}" ]]; then
    ARGS+=(--resume "$RESUME")
fi
uv run python -u scripts/audit_annotations.py "${ARGS[@]}" "$@"
