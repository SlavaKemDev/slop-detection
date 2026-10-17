#!/usr/bin/env bash
#SBATCH --job-name=omp-gen
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/ws/aaturevich-aic/logs/%x-%j.out

# Extra training edits with an open inpainting model (scripts/generate_inpaint.py), resumable.
# Usage: GEN=sdxl|ds8|lama SHARD=0 NSHARDS=2 LIMIT=1500 [VAL_LIMIT=150] [HOURS=2.7] sbatch generate_inpaint.sbatch

# transformers pulls in soxr, whose binary needs CXXABI_1.3.15 (newer than the system libstdc++)
source /etc/profile >/dev/null 2>&1 || true
module load gnu14/14.1
set -euo pipefail
W=/scratch/ws/aaturevich-aic
: "${GEN:?}" "${SHARD:?}" "${NSHARDS:?}"
export HF_HOME=$W/hf HF_HUB_OFFLINE=1 AIC_ROOT=$W
cd "$W/work_omp/code"
nvidia-smi --query-gpu=name --format=csv,noheader
# ~/.venv, not venv_s2: diffusers is an editable install whose .pth the venv_s2 overlay does not process
"$HOME/.venv/bin/python" scripts/generate_inpaint.py --gen "$GEN" --shard "$SHARD" --nshards "$NSHARDS" \
  ${LIMIT:+--limit "$LIMIT"} --val-limit "${VAL_LIMIT:-150}" --hours "${HOURS:-2.7}"
