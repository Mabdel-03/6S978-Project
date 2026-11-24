#!/bin/bash
#SBATCH --job-name=dnah-evo2-vep
#SBATCH --partition=ou_bcs_normal,ou_bcs_low
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm-%x-%j.out
#
# Evo2-1B per-window log-probabilities + pooled features for every VEP manifest window
# (dnaharness.serving.evo2_vep). Shard across allocations:
#   for i in 0 1 2 3; do sbatch slurm/evo2_vep.sbatch $i/4; done
set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$REPO"
ROOT="${DNAH_ROOT:-$(sed -n 's/^root: *//p' configs/paths.yaml | sed 's/ *#.*//')}"
export HF_HOME="$ROOT/hf_cache"
module load apptainer
unset APPTAINER_BINDPATH APPTAINER_BIND SINGULARITY_BINDPATH SINGULARITY_BIND
# DNAH_EVO2_OFFICIAL=1: official Evo2 path (Transformer Engine FP8; needs a Hopper GPU, e.g. --gres=gpu:h100:1).
# Default: TE blocked, BioReason's training/serving setting (broken in our stack, docs/STATUS.md 2026-11-23).
VLIN=1; [ "${DNAH_EVO2_OFFICIAL:-0}" = 1 ] && VLIN=0
SHARD="${1:-0/1}"
apptainer exec --nv --containall -B "$REPO:$REPO" -B "$ROOT:$ROOT" --env HF_HOME="$HF_HOME" \
  --env TRITON_LIBCUDA_PATH=/.singularity.d/libs --env BIOREASON_USE_VORTEX_PYTORCH_LINEAR="$VLIN" --env DNAH_ROOT="$ROOT" \
  --env PYTHONPATH="$REPO/src" "$ROOT/sif/evo2.sif" \
  python -m dnaharness.serving.evo2_vep --shard "$SHARD" ${DNAH_EVO2_VEP_OUT:+--out "$DNAH_EVO2_VEP_OUT"} \
    --bioreason-repo "$REPO/third_party/bio-posttrain/BioReason"
