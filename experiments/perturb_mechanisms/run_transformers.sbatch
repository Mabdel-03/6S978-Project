#!/bin/bash
#SBATCH --job-name=mech-review-qwen3-8b
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm-%x-%j.out

set -euo pipefail
RUN_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
cd "$RUN_DIR"
ITEMS_NAME="${ITEMS_NAME:-items_gene_review.jsonl}"
OUTPUT_NAME="${OUTPUT_NAME:-preds_gene_review_Qwen3-8B.jsonl}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
[ -s "$ITEMS_NAME" ] || { echo "missing frozen items file: $ITEMS_NAME"; exit 2; }
[ "$MAX_NEW_TOKENS" -gt 0 ] || { echo "MAX_NEW_TOKENS must be positive"; exit 2; }

module load apptainer
# Use the existing, read-only CUDA/Transformers image and expose only this run directory.
unset APPTAINER_BINDPATH APPTAINER_BIND SINGULARITY_BINDPATH SINGULARITY_BIND
SIF="${TRANSFORMERS_SIF:-/orcd/scratch/orcd/013/lesterhg/astra-native-20261128.kzvj1V/evo2-30869827.sif}"
[ -r "$SIF" ] || { echo "container not readable: $SIF"; exit 3; }
mkdir -p hf_home logs
export APPTAINERENV_HF_HOME=/work/hf_home
# The download job wrote the Hub cache directly into hf_home (rather than
# hf_home/hub), so point Transformers at that exact directory.
export APPTAINERENV_HF_HUB_CACHE=/work/hf_home
export APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_HF_HUB_DISABLE_TELEMETRY=1

apptainer exec --nv --bind "$RUN_DIR:/work" "$SIF" \
  python3 /work/transformers_infer.py \
    --items "/work/$ITEMS_NAME" \
    --model Qwen/Qwen3-8B \
    --out "/work/$OUTPUT_NAME" \
    --max-new-tokens "$MAX_NEW_TOKENS"
