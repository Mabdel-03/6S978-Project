#!/bin/bash
#SBATCH --job-name=dnah-grpo
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --exclude=node3311,node1625
#SBATCH --output=logs/slurm-%x-%j.out
#
# GRPO (LoRA) on one leave-gene-out fold, then merge + register the checkpoint for serving.
#   sbatch slurm/grpo.sbatch <fold: prnp|rest> [extra grpo args...]
# Fold data: $POSTTRAIN/folds/<fold>.train.jsonl (python -m dnaharness.posttrain.data --out $POSTTRAIN/folds).
# Resumes from the newest checkpoint in the adapter dir, so a timed-out job can just be resubmitted.
# GRPO_NAME overrides the run name (default qwen3-1.7b-grpo-<fold>); SKIP_MERGE=1 for smoke runs.
set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$REPO"
ROOT="${DNAH_ROOT:-$(sed -n 's/^root: *//p' configs/paths.yaml | sed 's/ *#.*//')}"
export HF_HOME="$ROOT/hf_cache" DNAH_ROOT="$ROOT" DNAH_HF_HOME="$ROOT/hf_cache"
POSTTRAIN="${POSTTRAIN:-$HOME/orcd/scratch/6S978/posttrain}"
FOLD="$1"; shift
NAME="${GRPO_NAME:-qwen3-1.7b-grpo-$FOLD}"
PY="$ROOT/envs/serve/bin/python"
ADAPTER="$POSTTRAIN/adapters/$NAME"
nvidia-smi --query-gpu=name,memory.total --format=csv
"$PY" -m dnaharness.posttrain.grpo --fold "$FOLD" --data "$POSTTRAIN/folds/$FOLD.train.jsonl" --out "$ADAPTER" "$@"
if [ "${SKIP_MERGE:-0}" != "1" ]; then
  "$PY" -m dnaharness.sft.merge --base qwen3-1.7b --adapter "$ADAPTER" --name "$NAME" --port "${PORT:-8013}"
fi
