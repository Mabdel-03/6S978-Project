#!/bin/bash
#SBATCH --job-name=dnah-ncon
#SBATCH --partition=pi_mghassem
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm-%x-%j.out
#
# Exp 3 (posttrain/native_contrast.py) on one leave-gene-out fold: for each objective, train, then
# evaluate on the held-out genes. With fold=base, evaluate base BioReason (thinking off) on all 165 rows.
#   sbatch slurm/native_contrast.sbatch <pairKofN|prnp|rest|base> [objectives, default "sft sft_bal pair_bal"] [-- extra train args]
set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$REPO"
ROOT="${DNAH_ROOT:-$(sed -n 's/^root: *//p' configs/paths.yaml | sed 's/ *#.*//')}"
export HF_HOME="$ROOT/hf_cache" DNAH_ROOT="$ROOT" DNAH_HF_HOME="$ROOT/hf_cache"
OUT="${POSTTRAIN:-$HOME/orcd/scratch/6S978/posttrain}/native"
PY="$ROOT/envs/serve/bin/python"
FOLD="$1"; OBJS="${2:-sft sft_bal pair_bal}"; shift $(( $# >= 2 ? 2 : 1 )); [ "${1:-}" = "--" ] && shift
M="$PY -m dnaharness.posttrain.native_contrast"
if [ "$FOLD" = base ]; then
  $M --fold all --eval --ckpt base --out "$OUT/eval"; exit 0
fi
for OBJ in $OBJS; do
  RUN="$OUT/bioreason-$OBJ${RUN_SUFFIX:-}-$FOLD"
  [ -f "$RUN/dnah_train.json" ] || $M --fold "$FOLD" --objective "$OBJ" --out "$RUN" "$@"
  $M --fold "$FOLD" --eval --ckpt "$RUN" --out "$OUT/eval"
done
