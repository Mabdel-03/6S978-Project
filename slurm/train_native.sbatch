#!/bin/bash
#SBATCH --job-name=dnah-sft-native
#SBATCH --partition=ou_bcs_normal,ou_bcs_low
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=logs/slurm-%x-%j.out
#
# Train (native-DNA LoRA, dnaharness.sft.train_native) + merge + register one VEP model cell.
# Identical hyperparameters across cells; every path is an argument (no collision with Stage-3 names).
#   sbatch slurm/train_native.sbatch <base> <data.jsonl> <served name> <port> [extra train args]
#   e.g. sbatch slurm/train_native.sbatch bioreason-1.7b <root>/sft_data/vep/vep-dna.jsonl bioreason-1.7b-vep-dna 8014
# Fixed-encoder cell (official TE-FP8 Evo2 rows): DNAH_EVO2_TRAIN_CACHE=<root>/evo2_cache_vep_train_te
#   DNAH_MERGE_EVO2_CACHE=evo2_cache_te  (the served model then reads that cache in the gateway)
set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$REPO"
ROOT="${DNAH_ROOT:-$(sed -n 's/^root: *//p' configs/paths.yaml | sed 's/ *#.*//')}"
export HF_HOME="$ROOT/hf_cache" DNAH_ROOT="$ROOT"
BASE="$1"; DATA="$2"; NAME="$3"; PORT="$4"; shift 4
PY="$ROOT/envs/serve/bin/python"
ADAPTER="$ROOT/ckpts/adapters/$NAME"
CACHE="${DNAH_EVO2_TRAIN_CACHE:-$ROOT/evo2_cache_vep_train}"
"$PY" -m dnaharness.sft.train_native --base "$BASE" --data "$DATA" --evo2-cache "$CACHE" --out "$ADAPTER" "$@"
"$PY" -m dnaharness.sft.merge --base "$BASE" --adapter "$ADAPTER" --name "$NAME" --port "$PORT" \
  ${DNAH_MERGE_EVO2_CACHE:+--evo2-cache "$DNAH_MERGE_EVO2_CACHE"}
