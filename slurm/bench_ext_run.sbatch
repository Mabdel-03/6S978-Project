#!/bin/bash
#SBATCH --job-name=bench-ext-run
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# Run one model on a separately versioned bench_ext directory (v1_crossfamily, v1_conflict_flag, v1_opaque_kd).
# Usage:
#   sbatch slurm/bench_ext_run.sbatch Qwen/Qwen3-8B /orcd/scratch/orcd/013/lesterhg/bench_ext/v1_conflict_flag
#   NOTHINK=1 sbatch slurm/bench_ext_run.sbatch Qwen/Qwen3-8B /orcd/scratch/orcd/013/lesterhg/bench_ext/v1_crossfamily
#   sbatch --gres=gpu:h200:1 slurm/bench_ext_run.sbatch mistralai/Mistral-Small-24B-Instruct-2501 /orcd/scratch/orcd/013/lesterhg/bench_ext/v1_crossfamily
set -euo pipefail
MODEL="$1"
EXT_DIR="$2"
EXT_ROOT="${EXT_ROOT:-/orcd/scratch/orcd/013/lesterhg/bench_ext}"
SIF="${TRANSFORMERS_SIF:-/orcd/scratch/orcd/013/lesterhg/astra-native-20261128.kzvj1V/evo2-30869827.sif}"
HF_DIR="${HF_HOME:-$EXT_ROOT/hf_cache}"

TP=$(echo "${CUDA_VISIBLE_DEVICES:-0}" | tr ',' '\n' | wc -l)
TAG="$(basename "$MODEL")${NOTHINK:+-nothink}"
OUT="$EXT_DIR/preds/${TAG}.jsonl"
mkdir -p "$EXT_DIR/preds" logs

if [ -n "${BENCH_EXT_PYTHON:-}" ]; then
  export HF_HOME="$HF_DIR" VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0 PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
  RUN_PY=("$BENCH_EXT_PYTHON")
else
  module load apptainer
  unset APPTAINER_BINDPATH APPTAINER_BIND SINGULARITY_BINDPATH SINGULARITY_BIND
  export APPTAINERENV_HF_HOME="$HF_DIR"
  export APPTAINERENV_HF_HUB_CACHE="$HF_DIR/hub"
  export APPTAINERENV_HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
  export APPTAINERENV_HF_HUB_DISABLE_TELEMETRY=1
  export APPTAINERENV_PYTHONPATH="$EXT_ROOT/repo/src"
  RUN_PY=(apptainer exec --nv --bind "$EXT_ROOT:$EXT_ROOT" "$SIF" python3)
fi

"${RUN_PY[@]}" -m dnaharness.bench_ext.stratified run-vllm \
  --items "$EXT_DIR/items.jsonl" \
  --model "$MODEL" \
  --out "$OUT" \
  --tp "$TP" \
  --n "${N:-1}" \
  --max-tokens "${MAX_TOKENS:-4096}" \
  --chunk-size "${CHUNK_SIZE:-128}" \
  --batch-size "${BATCH_SIZE:-16}" \
  ${NOTHINK:+--no-think}
