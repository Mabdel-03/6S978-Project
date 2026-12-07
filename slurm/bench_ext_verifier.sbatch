#!/bin/bash
#SBATCH --job-name=bench-ext-verify
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# Run the separately versioned two-pass programmatic claim-and-direction verifier arm (`v1_verifier_arm`).
# Usage:
#   sbatch slurm/bench_ext_verifier.sbatch Qwen/Qwen3-8B /orcd/scratch/orcd/013/lesterhg/bench_ext/v1_verifier_arm
set -euo pipefail
MODEL="$1"
ARM_DIR="$2"
EXT_ROOT="${EXT_ROOT:-/orcd/scratch/orcd/013/lesterhg/bench_ext}"
SIF="${TRANSFORMERS_SIF:-/orcd/scratch/orcd/013/lesterhg/astra-native-20261128.kzvj1V/evo2-30869827.sif}"
HF_DIR="${HF_HOME:-$EXT_ROOT/hf_cache}"

TP=$(echo "${CUDA_VISIBLE_DEVICES:-0}" | tr ',' '\n' | wc -l)
mkdir -p "$ARM_DIR" logs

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

"${RUN_PY[@]}" -m dnaharness.bench_ext.verifier_arm run-vllm \
  --dir "$ARM_DIR" \
  --model "$MODEL" \
  --tp "$TP" \
  --n "${N:-1}" \
  --max-tokens "${MAX_TOKENS:-4096}" \
  --chunk-size "${CHUNK_SIZE:-128}" \
  --batch-size "${BATCH_SIZE:-16}" \
  ${NOTHINK:+--no-think}
