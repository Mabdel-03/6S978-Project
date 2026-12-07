#!/bin/bash
#SBATCH --job-name=bench-ext-judge
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm-%x-%j.out
# Run blinded trace judging or independent second-family judging on bench_ext / bench_v1 -> separate out dir.
# Usage:
#   TRACES=1 BENCH_DIR=$EXT_ROOT/v1_crossfamily sbatch slurm/bench_ext_judge.sbatch Qwen/Qwen3-32B
#   SECOND_JUDGE=1 WITH_GROUNDING=1 PER_STRATUM=10 BENCH_DIR=$EXT_ROOT/v1_crossfamily sbatch slurm/bench_ext_judge.sbatch mistralai/Mistral-Small-24B-Instruct-2501
set -euo pipefail
JUDGE="${1:-Qwen/Qwen3-32B}"
EXT_ROOT="${EXT_ROOT:-/orcd/scratch/orcd/013/lesterhg/bench_ext}"
BENCH_DIR="${BENCH_DIR:-$EXT_ROOT/v1_crossfamily}"
OUT_DIR="${OUT_DIR:-$EXT_ROOT/v1_judges}"
SIF="${TRANSFORMERS_SIF:-/orcd/scratch/orcd/013/lesterhg/astra-native-20261128.kzvj1V/evo2-30869827.sif}"
HF_DIR="${HF_HOME:-$EXT_ROOT/hf_cache}"

TP=$(echo "${CUDA_VISIBLE_DEVICES:-0}" | tr ',' '\n' | wc -l)
mkdir -p "$OUT_DIR" logs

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

if [ "${SECOND_JUDGE:-0}" = "1" ]; then
  KIND="${TRACES:+traces}${WITH_GROUNDING:+_grounded}"
  KIND="${KIND:-answers}"
  OUT="$OUT_DIR/second_judge_${KIND}_$(basename "$JUDGE").parquet"
  "${RUN_PY[@]}" -m dnaharness.bench_ext.second_judge vllm \
    --bench "$BENCH_DIR" \
    --judge "$JUDGE" \
    --tp "$TP" \
    --per-stratum "${PER_STRATUM:-0}" \
    --batch-size "${BATCH_SIZE:-16}" \
    --out "$OUT" \
    ${TRACES:+--traces} \
    ${WITH_GROUNDING:+--with-grounding}
else
  OUT="$OUT_DIR/judged_${TRACES:+traces_}$(basename "$JUDGE").parquet"
  "${RUN_PY[@]}" -m dnaharness.bench_ext.second_judge vllm \
    --bench "$BENCH_DIR" \
    --judge "$JUDGE" \
    --tp "$TP" \
    --per-stratum "${PER_STRATUM:-0}" \
    --batch-size "${BATCH_SIZE:-16}" \
    --out "$OUT" \
    ${TRACES:+--traces}
fi
