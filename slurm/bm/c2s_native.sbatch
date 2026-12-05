#!/bin/bash
#SBATCH --job-name=bm-c2s-native
#SBATCH --partition=pi_manoli
#SBATCH --gres=gpu:a100:1
#SBATCH --time=23:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=/orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/%x-%j.out
# C2S-Scale native arm (vLLM, serve env, read-only). Args after the script name go to dnaharness.bm.models.c2s.
#   sbatch slurm/bm/c2s_native.sbatch --model c2s-27b --dataset $R/datasets/bm-c2s/wt ...
set -euo pipefail
export R=/orcd/data/lhtsai/001/mabdel03/6S978
export HF_HOME=$R/hf_cache HF_HUB_OFFLINE=1
export PYTHONPATH=/orcd/data/manoli/001/mabdel03/6S978-Proj/src
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0
export VLLM_CACHE_ROOT=$R/bm/c2s/vllm_cache TRITON_CACHE_DIR=$R/bm/c2s/triton_cache
cd /orcd/data/manoli/001/mabdel03/6S978-Proj
# race mode (scripts/bm/c2s_race_submit.sh): the first copy to start cancels its pending siblings (same --comment).
if [ -n "${SLURM_JOB_ID:-}" ]; then
  TAG=$(squeue -h -j $SLURM_JOB_ID -o %k)
  if [ -n "$TAG" ] && [ "$TAG" != "(null)" ]; then
    squeue -u $USER -h -t PD -o "%i %k" | awk -v t="$TAG" -v me="$SLURM_JOB_ID" '$2==t && $1!=me {print $1}' | xargs -r scancel
  fi
fi
echo "[$(date)] host=$(hostname) gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1) args: $*"
$R/envs/serve/bin/python -m dnaharness.bm.models.c2s "$@"
echo "[$(date)] done"
