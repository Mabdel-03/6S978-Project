#!/bin/bash
#SBATCH --job-name=why-traces
#SBATCH --partition=pi_mghassem
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --exclude=node3311,node1625
#SBATCH --output=logs/slurm-%x-%j.out
# Reason codes for following / rejecting a false label (src/dnaharness/bench/why_traces.py).
#   sbatch slurm/why_traces.sbatch                         full run: select + judge + report -> <bench>/why_traces/
#   LIMIT=24 TAG=validate sbatch slurm/why_traces.sbatch   stratified validation subset -> judged_validate.parquet
set -euo pipefail
ROOT="${DNAH_ROOT:-/orcd/pool/005/hmor/6S978}"
export HF_HOME="$ROOT/hf_cache" VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0 PYTHONPATH="$PWD/src"
B="${BENCH:-$HOME/orcd/scratch/6S978/bench/v1}"
TP=$(echo "${CUDA_VISIBLE_DEVICES:-0}" | tr ',' '\n' | wc -l)
"$ROOT/envs/serve/bin/python" -m dnaharness.bench.why_traces --bench "$B" --judge "${JUDGE:-Qwen/Qwen3-32B}" --tp $TP \
  --stage "${STAGE:-all}" ${LIMIT:+--limit $LIMIT} ${TAG:+--tag $TAG}
