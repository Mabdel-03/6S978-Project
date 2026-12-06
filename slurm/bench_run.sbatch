#!/bin/bash
#SBATCH --job-name=bench
#SBATCH --partition=pi_mghassem
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --exclude=node3311,node1625
#SBATCH --output=logs/slurm-%x-%j.out
# Run one model over the benchmark items (src/dnaharness/bench), thinking on unless NOTHINK=1.
#   sbatch slurm/bench_run.sbatch Qwen/Qwen3-8B
#   sbatch --gres=gpu:a100:2 slurm/bench_run.sbatch Qwen/Qwen3-32B     (tp = #GPUs)
#   ITEMS=items_causal.jsonl TAG=causal sbatch slurm/bench_run.sbatch Qwen/Qwen3-8B   (a subset of conditions;
#   score.py merges every preds/*.jsonl)
set -euo pipefail
M="$1"
ROOT="${DNAH_ROOT:-/orcd/pool/005/hmor/6S978}"
export HF_HOME="$ROOT/hf_cache" VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0 PYTHONPATH="$PWD/src"
B="${BENCH:-$HOME/orcd/scratch/6S978/bench/v1}"
TP=$(echo "${CUDA_VISIBLE_DEVICES:-0}" | tr ',' '\n' | wc -l)
out="$B/preds/$(basename $M)${NOTHINK:+-nothink}${TAG:+.$TAG}.jsonl"; mkdir -p "$B/preds"
[ -s "$out" ] && { echo "exists: $out"; exit 0; }
"$ROOT/envs/serve/bin/python" -m dnaharness.perturb.moa_pilot run --items "$B/${ITEMS:-items.jsonl}" --model "$M" --out "$out" \
  --tp $TP --n "${N:-2}" ${NOTHINK:+--no-think}
