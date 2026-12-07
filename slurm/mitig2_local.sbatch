#!/bin/bash
#SBATCH --job-name=mitig2
#SBATCH --partition=pi_mghassem
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --exclude=node3311,node1625
#SBATCH --output=logs/slurm-%x-%j.out
# Qwen-only parts of the mitig2 experiment (src/dnaharness/bench/mitig2.py):
#   MODE=chain  fresh stage 1 with confidence, then blind-first with confidence (fresh context) and in the same chat
#   MODE=cd     name-contrastive decoding: letter log-probs after "CLASS:", thinking off
#   MODE=cd sbatch slurm/mitig2_local.sbatch Qwen/Qwen3-8B
#   MODE=chain sbatch --gres=gpu:a100:2 slurm/mitig2_local.sbatch Qwen/Qwen3-32B     (tp = #GPUs)
set -euo pipefail
M="$1"
MODE="${MODE:?set MODE=chain or MODE=cd}"
ROOT="${DNAH_ROOT:-/orcd/pool/005/hmor/6S978}"
export HF_HOME="$ROOT/hf_cache" VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0 PYTHONPATH="$PWD/src"
X="${BENCH:-$HOME/orcd/scratch/6S978/bench/v1_mitig2}"
B="${BASE:-$HOME/orcd/scratch/6S978/bench/v1}"
TP=$(echo "${CUDA_VISIBLE_DEVICES:-0}" | tr ',' '\n' | wc -l)
out="$X/preds/$(basename $M).$MODE.jsonl"; mkdir -p "$X/preds"
[ -s "$out" ] && { echo "exists: $out"; exit 0; }
"$ROOT/envs/serve/bin/python" -m dnaharness.bench.mitig2 run-$MODE --bench "$X" --base "$B" --model "$M" --tp $TP --n "${N:-2}"
