#!/bin/bash
#SBATCH --job-name=bench-judge
#SBATCH --partition=pi_mghassem
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --exclude=node3311,node1625
#SBATCH --output=logs/slurm-%x-%j.out
# LLM-judged explanation rubric over every prediction file in the benchmark dir (src/dnaharness/bench/judge.py).
#   sbatch slurm/bench_judge.sbatch [judge model, default Qwen/Qwen3-32B]
#   TRACES=1 sbatch slurm/bench_judge.sbatch      (blinded judgement of the reasoning traces -> judged_traces_*.parquet)
#   MODELS="m1 m2" OUT_TAG=tag sbatch ...          (judge only these models -> judged_[traces_]tag_*.parquet)
set -euo pipefail
ROOT="${DNAH_ROOT:-/orcd/pool/005/hmor/6S978}"
export HF_HOME="$ROOT/hf_cache" VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0 PYTHONPATH="$PWD/src"
B="${BENCH:-$HOME/orcd/scratch/6S978/bench/v1}"
J="${1:-Qwen/Qwen3-32B}"
TP=$(echo "${CUDA_VISIBLE_DEVICES:-0}" | tr ',' '\n' | wc -l)
"$ROOT/envs/serve/bin/python" -m dnaharness.bench.judge --bench "$B" --judge "$J" --tp $TP ${TRACES:+--traces} \
  ${MODELS:+--models $MODELS} --out "$B/judged_${TRACES:+traces_}${OUT_TAG:+${OUT_TAG}_}$(basename $J).parquet"
