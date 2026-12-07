#!/bin/bash
#SBATCH --job-name=tooluse
#SBATCH --partition=pi_mghassem
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --exclude=node3311,node1625
#SBATCH --output=logs/slurm-%x-%j.out
# Tool-use pilot (src/dnaharness/bench/tooluse.py), local vLLM with a sandboxed run_python tool, thinking on.
#   sbatch slurm/tooluse_local.sbatch Qwen/Qwen3-8B        (LIMIT=5 for a smoke test)
set -euo pipefail
M="$1"
ROOT="${DNAH_ROOT:-/orcd/pool/005/hmor/6S978}"
export HF_HOME="$ROOT/hf_cache" VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0 PYTHONPATH="$PWD/src"
export TMPDIR="$(mktemp -d /tmp/${USER}_tooluse_XXXXXX)"; trap 'rm -rf "$TMPDIR"' EXIT   # private vLLM lock files
R="${RUN:-$HOME/orcd/scratch/6S978/bench/v1_tooluse}"
"$ROOT/envs/serve/bin/python" -m dnaharness.bench.tooluse run-local --run "$R" --model "$M" --n "${N:-2}" ${LIMIT:+--limit $LIMIT}
