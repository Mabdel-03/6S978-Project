#!/bin/bash
#SBATCH --job-name=bench-spelunka
#SBATCH --partition=pi_mghassem
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=8:00:00
#SBATCH --exclude=node3311,node1625
#SBATCH --output=logs/slurm-%x-%j.out
# SPELUNKA on the benchmark's reasoning traces (src/dnaharness/bench/spelunka.py): Qwen3-8B entity extraction
# (GPU), then consolidation + group comparisons. Needs <bench>/results/scored.parquet (bench.score --out-dir).
#   sbatch slurm/bench_spelunka.sbatch
set -euo pipefail
ROOT="${DNAH_ROOT:-/orcd/pool/005/hmor/6S978}"
export HF_HOME="$ROOT/hf_cache" HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0 PYTHONPATH="$PWD/src"
B="${BENCH:-$HOME/orcd/scratch/6S978/bench/v1}"
D="$B/spelunka"
PY="$ROOT/envs/serve/bin/python"
[ -s "$D/chunks_raw.parquet" ] || "$PY" -m dnaharness.bench.spelunka extract --bench "$B" --out "$D"
"$PY" -m dnaharness.bench.spelunka analyse --bench "$B" --dir "$D"
