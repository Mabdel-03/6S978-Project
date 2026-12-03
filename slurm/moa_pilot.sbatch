#!/bin/bash
#SBATCH --job-name=moa-pilot
#SBATCH --partition=pi_mghassem
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --exclude=node3311,node1625
#SBATCH --output=logs/slurm-%x-%j.out
# Evidence-vs-label pilot on LINCS drug signatures (src/dnaharness/perturb/moa_pilot.py).
#   sbatch slurm/moa_pilot.sbatch [model ...]     (default: Qwen3 8B, 14B, 32B)
set -euo pipefail
ROOT="${DNAH_ROOT:-/orcd/pool/005/hmor/6S978}"
export HF_HOME="$ROOT/hf_cache" VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0 PYTHONPATH="$PWD/src"
P="${PILOT:-$HOME/orcd/scratch/6S978/pilot_perturb}"
MODELS=("$@"); [ ${#MODELS[@]} -gt 0 ] || MODELS=(Qwen/Qwen3-8B Qwen/Qwen3-14B Qwen/Qwen3-32B)
for M in "${MODELS[@]}"; do
  out="$P/preds_$(basename $M).jsonl"; [ -s "$out" ] && { echo "skip $M"; continue; }
  tp=1; [[ $M == *32B* ]] && tp=2
  "$ROOT/envs/serve/bin/python" -m dnaharness.perturb.moa_pilot run --items "$P/items.jsonl" --model "$M" --out "$out" --tp $tp --n 3
done
"$ROOT/envs/serve/bin/python" -m dnaharness.perturb.moa_pilot score --items "$P/items.jsonl" --preds "$P/preds_*.jsonl" --out "$P/scored.parquet"
