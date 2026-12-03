#!/bin/bash
#SBATCH --job-name=cellgemma
#SBATCH --partition=pi_mghassem
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --exclude=node3311,node1625
#SBATCH --output=logs/slurm-%x-%j.out
# CellGemma evidence-vs-label probe (src/dnaharness/perturb/cellgemma_probe.py). Resumable.
set -euo pipefail
ROOT="${DNAH_ROOT:-/orcd/pool/005/hmor/6S978}"
export HF_HOME="$ROOT/hf_cache" HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/src"
P="${PILOT:-$HOME/orcd/scratch/6S978/pilot_perturb}"
"$ROOT/envs/serve/bin/python" -m dnaharness.perturb.cellgemma_probe run --data "$P/data" --cg "$P/cellgemma" --out "$P/preds_cellgemma.jsonl" "$@"
"$ROOT/envs/serve/bin/python" -m dnaharness.perturb.cellgemma_probe score --data "$P/data" --preds "$P/preds_cellgemma.jsonl" --out "$P/scored_cellgemma.parquet"
