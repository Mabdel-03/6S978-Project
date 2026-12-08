#!/bin/bash
#SBATCH --job-name=rlm-fullpool
#SBATCH --partition=pi_mghassem
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=none
#SBATCH --time=02:00:00
#SBATCH --exclude=node3311,node1625
#SBATCH --output=logs/slurm-%x-%j.out
# F13 unsummarised full-pool RLM arm (src/dnaharness/bench/rlm_fullpool.py): gpt-oss-120b on OpenRouter, CPU only,
# 5 questions and at most 5 API requests in flight. Resumable; BUDGET is the cap in USD. ARM / COND pick the arm and
# (optionally) one condition, e.g. ARM=rlm_fullpool_blindfirst COND=name_conflict.
#   OPENROUTER_KEY_FILE=~/.openrouter_key sbatch slurm/rlm_fullpool_api.sbatch
set -euo pipefail
ROOT="${DNAH_ROOT:-/orcd/pool/005/hmor/6S978}"
export PYTHONPATH="$PWD/src"
export TMPDIR="$(mktemp -d /tmp/${USER}_fullpool_XXXXXX)"; trap 'rm -rf "$TMPDIR"' EXIT   # private sandbox dirs
R="${RUN:-$HOME/orcd/scratch/6S978/bench/v1_rlm_fullpool}"
mkdir -p "$R/preds"
A="${ARM:-rlm_fullpool}"
"$ROOT/envs/main/bin/python" -m dnaharness.bench.rlm_fullpool run --run "$R" --arm "$A" --budget-usd "${BUDGET:-3}" \
    --workers "${WORKERS:-5}" --concurrency "${CONC:-5}" ${LIMIT:+--limit $LIMIT} ${COND:+--condition $COND} \
    >> "$R/preds/gpt-oss-120b__$A.log" 2>&1
