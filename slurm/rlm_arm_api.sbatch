#!/bin/bash
#SBATCH --job-name=rlm-arm-api
#SBATCH --partition=pi_mghassem
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --exclude=node3311,node1625
#SBATCH --output=logs/slurm-%x-%j.out
# RLM arm (src/dnaharness/bench/rlm_arm.py, appendix F9): both arms against an OpenRouter model, in parallel
# (4 API requests in flight per arm). Resumable; BUDGET is the cap per arm in USD. ARMS picks the arms (F10:
# ARMS="rlm_redact rlm_blindfirst" RUN=$HOME/orcd/scratch/6S978/bench/v1_rlm_blind).
#   sbatch slurm/rlm_arm_api.sbatch openai/gpt-oss-120b
set -euo pipefail
M="$1"
ROOT="${DNAH_ROOT:-/orcd/pool/005/hmor/6S978}"
export PYTHONPATH="$PWD/src"
export TMPDIR="$(mktemp -d /tmp/${USER}_rlmarm_XXXXXX)"; trap 'rm -rf "$TMPDIR"' EXIT   # private sandbox dirs
R="${RUN:-$HOME/orcd/scratch/6S978/bench/v1_rlm}"
mkdir -p "$R/preds"
for A in ${ARMS:-coding_repl rlm}; do
  "$ROOT/envs/main/bin/python" -m dnaharness.bench.rlm_arm run --run "$R" --model "$M" --arm "$A" \
      --budget-usd "${BUDGET:-3}" --workers 4 --concurrency 4 ${LIMIT:+--limit $LIMIT} \
      > "$R/preds/${M##*/}__$A.log" 2>&1 &
done
wait
