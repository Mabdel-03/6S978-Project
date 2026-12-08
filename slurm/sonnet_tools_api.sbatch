#!/bin/bash
#SBATCH --job-name=sonnet-tools
#SBATCH --partition=pi_mghassem
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --exclude=node3311,node1625
# Sonnet 5.5 through the F8 tool and F9 RLM harnesses (appendix F12), OpenRouter, no GPU. Resumable; BUDGET is the
# cumulative cap in USD for the arm's prediction file (the harnesses count what the file already spent).
#   ARM=tool        sbatch -o $S/bench/v1_tooluse_sonnet/sbatch_%j.out slurm/sonnet_tools_api.sbatch
#   ARM=coding_repl sbatch -o $S/bench/v1_rlm_sonnet/sbatch_%j.out slurm/sonnet_tools_api.sbatch   (likewise rlm)
# F10 Sonnet (two arms at once, 3 + 3 requests in flight; SHIM=1 adds --invoke-shim --invoke-stop):
#   RUN=$S/bench/v1_rlm_blind_sonnet ARM=rlm_blindfirst SHIM=1 WORKERS=3 CONC=3 BUDGET=12 sbatch ... (likewise rlm)
set -euo pipefail
M="${MODEL:-anthropic/claude-sonnet-5.5}"
ROOT="${DNAH_ROOT:-/orcd/pool/005/hmor/6S978}"
S="$HOME/orcd/scratch/6S978/bench"
export PYTHONPATH="$PWD/src"
PY="$ROOT/envs/main/bin/python"
if [ "$ARM" = tool ]; then
  R="${RUN:-$S/v1_tooluse_sonnet}"
  "$PY" -m dnaharness.bench.tooluse run --run "$R" --model "$M" --provider '' --budget-usd "${BUDGET:?}" \
      --concurrency 6 ${LIMIT:+--limit $LIMIT} > "$R/preds/${M##*/}.log" 2>&1
else
  export TMPDIR="$(mktemp -d /tmp/${USER}_sonnetrlm_XXXXXX)"; trap 'rm -rf "$TMPDIR"' EXIT   # private sandbox dirs
  R="${RUN:-$S/v1_rlm_sonnet}"
  "$PY" -m dnaharness.bench.rlm_arm run --run "$R" --model "$M" --arm "$ARM" --provider '' --budget-usd "${BUDGET:?}" \
      --workers "${WORKERS:-6}" --concurrency "${CONC:-6}" ${LIMIT:+--limit $LIMIT} ${SHIM:+--invoke-shim --invoke-stop} ${NOPREFILL:+--no-prefill} \
      >> "$R/preds/${M##*/}__$ARM.log" 2>&1
fi
