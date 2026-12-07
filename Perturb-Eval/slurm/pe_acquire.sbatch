#!/bin/bash
#SBATCH -J pe-acquire
#SBATCH -p ou_bcs_normal,mit_normal
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 12:00:00
#SBATCH -o /orcd/compute/bcs/001/mabdel03/perturb-eval/logs/pe-acquire-%j.out
#
# WP2: acquire a subset (copy/download + verify; mismatch = hard stop), optionally then inspect + lock.
#   sbatch slurm/pe_acquire.sbatch "--only REF_HGNC --only REF_REACTOME" [post]
# Receipts are merged, never overwritten (first acquisition time kept; different content = hard stop).
set -euo pipefail
ARGS="$1"; POST="${2:-}"
PE=/orcd/compute/bcs/001/mabdel03/perturb-eval
REPO_PE=/orcd/data/manoli/001/mabdel03/6S978-Proj/Perturb-Eval
ENV="$PE/envs/pe-orch"
export HF_HOME="$PE/hf_cache" XDG_CACHE_HOME="$PE/cache" HF_HUB_DISABLE_TELEMETRY=1
export TMPDIR="/tmp/pe-acquire-${SLURM_JOB_ID:-$$}"; mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
cd "$REPO_PE"
echo "[pe-acquire] $ARGS node $(hostname) job ${SLURM_JOB_ID:-local} $(date -u +%FT%TZ)"
# shellcheck disable=SC2086
"$ENV/bin/perturb-eval" sources acquire $ARGS
if [ "$POST" = "post" ]; then
  "$ENV/bin/perturb-eval" sources inspect
  "$ENV/bin/perturb-eval" sources lock
fi
echo "[pe-acquire] done $(date -u +%FT%TZ)"
