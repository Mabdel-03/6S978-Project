#!/bin/bash
#SBATCH -J pe-sources
#SBATCH -p ou_bcs_normal,mit_normal
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 12:00:00
#SBATCH -o /orcd/compute/bcs/001/mabdel03/perturb-eval/logs/pe-sources-%j.out
#
# WP2: acquire (copy/download + verify publisher/prior checksums; mismatch = hard stop), inspect, lock.
#   sbatch slurm/pe_sources.sbatch [--only D04 --only D05 ...]
set -euo pipefail
PE=/orcd/compute/bcs/001/mabdel03/perturb-eval
REPO_PE=/orcd/data/manoli/001/mabdel03/6S978-Proj/Perturb-Eval
ENV="$PE/envs/pe-orch"
export HF_HOME="$PE/hf_cache" XDG_CACHE_HOME="$PE/cache" HF_HUB_DISABLE_TELEMETRY=1
export TMPDIR="/tmp/pe-sources-${SLURM_JOB_ID:-$$}"; mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
cd "$REPO_PE"
echo "[pe-sources] node $(hostname) job ${SLURM_JOB_ID:-local} $(date -u +%FT%TZ)"
"$ENV/bin/perturb-eval" sources acquire "$@"
"$ENV/bin/perturb-eval" sources inspect
"$ENV/bin/perturb-eval" sources lock
echo "[pe-sources] done $(date -u +%FT%TZ)"
