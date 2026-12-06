#!/bin/bash
#SBATCH -J pe-g1
#SBATCH -p ou_bcs_normal,mit_normal
#SBATCH -c 16
#SBATCH --mem=48G
#SBATCH -t 2:00:00
#SBATCH -o /orcd/compute/bcs/001/mabdel03/perturb-eval/logs/pe-g1-%j.out
#
# Gate G1: real Harbor 0.27 runs on ORCD Singularity (oracle/nop, regrade, trusted agent with injected
# failures, isolation probe, Docker lint/round trip). Receipts: $PE/runs/g1-<stamp>/receipts/g1.json
set -euo pipefail
PE=/orcd/compute/bcs/001/mabdel03/perturb-eval
REPO_PE=/orcd/data/manoli/001/mabdel03/6S978-Proj/Perturb-Eval
ENV="$PE/envs/pe-orch"
export HF_HOME="$PE/hf_cache" XDG_CACHE_HOME="$PE/cache" UV_CACHE_DIR="$PE/cache/uv" PIP_CACHE_DIR="$PE/cache/pip"
export APPTAINER_CACHEDIR="$PE/cache/apptainer" SINGULARITY_CACHEDIR="$PE/cache/apptainer"
export TMPDIR="/tmp/pe-g1-${SLURM_JOB_ID:-$$}"; mkdir -p "$TMPDIR"
source /etc/profile.d/modules.sh
module load apptainer
# the apptainer module exports bind paths (/orcd,/nfs) that would expose lab storage inside sandboxes
unset APPTAINER_BINDPATH APPTAINER_BIND SINGULARITY_BINDPATH SINGULARITY_BIND
command -v singularity >/dev/null || command -v apptainer >/dev/null
cleanup() { rm -rf "$TMPDIR"; }
trap cleanup EXIT
trap 'exit 143' TERM INT
cd "$REPO_PE"
echo "[pe-g1] node $(hostname) job ${SLURM_JOB_ID:-local} $(date -u +%FT%TZ)"
PYTHONPATH="$REPO_PE/src" "$ENV/bin/python" -m perturb_eval.harbor.g1 "$@"
