#!/bin/bash
#SBATCH -J pe-harbor
#SBATCH -p ou_bcs_normal,mit_normal
#SBATCH -c 16
#SBATCH --mem=48G
#SBATCH -t 6:00:00
#SBATCH -o /orcd/compute/bcs/001/mabdel03/perturb-eval/logs/pe-harbor-%j.out
#
# Harbor 0.27 work on ORCD Singularity (CPU): `python -m perturb_eval.harbor.<MODULE> ARGS...`, e.g.
#   sbatch slurm/pe_harbor.sbatch oracle_check --subset-path $PE/harbor/<release>/singularity/<subset> --nop
# Same environment hygiene as G1: apptainer bind paths unset (no lab storage inside sandboxes), caches under $PE.
set -euo pipefail
MODULE="$1"; shift
PE=/orcd/compute/bcs/001/mabdel03/perturb-eval
REPO_PE=/orcd/data/manoli/001/mabdel03/6S978-Proj/Perturb-Eval
ENV="$PE/envs/pe-orch"
export HF_HOME="$PE/hf_cache" XDG_CACHE_HOME="$PE/cache" UV_CACHE_DIR="$PE/cache/uv" PIP_CACHE_DIR="$PE/cache/pip"
export APPTAINER_CACHEDIR="$PE/cache/apptainer" SINGULARITY_CACHEDIR="$PE/cache/apptainer"
export TMPDIR="/tmp/pe-harbor-${SLURM_JOB_ID:-$$}"; mkdir -p "$TMPDIR"
unset OPENBLAS_CORETYPE; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"
source /etc/profile.d/modules.sh
module load apptainer
unset APPTAINER_BINDPATH APPTAINER_BIND SINGULARITY_BINDPATH SINGULARITY_BIND
command -v singularity >/dev/null || command -v apptainer >/dev/null
cleanup() { rm -rf "$TMPDIR"; }
trap cleanup EXIT
trap 'exit 143' TERM INT
cd "$REPO_PE"
echo "[pe-harbor] $MODULE node $(hostname) job ${SLURM_JOB_ID:-local} $(date -u +%FT%TZ)"
set +e
PYTHONPATH="$REPO_PE/src" "$ENV/bin/python" -m "perturb_eval.harbor.$MODULE" "$@"
rc=$?
set -e
echo "[pe-harbor] exit $rc $(date -u +%FT%TZ)"
exit $rc
