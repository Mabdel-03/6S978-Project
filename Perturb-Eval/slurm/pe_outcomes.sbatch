#!/bin/bash
#SBATCH -J pe-outcomes
#SBATCH -p ou_bcs_normal,mit_normal
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 12:00:00
#SBATCH -o /orcd/compute/bcs/001/mabdel03/perturb-eval/logs/pe-outcomes-%j.out
#
# G3: private outcomes for ONE store (shared control bootstrap, per-construct Δ̂ / s.e.).
#   sbatch slurm/pe_outcomes.sbatch D02 K562_essential_raw_singlecell_01.h5ad
set -euo pipefail
SID="$1"; FILE="$2"
PE=/orcd/compute/bcs/001/mabdel03/perturb-eval
REPO_PE=/orcd/data/manoli/001/mabdel03/6S978-Proj/Perturb-Eval
ENV="$PE/envs/pe-orch"
export XDG_CACHE_HOME="$PE/cache" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"  # DR-017: 1 BLAS thread + numpy SIMD pin
unset OPENBLAS_CORETYPE  # DR-017 amendment 2: a forced core type is forbidden
cd "$REPO_PE"
echo "[pe-outcomes] $SID/$FILE node $(hostname) job ${SLURM_JOB_ID:-local} $(date -u +%FT%TZ)"
/usr/bin/time -v "$ENV/bin/perturb-eval" data outcomes --only "$SID" --file "$FILE" 2> >(grep -E "Elapsed|Maximum resident|Exit status|Error|error" >&2)
echo "[pe-outcomes] done $(date -u +%FT%TZ)"
