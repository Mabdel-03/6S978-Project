#!/bin/bash
#SBATCH -J pe-tables
#SBATCH -p ou_bcs_normal,ou_bcs_low,mit_preemptable
#SBATCH --requeue
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 2:00:00
#SBATCH -o /orcd/compute/bcs/001/mabdel03/perturb-eval/logs/pe-tables-%j.out
# G2: feature/construct/QC tables for every built store of the given sources.
#   sbatch slurm/pe_tables.sbatch "--only D02 --only D03"
set -euo pipefail
PE=/orcd/compute/bcs/001/mabdel03/perturb-eval
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"  # DR-017: 1 BLAS thread + numpy SIMD pin
unset OPENBLAS_CORETYPE  # DR-017 amendment 2: a forced core type is forbidden
cd /orcd/data/manoli/001/mabdel03/6S978-Proj/Perturb-Eval
# shellcheck disable=SC2086
"$PE/envs/pe-orch/bin/perturb-eval" data tables $1
