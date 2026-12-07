#!/bin/bash
#SBATCH -J pe-g2
#SBATCH -p ou_bcs_normal,mit_normal
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 8:00:00
#SBATCH -o /orcd/compute/bcs/001/mabdel03/perturb-eval/logs/pe-g2-%j.out
#
# G2 gate: receipts/lock, D01 inventory, every store (rehash, alignment, library, constructs, T-D08 design),
# T-D11 author-annotation + Y-gene sex check + known-bad rejection, lineage graphs, outcomes-vs-tables, contract
# tests. Writes $PE/derived/g2/<run>/g2.json; exit 3 = hard stop.
set -euo pipefail
PE=/orcd/compute/bcs/001/mabdel03/perturb-eval
cd /orcd/data/manoli/001/mabdel03/6S978-Proj/Perturb-Eval
export XDG_CACHE_HOME="$PE/cache" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"  # DR-017: 1 BLAS thread + numpy SIMD pin
unset OPENBLAS_CORETYPE  # DR-017 amendment 2: a forced core type is forbidden
echo "[pe-g2] node $(hostname) job ${SLURM_JOB_ID:-local} $(date -u +%FT%TZ)"
set +e
"$PE/envs/pe-orch/bin/python" -m perturb_eval.data.g2 --root "$PE" ${1:-}
rc=$?
set -e
echo "[pe-g2] exit $rc $(date -u +%FT%TZ)"
exit $rc
