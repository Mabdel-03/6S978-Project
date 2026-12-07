#!/bin/bash
#SBATCH -J pe-gxb
#SBATCH -p ou_bcs_normal,ou_bcs_low,mit_preemptable
#SBATCH --requeue
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o /orcd/compute/bcs/001/mabdel03/perturb-eval/logs/pe-gxb-%A_%a.out
#
# Gate GX-b (DR-031): extended sources D08/D09/D11 through the core pipeline. Every step is idempotent/resume-safe.
#   sbatch slurm/pe_gxb.sbatch check-sources                        # receipts == lock; D08/D09 raw re-hashed
#   sbatch slurm/pe_gxb.sbatch build-stores --only D08 --file F     # importer + canonical CSR store
#   sbatch --array=0-39 slurm/pe_gxb.sbatch tahoe-bucket            # D11 phase 1, part = array index
#   sbatch --array=0-49 slurm/pe_gxb.sbatch d11-store LIST          # D11 phase 2: line LIST[index] -> store
#   sbatch --array=0-49 slurm/pe_gxb.sbatch d11-each outcomes LIST  # per-file gx command over the D11 list
#   sbatch --array=0-48 slurm/pe_gxb.sbatch each-index contrasts    # D11 P06: pair = array index
#   sbatch slurm/pe_gxb.sbatch <any other `perturb-eval gx` command and options>
set -euo pipefail
MODE="$1"; shift
PE=/orcd/compute/bcs/001/mabdel03/perturb-eval
ENV="$PE/envs/pe-orch"
export XDG_CACHE_HOME="$PE/cache" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"  # DR-017
unset OPENBLAS_CORETYPE  # DR-017 amendment 2: a forced core type is forbidden
cd /orcd/data/manoli/001/mabdel03/6S978-Proj/Perturb-Eval
echo "[pe-gxb] $MODE $* node $(hostname) job ${SLURM_JOB_ID:-local} task ${SLURM_ARRAY_TASK_ID:-none} $(date -u +%FT%TZ)"
SCR="$PE/scratch/gxb/csr"
mkdir -p "$SCR"
set +e
case "$MODE" in
  tahoe-bucket) "$ENV/bin/perturb-eval" gx tahoe-bucket --root "$PE" --part "${SLURM_ARRAY_TASK_ID:?array index}" "$@" ;;
  d11-store)    LIST="$1"; shift
                F=$(sed -n "$(( ${SLURM_ARRAY_TASK_ID:?array index} + 1 ))p" "$LIST")
                "$ENV/bin/perturb-eval" gx build-stores --root "$PE" --only D11 --file "$F" --scratch "$SCR" "$@" ;;
  d11-each)     CMD="$1"; LIST="$2"; shift 2   # any per-file gx command over the D11 list: array index -> file
                F=$(sed -n "$(( ${SLURM_ARRAY_TASK_ID:?array index} + 1 ))p" "$LIST")
                "$ENV/bin/perturb-eval" gx "$CMD" --root "$PE" --only D11 --file "$F" "$@" ;;
  each-index)   CMD="$1"; shift                 # gx command taking --index (P06 pairs): array index -> pair
                "$ENV/bin/perturb-eval" gx "$CMD" --root "$PE" --index "${SLURM_ARRAY_TASK_ID:?array index}" "$@" ;;
  build-stores) "$ENV/bin/perturb-eval" gx build-stores --root "$PE" --scratch "$SCR" "$@" ;;
  *)            "$ENV/bin/perturb-eval" gx "$MODE" --root "$PE" "$@" ;;
esac
rc=$?
echo "[pe-gxb] exit $rc $(date -u +%FT%TZ)"
exit $rc
