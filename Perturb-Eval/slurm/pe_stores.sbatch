#!/bin/bash
#SBATCH -J pe-stores
#SBATCH -p ou_bcs_normal,mit_normal
#SBATCH -c 8
#SBATCH --mem=256G
#SBATCH -t 12:00:00
#SBATCH -o /orcd/compute/bcs/001/mabdel03/perturb-eval/logs/pe-stores-%j.out
#
# G2: build the construct-sorted CSR store for ONE field-mapped raw file, then its feature/construct/QC tables.
#   sbatch slurm/pe_stores.sbatch D02 K562_gwps_raw_singlecell_01.h5ad
# Scratch (file-order CSR, ~6 bytes/nnz) goes to node-local /tmp when it has room, else to $PE/scratch.
set -euo pipefail
SID="$1"; FILE="$2"
PE=/orcd/compute/bcs/001/mabdel03/perturb-eval
REPO_PE=/orcd/data/manoli/001/mabdel03/6S978-Proj/Perturb-Eval
ENV="$PE/envs/pe-orch"
export XDG_CACHE_HOME="$PE/cache" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"  # DR-017: 1 BLAS thread + numpy SIMD pin
unset OPENBLAS_CORETYPE  # DR-017 amendment 2: a forced core type is forbidden
RAW="$PE/raw/$SID/$FILE"
[ -f "$RAW" ] || RAW="$PE/canonical/$SID/_import/$FILE"   # importer formats (e.g. D05 GEO 10x)
if [ -f "$RAW" ]; then need=$(( $(stat -c %s "$RAW") * 7 / 10 )); else need=$(( 8*1024*1024*1024 )); fi
avail=$(df -B1 --output=avail /tmp | tail -1)
if [ "$avail" -gt $(( need + 20*1024*1024*1024 )) ]; then SCR="/tmp/pe-stores-${SLURM_JOB_ID:-$$}"; else SCR="$PE/scratch/stores-${SLURM_JOB_ID:-$$}"; fi
mkdir -p "$SCR"; trap 'rm -rf "$SCR"' EXIT
cd "$REPO_PE"
echo "[pe-stores] $SID/$FILE node $(hostname) job ${SLURM_JOB_ID:-local} scratch $SCR (need~$need avail $avail) $(date -u +%FT%TZ)"
/usr/bin/time -v "$ENV/bin/perturb-eval" data build-stores --only "$SID" --file "$FILE" --scratch "$SCR" 2> >(tail -25 >&2)
"$ENV/bin/perturb-eval" data tables --only "$SID" || echo "[pe-stores] tables deferred (HGNC reference not yet acquired?)"
echo "[pe-stores] done $(date -u +%FT%TZ)"
