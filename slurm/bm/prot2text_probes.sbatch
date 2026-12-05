#!/bin/bash
#SBATCH --job-name=bm-prot2text-probes
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH --output=/orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/%x-%j.out
# CPU: text / bio / joint probe fits for bm-prot2text (families/prot2text/probes.py fit), then the
# bm.probe.residual_signal protocol cross-check on the category target (PROTOCOL=1).
set -euo pipefail
source /orcd/data/lhtsai/001/mabdel03/6S978/bm/prot2text/env.sh
export OMP_NUM_THREADS=${NT:-4} OPENBLAS_NUM_THREADS=${NT:-4} MKL_NUM_THREADS=${NT:-4}
cd /tmp
$PY -m dnaharness.bm.families.prot2text.probes fit --jobs ${JOBS:-8} ${ARGS:-}
if [ "${PROTOCOL:-0}" = 1 ]; then $PY -m dnaharness.bm.families.prot2text.protocol; fi
echo ALLDONE
