#!/bin/bash
#SBATCH --job-name=bm-prot2text-score
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=/orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/%x-%j.out
# CPU BERTScore pass with BioMirage's scorers (bmscore.py swaps only the device), then bm-terms analysis and
# probe-target report. Works on partial generations (any completed subset).
set -euo pipefail
source /orcd/data/lhtsai/001/mabdel03/6S978/bm/prot2text/env.sh
export OMP_NUM_THREADS=32 MKL_NUM_THREADS=32
D=$R/datasets/bm-prot2text
cd /tmp
if [ "${MERGE:-0}" = 1 ]; then
  $PY -m dnaharness.bm.models.prot2text_v2 --merge --dataset $D/wt $D/no_name_taxon $D/shuf_seq $D/no_name_taxon+shuf_seq $D/conf_seqA_nameB
  (cd /orcd/data/manoli/001/mabdel03/6S978-Proj && $PY -m dnaharness.bm.collect --family prot2text --model prot2text-v2 \
     --out results/bm/prot2text/prot2text-v2.parquet > /dev/null) || echo "collect failed"
fi
$PY -m dnaharness.bm.families.prot2text.export
$PY -m dnaharness.bm.families.prot2text.bmscore --device ${DEVICE:-cpu}
$PY -m dnaharness.bm.families.prot2text.analysis
$PY -m dnaharness.bm.families.prot2text.probes report --preds ${PREDS:-probe_preds_wide.parquet}
$PY -m dnaharness.bm.families.prot2text.report > /dev/null
echo ALLDONE
