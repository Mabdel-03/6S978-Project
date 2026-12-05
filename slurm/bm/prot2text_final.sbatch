#!/bin/bash
#SBATCH --job-name=bm-prot2text-final
#SBATCH --partition=pi_manoli,ou_bcs_normal,ou_bcs_low
#SBATCH --requeue
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=/orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/%x-%j.out
# After generation: merge worker answer files, GPU BERTScore with BioMirage's scorers, bm-terms analysis,
# bm.collect table, then (EMBED_FULL=1) ESM2/adapter embeddings of all 248k train proteins for the probe refit.
set -euo pipefail
source /orcd/data/lhtsai/001/mabdel03/6S978/bm/prot2text/env.sh
D=$R/datasets/bm-prot2text
cd /tmp
$PY -m dnaharness.bm.models.prot2text_v2 --merge --dataset $D/wt $D/no_name_taxon $D/shuf_seq $D/no_name_taxon+shuf_seq $D/conf_seqA_nameB
$PY -m dnaharness.bm.families.prot2text.export
$PY -m dnaharness.bm.families.prot2text.bmscore --device cuda
$PY -m dnaharness.bm.families.prot2text.analysis
(cd /orcd/data/manoli/001/mabdel03/6S978-Proj && $PY -m dnaharness.bm.collect --family prot2text --model prot2text-v2 \
   --out results/bm/prot2text/prot2text-v2.parquet > /dev/null) || echo "collect failed"
if [ "${EMBED_FULL:-1}" = 1 ]; then $PY -m dnaharness.bm.families.prot2text.embed --train-full; fi
echo ALLDONE
