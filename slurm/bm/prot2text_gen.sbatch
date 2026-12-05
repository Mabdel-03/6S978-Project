#!/bin/bash
#SBATCH --job-name=bm-prot2text-gen
#SBATCH --partition=ou_bcs_normal
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=23:59:00
#SBATCH --output=/orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/%x-%j.out
# bm-prot2text GPU worker. Steps (each optional, env-controlled), all resumable:
#   PAIRS=1      bio-mirage pairs.py (BioBERT BERTScore pair selection -> requests_B.jsonl)
#   EMBED=1      ESM2 / adapter mean-pooled embeddings of the manifest proteins (families/prot2text/embed.py)
#   EMBED_FULL=1 same for all 248k train-split proteins (embed.py --train-full; resumable parts)
#   SMOKE=1      bio-mirage generate.py on the first 24 requests of requests_A (cross-check of the native runner)
#   CONDS="..."  native-arm generation over these conditions, in order (models/prot2text_v2.py)
#   CONF=1       afterwards, generate the conflict condition if its tasks exist
#   RUNARGS      extra runner args, e.g. "--tag a --sync-every 5" / "--tag b --reverse --sync-every 5" so two
#                workers share the same conditions (meet in the middle; merge with --merge afterwards)
set -euo pipefail
source /orcd/data/lhtsai/001/mabdel03/6S978/bm/prot2text/env.sh
# GPU budget: at most one running job per LANE (several pending copies on different partitions; the first to
# start takes the lane lock, later ones exit at once while it runs).
if [ -n "${LANE:-}" ]; then
  LOCK=$R/bm/prot2text/locks/lane-$LANE; mkdir -p $(dirname $LOCK)
  if ! mkdir $LOCK 2>/dev/null; then
    holder=$(cat $LOCK/job 2>/dev/null || true)
    if [ -n "$holder" ] && squeue -h -j "$holder" -t R,CG 2>/dev/null | grep -q .; then
      echo "lane $LANE busy (job $holder); exiting"; exit 0; fi
    rm -rf $LOCK; mkdir $LOCK || { echo "lost lane race"; exit 0; }
  fi
  echo $SLURM_JOB_ID > $LOCK/job
  trap 'rm -rf $LOCK' EXIT
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
P=$INPUT_USE_RESULTS_DIR/protein/prot2text_v2
D=$R/datasets/bm-prot2text
cd /orcd/data/manoli/001/mabdel03/6S978-Proj/third_party/bio-mirage
if [ "${PAIRS:-0}" = 1 ] && [ ! -s $P/runs/requests_B.jsonl ]; then $PY $BM_DRIVER/pairs.py; fi
cd /tmp
# conflict tasks from requests_B (once; CPU, ~1 min)
if [ "${PAIRS:-0}" = 1 ] && [ -s $P/runs/requests_B.jsonl ] && [ ! -d $D/conf_seqA_nameB ]; then
  $PY -m dnaharness.bm.families.prot2text.build tasks --conditions conf_seqA_nameB; fi
if [ "${EMBED:-0}" = 1 ] && [ ! -s $R/bm/prot2text/emb/p2t_adapter_mean_shuf0.npz ]; then
  $PY -m dnaharness.bm.families.prot2text.embed; fi
if [ "${EMBED_FULL:-0}" = 1 ] && [ ! -s $R/bm/prot2text/emb/p2t_adapter_mean_trainfull.npz ]; then
  $PY -m dnaharness.bm.families.prot2text.embed --train-full; fi
if [ "${SMOKE:-0}" = 1 ]; then
  (cd /orcd/data/manoli/001/mabdel03/6S978-Proj/third_party/bio-mirage && \
   $PY $BM_DRIVER/generate.py --requests $P/runs/requests_A.jsonl --out $P/runs/smoke_gen --limit 24); fi
if [ -n "${CONDS:-}" ]; then
  dirs=""; for c in $CONDS; do if [ -d $D/$c ]; then dirs="$dirs $D/$c"; fi; done
  $PY -m dnaharness.bm.models.prot2text_v2 --dataset $dirs ${RUNARGS:-}
fi
if [ "${CONF:-0}" = 1 ] && [ -d $D/conf_seqA_nameB ]; then
  $PY -m dnaharness.bm.models.prot2text_v2 --dataset $D/conf_seqA_nameB ${RUNARGS:-}; fi
echo ALLDONE
