#!/bin/bash
# bm-goprot contamination-clean within-family readout: GPU feature stages.
#   item features (ESM3 layer 37 + GO-GPT) for the clean pair members:
#     sbatch --array=0-3 --export=ALL,STAGE=items,NSHARD=4,WHAT="gogpt esm3" slurm/bm/goprot_cleanfam_feat.sbatch
#   ESM3 reference embeddings for the 105,354 in-window post-training proteins (graded-novelty axis):
#     sbatch --array=0-5 --export=ALL,STAGE=trainemb,NSHARD=6 slurm/bm/goprot_cleanfam_feat.sbatch
#SBATCH -J bm-goprot-cleanfeat
#SBATCH -p ou_bcs_normal
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 8:00:00
#SBATCH -o /orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/goprot_cleanfam_feat_%A_%a.out
set -euo pipefail
R=/orcd/data/lhtsai/001/mabdel03/6S978
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj
export HF_HOME=$R/hf_cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$REPO/src
NSHARD=${NSHARD:-4}
STAGE=${STAGE:-items}
WHAT=${WHAT:-"gogpt esm3"}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $R/logs/bm
CF=$REPO/src/dnaharness/bm/families/goprot/cleanfam.py
if [ "$STAGE" = "trainemb" ]; then
  $R/envs/bm-brp/bin/python -u $CF train_emb \
      --shard ${SLURM_ARRAY_TASK_ID:-0}/$NSHARD --out_tag "${SLURM_JOB_ID}"
else
  # one output file per worker: shared append targets get clobbered over NFS
  $R/envs/bm-brp/bin/python -u $CF features \
      --what $WHAT --shard ${SLURM_ARRAY_TASK_ID:-0}/$NSHARD --batch ${BS:-16} ${REVERSE:+--reverse} \
      --out_tag "${SLURM_JOB_ID}"
fi
