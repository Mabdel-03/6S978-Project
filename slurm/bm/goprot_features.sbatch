#!/bin/bash
# bm-goprot GPU features: GO-GPT speculations + ESM3 layer-37 probe features, one shard per array task.
#   sbatch --array=0-3 --export=ALL,NSHARD=4,WHAT="gogpt esm3" slurm/bm/goprot_features.sbatch
#SBATCH -J bm-goprot-feat
#SBATCH -p ou_bcs_normal
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o /orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/goprot_feat_%A_%a.out
set -euo pipefail
R=/orcd/data/lhtsai/001/mabdel03/6S978
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj
export HF_HOME=$R/hf_cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$REPO/src
NSHARD=${NSHARD:-4}
WHAT=${WHAT:-"gogpt esm3"}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $R/logs/bm
$R/envs/bm-brp/bin/python -u -m dnaharness.bm.families.goprot.features --what $WHAT \
    --shard ${SLURM_ARRAY_TASK_ID:-0}/$NSHARD ${LIMIT:+--limit $LIMIT} ${TAGS:+--tags $TAGS} ${OUT_TAG:+--out_tag $OUT_TAG}
