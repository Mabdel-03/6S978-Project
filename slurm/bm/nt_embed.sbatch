#!/bin/bash
# ChatNT-encoder (NT-v2 500M) probe features for any bm family, one shard per array task.
#   sbatch --array=0-3 --export=ALL,JOBS=<jobs.jsonl>,OUT=<emb dir>,TAG=<tag>,NSHARD=4 slurm/bm/nt_embed.sbatch
#SBATCH -J bm-nt
#SBATCH -p ou_bcs_normal
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 6:00:00
#SBATCH -o /orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/nt_%x_%A_%a.out
set -euo pipefail
R=/orcd/data/lhtsai/001/mabdel03/6S978
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj
export PYTHONPATH=$REPO/src DNAH_ROOT=$R
NSHARD=${NSHARD:-4}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$R/envs/bm-chatnt/bin/python -u -m dnaharness.bm.nt_embed --jobs "$JOBS" --out_dir "$OUT" --tag "$TAG" \
    --shard ${SLURM_ARRAY_TASK_ID:-0}/$NSHARD
