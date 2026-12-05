#!/bin/bash
# ESM3 layer-37 probe features (BioReason-Pro's own encoder) for any bm family, one shard per array task.
#   sbatch --array=0-7 --export=ALL,JOBS=<jobs.jsonl>,OUT=<emb dir>,TAG=<tag>,NSHARD=8 slurm/bm/esm3_embed.sbatch
# Resumable: keys already present in <OUT>/<TAG>.part*.npz are skipped.
#SBATCH -J bm-esm3
#SBATCH -p ou_bcs_normal
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o /orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/esm3_%x_%A_%a.out
set -euo pipefail
R=/orcd/data/lhtsai/001/mabdel03/6S978
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj
export HF_HOME=$R/hf_cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$REPO/src
NSHARD=${NSHARD:-8}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$R/envs/bm-brp/bin/python -u -m dnaharness.bm.esm3_embed --jobs "$JOBS" --out_dir "$OUT" --tag "$TAG" \
    --shard ${SLURM_ARRAY_TASK_ID:-0}/$NSHARD
