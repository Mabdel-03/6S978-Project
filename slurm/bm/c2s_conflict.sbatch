#!/bin/bash
#SBATCH --job-name=bm-c2s-27b-conf
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=/orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/%x-%j.out
# immune3 evidence conflict for C2S-Scale 27B: validation gate prompts -> conflict tasks -> native arm.
set -eo pipefail
export R=/orcd/data/lhtsai/001/mabdel03/6S978
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj
export HF_HOME=$R/hf_cache HF_HUB_OFFLINE=1 PYTHONPATH=$REPO/src
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0
export VLLM_CACHE_ROOT=$R/bm/c2s/vllm_cache TRITON_CACHE_DIR=$R/bm/c2s/triton_cache
cd $REPO
if [ -n "${SLURM_JOB_ID:-}" ]; then
  TAG=$(squeue -h -j $SLURM_JOB_ID -o %k)
  if [ -n "$TAG" ] && [ "$TAG" != "(null)" ]; then
    squeue -u $USER -h -t PD -o "%i %k" | awk -v t="$TAG" -v me="$SLURM_JOB_ID" '$2==t && $1!=me {print $1}' | xargs -r scancel
  fi
fi
D=$R/bm/c2s/conflict
echo "[$(date)] host=$(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
$R/envs/serve/bin/python -m dnaharness.bm.models.c2s --model c2s-27b --prompt_file $D/validation_prompts.jsonl --prompt_out $D/validation_out.jsonl
$R/envs/bm-c2s/bin/python -m dnaharness.bm.families.c2s.conflict conflict
DS=$R/datasets/bm-c2s
$R/envs/serve/bin/python -m dnaharness.bm.models.c2s --model c2s-27b --dataset $DS/conf_desc_base $DS/conf_desc
echo "[$(date)] done"
