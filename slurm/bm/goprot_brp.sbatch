#!/bin/bash
# bm-goprot native arm: BioReason-Pro (RL or SFT) over one or more condition dirs, one shard per array task.
#   sbatch --array=0-1 --export=ALL,MT=rl,NSHARD=2,CONDS="wt shuf_esm3" slurm/bm/goprot_brp.sbatch
#SBATCH -J bm-goprot-brp
#SBATCH -p ou_bcs_normal
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 23:00:00
#SBATCH -o /orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/goprot_brp_%x_%A_%a.out
set -euo pipefail
R=/orcd/data/lhtsai/001/mabdel03/6S978
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj
export HF_HOME=$R/hf_cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONPATH=$REPO/src
MT=${MT:-rl}
NSHARD=${NSHARD:-1}
CONDS=${CONDS:-wt}
DS=$R/datasets/bm-goprot
dirs=""
for c in $CONDS; do dirs="$dirs $DS/$c"; done
SH=""
if [ "$NSHARD" -gt 1 ]; then SH="--shard ${SLURM_ARRAY_TASK_ID:-0}/$NSHARD"; fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for i in $(seq 1 120); do [ -f $DS/_meta/READY ] && break; sleep 60; done   # tasks written?
[ -f $DS/_meta/READY ] || { echo "tasks not ready"; exit 1; }
cd $R/logs/bm
$R/envs/bm-brp/bin/python -u -m dnaharness.bm.models.bioreason_pro --model_type $MT --dataset $dirs $SH \
    --batch_size ${BS:-64} --gpu_memory_utilization ${GMU:-0.85} ${LIMIT:+--limit $LIMIT} ${CLAIM:+--claim} ${EXCL:+--exclude_shard $EXCL} ${SUBSET_ORDER:+--subset_order $SUBSET_ORDER}
