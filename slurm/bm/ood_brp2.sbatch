#!/bin/bash
# OOD compositional suite: BioReason-Pro 2 9B (sft | rl) on the fixed comparison sample (results/bm/ood_suite/sample.json).
# Answers: R/bm_runs/<dataset>/bioreason-pro-2-9b-<MT>/<condition>/answers.jsonl. One job per (checkpoint, dataset
# group), so no two jobs write the same file.
#   sbatch --export=ALL,MT=rl,DATASETS="rulecomp-atoms rulecomp-flat-id" slurm/bm/ood_brp2.sbatch
#   EXTRA="--limit 8" for a smoke run.
#SBATCH -J bm-ood-brp2
#SBATCH -p pi_manoli,pi_tpoggio,ou_bcs_normal
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH -o /orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/ood_brp2_%j.out
set -euo pipefail
R=/orcd/data/lhtsai/001/mabdel03/6S978
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj
export HF_HOME=$R/hf_cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false DNAH_ROOT=$R
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONPATH=$REPO/src
MT=${MT:-rl}
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
cd $R/logs/bm
$R/envs/bm-brp2/bin/python -u -m dnaharness.bm.models.brp2_ood --model_type $MT --datasets $DATASETS \
    --batch_size ${BS:-32} --gpu_memory_utilization ${GMU:-0.45} ${EXTRA:-}
