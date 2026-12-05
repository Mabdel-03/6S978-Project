#!/bin/bash
# Final-eval reference arms (bm.facts_arms): a text root over the facts prompts of the fixed sample.
# Full GPU types only, never B200 (vLLM's FlashInfer needs nvcc).
#   sbatch --export=ALL,TAG=qwen3-32b,MODEL=<snapshot>,TP=2,ARMS="facts_true facts_probe facts_probe_mismatch" \
#       slurm/bm/facts_arms.sbatch
#   sbatch --gres=gpu:a100:1 --export=ALL,TAG=qwen3-4b,MODEL=<snapshot>,TP=1 slurm/bm/facts_arms.sbatch
#SBATCH -J bm-facts
#SBATCH -p ou_bcs_normal
#SBATCH --gres=gpu:a100:2
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 12:00:00
#SBATCH -o /orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/facts_%x_%j.out
set -euo pipefail
R=/orcd/data/lhtsai/001/mabdel03/6S978
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj
export HF_HOME=$R/hf_cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=$REPO/src DNAH_ROOT=$R
export TMPDIR="/tmp/dnah-${SLURM_JOB_ID:-$$}"; mkdir -p "$TMPDIR"
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0      # no nvcc on GPU nodes (see text_llm.sbatch)
MODEL=${MODEL:-$R/hf_cache/hub/models--Qwen--Qwen3-32B/snapshots/9216db5781bf21249d130ec9da846c4624c16137}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
case "${CUDA_VISIBLE_DEVICES:-}" in *MIG-*) echo "MIG slice; request a full GPU type"; exit 4;; esac
$R/envs/serve/bin/python -u -m dnaharness.bm.facts_arms run --model "$MODEL" --tag "$TAG" --tp ${TP:-2} \
    --arm ${ARMS:-facts_true facts_probe} --think ${EXTRA:-}
