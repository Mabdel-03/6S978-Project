#!/bin/bash
# Text-only LLM arm (the construction check) over bm Harbor condition dirs. Full GPU types only, never B200.
#   sbatch --export=ALL,TAG=qwen3-32b,DATASETS="R/datasets/bm-x/no_prot ...",EXTRA="--limit 600" slurm/bm/text_llm.sbatch
# Fixed comparison sample (bm.models.ood_prompt): SAMPLE="rulecomp-atoms ..." instead of DATASETS, e.g.
#   sbatch --export=ALL,TAG=qwen3-4b-text,MODEL=<snapshot>,TP=1,SAMPLE="rulecomp-atoms ...",EXTRA="--think" ...
#SBATCH -J bm-textllm
#SBATCH -p ou_bcs_normal
#SBATCH --gres=gpu:a100:2
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 12:00:00
#SBATCH -o /orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/textllm_%x_%j.out
set -euo pipefail
R=/orcd/data/lhtsai/001/mabdel03/6S978
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj
export HF_HOME=$R/hf_cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=$REPO/src DNAH_ROOT=$R
export TMPDIR="/tmp/dnah-${SLURM_JOB_ID:-$$}"; mkdir -p "$TMPDIR"
# As in slurm/serve_and_run.sbatch: vLLM's FlashInfer sampler JIT-compiles with nvcc, which GPU nodes do not
# have on PATH (the first run of this script died in the startup profile run with "Could not find nvcc"), and
# on Hopper vLLM 0.21 warms up a DeepGEMM kernel even for bf16 models.
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_USE_DEEP_GEMM=0
MODEL=${MODEL:-$R/hf_cache/hub/models--Qwen--Qwen3-32B/snapshots/9216db5781bf21249d130ec9da846c4624c16137}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
case "${CUDA_VISIBLE_DEVICES:-}" in *MIG-*) echo "MIG slice; request a full GPU type"; exit 4;; esac
$R/envs/serve/bin/python -u -m dnaharness.bm.models.text_llm --model "$MODEL" --tag "$TAG" --tp ${TP:-2} \
    ${SAMPLE:+--sample $SAMPLE} ${DATASETS:+--dataset $DATASETS} ${EXTRA:-}
