#!/bin/bash
#SBATCH --job-name=bm-chatnt-gpu
#SBATCH --partition=pi_manoli
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00
#SBATCH --output=/orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/%x-%j.out
#
# GPU steps of bm-chatnt (R/envs/bm-chatnt; ChatNT bf16 needs ~16 GB):
#   sbatch -J bm-chatnt-smoke slurm/bm/chatnt_gpu.sbatch -m dnaharness.bm.models.chatnt_embed --check
#   sbatch -J bm-chatnt-embed slurm/bm/chatnt_gpu.sbatch -m dnaharness.bm.models.chatnt_embed
#   sbatch -J bm-chatnt-wt    slurm/bm/chatnt_gpu.sbatch -m dnaharness.bm.models.chatnt --dataset $R/datasets/bm-chatnt/wt
# Other partitions: sbatch -p ou_bcs_normal --time=1-00:00:00 ... (always a full GPU type: --gres=gpu:a100:1)
set -euo pipefail
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj
R=/orcd/data/lhtsai/001/mabdel03/6S978
cd "$REPO"
export PYTHONPATH="$REPO/src" HF_HOME="$R/hf_cache" DNAH_ROOT="$R" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
echo "host $(hostname) gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start $(date)"
echo "args: $*"
"$R/envs/bm-chatnt/bin/python" "$@"
echo "end $(date)"
