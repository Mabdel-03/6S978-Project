#!/bin/bash
#SBATCH --job-name=biomodels
#SBATCH --partition=pi_mghassem
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=6:00:00
#SBATCH --exclude=node3311,node1625
#SBATCH --output=logs/slurm-%x-%j.out
# Biology-specialised vs base models on the v1 drug items (src/dnaharness/bench/biomodels.py, appendix §F14).
#   sbatch slurm/biomodels.sbatch lp  vandijklab/C2S-Scale-Gemma-2-2B [--check 3]
#   sbatch --gres=gpu:a100:1 slurm/biomodels.sbatch lp vandijklab/C2S-Scale-Gemma-2-27B    (27B bf16 needs ~55 GB)
#   sbatch --gres=gpu:a100:1 slurm/biomodels.sbatch gen google/gemma-2-27b-it                (instruct models only)
#   sbatch -p mit_normal --gres=none --mem=16G slurm/biomodels.sbatch fetch google/gemma-2-27b   (download only)
#   extra args go to biomodels.py (--variant sp, --limit N with BENCH=<smoke dir>)
# Weights go to HF_HOME on scratch. The only token used is the user's own ~/.config/huggingface/token (gated Gemma /
# TxGemma); it is never printed. ~/.bashrc points HF_HOME at a shared lab cache, so it is overridden here.
set -euo pipefail
CMD="$1"; M="$2"; shift 2
ROOT=/orcd/pool/005/hmor/6S978
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
export HF_HOME="$HOME/orcd/scratch/6S978/hf" HF_HUB_DISABLE_TELEMETRY=1 PYTHONPATH="$PWD/src"
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0
export TMPDIR="/tmp/$USER.biomodels.${SLURM_JOB_ID:-$$}"; mkdir -p -m 700 "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
TOKF="$HOME/.config/huggingface/token"
[ -s "$TOKF" ] && export HF_TOKEN="$(tr -d '[:space:]' < "$TOKF")"
B="${BENCH:-$HOME/orcd/scratch/6S978/bench/v1_biomodels}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
"$ROOT/envs/serve/bin/python" -m dnaharness.bench.biomodels "$CMD" --bench "$B" --model "$M" "$@"
