#!/bin/bash
#SBATCH --job-name=kd-v2
#SBATCH --partition=pi_mghassem
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=10:00:00
#SBATCH --exclude=node3311,node1625
# Gene track v2 (build_kd_v2.py): run one or more Qwen3 models over $B/items.jsonl, thinking on, 2 samples,
# sequentially in one job (vLLM, tp = #GPUs). Private TMPDIR, removed on exit.
#   sbatch -o $B/logs/%x-%j.out slurm/kd_v2_run.sbatch Qwen/Qwen3-8B Qwen/Qwen3-14B
#   sbatch -o $B/logs/%x-%j.out --gres=gpu:a100:2 slurm/kd_v2_run.sbatch Qwen/Qwen3-32B
set -euo pipefail
ROOT="${DNAH_ROOT:-/orcd/pool/005/hmor/6S978}"
B="${BENCH:-$HOME/orcd/scratch/6S978/bench/v2_kd}"
export HF_HOME="$ROOT/hf_cache" VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0 PYTHONPATH="$PWD/src"
export TMPDIR="$(mktemp -d /tmp/kdv2_${SLURM_JOB_ID:-x}_XXXX)"; trap 'rm -rf "$TMPDIR"' EXIT
TP=$(echo "${CUDA_VISIBLE_DEVICES:-0}" | tr ',' '\n' | wc -l)
mkdir -p "$B/preds"
for M in "$@"; do
  out="$B/preds/$(basename $M).jsonl"
  [ -s "$out" ] && { echo "exists: $out"; continue; }
  echo "$(date) start $M tp=$TP"
  "$ROOT/envs/serve/bin/python" -m dnaharness.perturb.moa_pilot run --items "$B/${ITEMS:-items.jsonl}" --model "$M" \
    --out "$out.tmp" --tp $TP --n "${N:-2}" && mv "$out.tmp" "$out"
  echo "$(date) done $M"
done
