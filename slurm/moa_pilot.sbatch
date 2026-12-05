#!/bin/bash
#SBATCH --job-name=moa-pilot
#SBATCH --partition=pi_mghassem
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --exclude=node3311,node1625
#SBATCH --output=logs/slurm-%x-%j.out
# Evidence-vs-label pilot (src/dnaharness/perturb/moa_pilot.py): one model over both arms.
#   sbatch slurm/moa_pilot.sbatch Qwen/Qwen3-8B
#   sbatch --gres=gpu:a100:2 slurm/moa_pilot.sbatch Qwen/Qwen3-32B     (tp = #GPUs)
#   NOTHINK=1 sbatch ...    (thinking off)
#   SET=_v3 sbatch ...      (items_<task>_v3.jsonl -> preds_<task>_v3_<model>.jsonl)
set -euo pipefail
M="$1"
ROOT="${DNAH_ROOT:-/orcd/pool/005/hmor/6S978}"
export HF_HOME="$ROOT/hf_cache" VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0 PYTHONPATH="$PWD/src"
P="${PILOT:-$HOME/orcd/scratch/6S978/pilot_perturb}"
TP=$(echo "${CUDA_VISIBLE_DEVICES:-0}" | tr ',' '\n' | wc -l)
for T in ${TASKS:-drug gene}; do
  out="$P/preds_${T}${SET:-}_$(basename $M)${NOTHINK:+-nothink}.jsonl"; [ -s "$out" ] && { echo "skip $out"; continue; }
  "$ROOT/envs/serve/bin/python" -m dnaharness.perturb.moa_pilot run --items "$P/items_$T${SET:-}.jsonl" --model "$M" --out "$out" --tp $TP --n 3 ${NOTHINK:+--no-think}
done
