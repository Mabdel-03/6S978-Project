#!/bin/bash
#SBATCH --job-name=ev-sft
#SBATCH --partition=pi_mghassem
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=10:00:00
#SBATCH --exclude=node3311,node1625
#SBATCH --output=logs/slurm-%x-%j.out
# Evidence-weighing SFT (src/dnaharness/perturb/evidence_sft.py): train + merge Qwen3-8B on one split, then
# evaluate the merged model (thinking off, n=3) on the split's held-out arm(s) with moa_pilot.
#   sbatch slurm/evidence_sft.sbatch gene2drug|drug2gene|within
set -euo pipefail
S="$1"
ROOT="${DNAH_ROOT:-/orcd/pool/005/hmor/6S978}"
export HF_HOME="$ROOT/hf_cache" VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0 PYTHONPATH="$PWD/src"
P="${PILOT:-$HOME/orcd/scratch/6S978/pilot_perturb}"
PY="$ROOT/envs/serve/bin/python"
AD="$P/sft/adapters/$S"; MD="$P/sft/Qwen3-8B-ev-$S"
[ -s "$AD/adapter_model.safetensors" ] || "$PY" -m dnaharness.perturb.evidence_sft train --data "$P/sft/train_$S.jsonl" --out "$AD"
[ -s "$MD/config.json" ] || "$PY" -m dnaharness.perturb.evidence_sft merge --adapter "$AD" --out "$MD"
case "$S" in gene2drug) TASKS=drug;; drug2gene) TASKS=gene;; *) TASKS="drug gene";; esac
for T in $TASKS; do
  out="$P/preds_${T}_all_$(basename $MD).jsonl"; [ -s "$out" ] && continue
  "$PY" -m dnaharness.perturb.moa_pilot run --items "$P/items_${T}_all.jsonl" --model "$MD" --out "$out" --n 3 --no-think
done
