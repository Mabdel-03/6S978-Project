#!/bin/bash
#SBATCH -J regmech-batch
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 6:00:00
#SBATCH -o /orcd/data/lhtsai/001/mabdel03/6S978/logs/regmech/batch_%x_%j.out
#
# RegMech native batch runner (bm.regmech.batch): offline vLLM with the SAME renderer / handle policy / seed rule /
# token budget as RegMechDirectAgent + gateway, for one ledger label (= one model x attempt) of a rendered run.
#   sbatch -p <part> --gres=gpu:<type>:1 --export=ALL slurm/regmech_batch.sbatch <run_id> '<label>' [extra args]
# Always request a full GPU type (a bare gpu:1 can land on a MIG slice); never B200 for vLLM.
set -euo pipefail
R=/orcd/data/lhtsai/001/mabdel03/6S978
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj
cd "$REPO"
[ $# -ge 2 ] || { echo "usage: sbatch $0 <run_id> <label> [extra batch args]"; exit 2; }
export DNAH_ROOT="$R" HF_HOME="$R/hf_cache" PYTHONPATH="$REPO/src" HF_HUB_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0
export DNAH_MAX_MODEL_LEN="${DNAH_MAX_MODEL_LEN:-32768}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"$R/envs/serve/bin/python" -u -m dnaharness.bm.regmech.batch --run "$1" --label "$2" "${@:3}"
echo "[done]"
