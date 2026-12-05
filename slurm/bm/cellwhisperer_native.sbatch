#!/bin/bash
#SBATCH --job-name=bm-cellwhisperer-native
#SBATCH --partition=pi_manoli
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/%x-%j.out
# CellWhisperer chat-model native arm over bm-cellwhisperer condition dirs.
#   sbatch slurm/bm/cellwhisperer_native.sbatch <cmd file>    (each line: args for dnaharness.bm.models.cellwhisperer)
#   sbatch slurm/bm/cellwhisperer_native.sbatch -- --dataset $R/datasets/bm-cellwhisperer/<cond> [--shard 0/2]
# After sharded runs:  $PY -m dnaharness.bm.models.cellwhisperer --merge --out_root <out_root>
set -euo pipefail
R=/orcd/data/lhtsai/001/mabdel03/6S978
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj
export HF_HOME=$R/hf_cache HF_HUB_OFFLINE=1 PYTHONPATH=$REPO/src DNAH_ROOT=$R TOKENIZERS_PARALLELISM=false
export CELLWHISPERER_CACHE=$R/bm/cellwhisperer/cache
PY=${PY:-$R/envs/bm-cw/bin/python}
cd $R/bm/cellwhisperer
nvidia-smi --query-gpu=name,memory.total --format=csv || true
if [ "$1" == "--" ]; then shift; $PY -m dnaharness.bm.models.cellwhisperer "$@"; exit 0; fi
while IFS= read -r line; do
  [ -z "$line" ] && continue; [[ "$line" == \#* ]] && continue
  echo "=== $(date) $line"
  eval "$PY -m dnaharness.bm.models.cellwhisperer $line"
done < "$1"
