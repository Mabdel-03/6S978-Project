#!/bin/bash
#SBATCH --job-name=bm-cellwhisperer-embed
#SBATCH --partition=pi_manoli
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=/orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/%x-%j.out
# CellWhisperer Z_CW (+ Geneformer pooled) embeddings, intact and count-shuffled.
#   sbatch slurm/bm/cellwhisperer_embed.sbatch <cmd file>     (each line: args for cellwhisperer_embed)
#   sbatch slurm/bm/cellwhisperer_embed.sbatch -- --h5ad X.h5ad --rows rows.txt --out out.npz [--shuffle_seeds 0 1 2]
set -euo pipefail
R=/orcd/data/lhtsai/001/mabdel03/6S978
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj
export HF_HOME=$R/hf_cache HF_HUB_OFFLINE=1 PYTHONPATH=$REPO/src DNAH_ROOT=$R TOKENIZERS_PARALLELISM=false
export CELLWHISPERER_CACHE=$R/bm/cellwhisperer/cache
PY=${PY:-$R/envs/bm-cw/bin/python}
cd $R/bm/cellwhisperer     # neutral cwd: the cellwhisperer package reads ./config.yaml if one exists
nvidia-smi --query-gpu=name,memory.total --format=csv || true
if [ "$1" == "--" ]; then shift; $PY -m dnaharness.bm.models.cellwhisperer_embed "$@"; exit 0; fi
while IFS= read -r line; do
  [ -z "$line" ] && continue; [[ "$line" == \#* ]] && continue
  echo "=== $(date) $line"
  eval "$PY -m dnaharness.bm.models.cellwhisperer_embed $line"
done < "$1"
