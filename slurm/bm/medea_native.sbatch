#!/bin/bash
#SBATCH --job-name=bm-medea-native
#SBATCH --partition=ou_bcs_normal
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/%x-%j.out
# Usage: sbatch [--job-name bm-medea-X] slurm/bm/medea_native.sbatch <cmd file>
#   each line: args for bioposttrain_rna, or a line starting with '-m <module> ...' run as python -m
#    or: sbatch slurm/bm/medea_native.sbatch -- <args for bioposttrain_rna>
set -euo pipefail
R=/orcd/data/lhtsai/001/mabdel03/6S978
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj
export HF_HOME=$R/hf_cache HF_HUB_OFFLINE=1 PYTHONPATH=$REPO/src DNAH_ROOT=$R TOKENIZERS_PARALLELISM=false
PY=${PY:-$R/envs/serve/bin/python}
cd $REPO
nvidia-smi --query-gpu=name,memory.total --format=csv
if [ "$1" == "--" ]; then shift; $PY -m dnaharness.bm.models.bioposttrain_rna "$@"; exit 0; fi
while IFS= read -r line; do
  [ -z "$line" ] && continue; [[ "$line" == \#* ]] && continue
  echo "=== $(date) $line"
  if [[ "$line" == -m* ]]; then eval "$PY $line" < /dev/null || echo "=== FAILED: $line"; else eval "$PY -m dnaharness.bm.models.bioposttrain_rna $line" < /dev/null || echo "=== FAILED: $line"; fi
done < "$1"
