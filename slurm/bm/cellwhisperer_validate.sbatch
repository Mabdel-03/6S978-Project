#!/bin/bash
#SBATCH --job-name=bm-cellwhisperer-validate
#SBATCH --partition=pi_manoli
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/%x-%j.out
# One-off validation of the CellWhisperer pipeline on ~200 immune1 (CTI) cells (throwaway dirs under
# R/bm/cellwhisperer/validate). Usage: sbatch slurm/bm/cellwhisperer_validate.sbatch [steps: prep embed tasks run check]
set -euo pipefail
R=/orcd/data/lhtsai/001/mabdel03/6S978
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj
V=$R/bm/cellwhisperer/validate
export HF_HOME=$R/hf_cache HF_HUB_OFFLINE=1 PYTHONPATH=$REPO/src DNAH_ROOT=$R TOKENIZERS_PARALLELISM=false
export CELLWHISPERER_CACHE=$R/bm/cellwhisperer/cache
PY=${PY:-$R/envs/bm-cw/bin/python}
cd $R/bm/cellwhisperer
# Optional: RACE=1 when the same job was submitted to several partitions under the same --job-name; the first
# one to start takes the lock and cancels the still-pending duplicates (own jobs, same name only).
if [ -n "${RACE:-}" ]; then
  if mkdir $V/.gpu_lock 2>/dev/null; then echo "$SLURM_JOB_ID" > $V/.gpu_lock/id
  elif [ "$(cat $V/.gpu_lock/id 2>/dev/null)" != "$SLURM_JOB_ID" ]; then echo "a duplicate already ran/runs; exiting"; exit 0; fi
  scancel -u "$USER" --name="$SLURM_JOB_NAME" --state=PENDING 2>/dev/null || true
fi
nvidia-smi --query-gpu=name,memory.total --format=csv || true
STEPS="${*:-prep embed tasks run check}"
for s in $STEPS; do
  echo "=== $(date) step $s"
  case $s in
    prep)  $PY -I $V/prep_val.py ;;
    embed) $PY -m dnaharness.bm.models.cellwhisperer_embed --h5ad $V/val.h5ad --rows $V/rows.txt --out $V/val_emb.npz --shuffle_seeds 0
           $PY -m dnaharness.bm.models.cellwhisperer_embed --h5ad $V/val_symbols.h5ad --rows $V/rows.txt --out $V/val_emb_symbols.npz --shuffle_seeds 0
           $PY -c "import numpy as np; a=np.load('$V/val_emb.npz'); b=np.load('$V/val_emb_symbols.npz'); c=(a['zcw_intact']*b['zcw_intact']).sum(1); print('symbol-path vs ensembl-path Z_CW cosine: mean %.5f min %.5f' % (c.mean(), c.min()))" ;;
    tasks) $PY -I $V/make_tasks.py ;;
    run)   for c in rep_intact rep_shuf gene_intact gene_only conf_AzBgenes; do
             $PY -m dnaharness.bm.models.cellwhisperer --dataset $V/tasks/$c --out_root $V/runs; done
           $PY -I $V/eval.py ;;
    bench) $PY -I $V/make_bench.py
           for c in rep34 gene34; do $PY -m dnaharness.bm.models.cellwhisperer --dataset $V/bench/$c --out_root $V/bench_runs; done
           $PY -m dnaharness.bm.models.cellwhisperer --dataset $V/bench/gene34 --out_root $V/bench_runs_kv --long_mode kv --limit 20
           $PY -m dnaharness.bm.models.cellwhisperer --check --dataset $V/bench/gene34 $V/bench/rep34 --limit 3
           nvidia-smi --query-gpu=memory.used --format=csv || true ;;
    check) $PY -m dnaharness.bm.models.cellwhisperer --check --dataset $V/tasks/rep_intact $V/tasks/gene_intact $V/tasks/gene_only --limit 5 ;;
  esac
done
