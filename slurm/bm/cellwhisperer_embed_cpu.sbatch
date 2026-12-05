#!/bin/bash
#SBATCH --job-name=bm-cellwhisperer-embcpu
#SBATCH --partition=mit_normal,mit_preemptable
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=/orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/%x-%j.out
# CellWhisperer Z_CW / Geneformer embeddings on CPU (fp32; identical to the GPU path to 4e-7 on the validation cells).
#   sbatch slurm/bm/cellwhisperer_embed_cpu.sbatch <args for dnaharness.bm.models.cellwhisperer_embed>
set -euo pipefail
R=/orcd/data/lhtsai/001/mabdel03/6S978
export HF_HOME=$R/hf_cache HF_HUB_OFFLINE=1 PYTHONPATH=/orcd/data/manoli/001/mabdel03/6S978-Proj/src DNAH_ROOT=$R TOKENIZERS_PARALLELISM=false
export CELLWHISPERER_CACHE=$R/bm/cellwhisperer/cache OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
cd $R/bm/cellwhisperer
echo "[$(date)] host=$(hostname) args: $*"
$R/envs/bm-cw/bin/python -m dnaharness.bm.models.cellwhisperer_embed "$@"
echo "[$(date)] done"
