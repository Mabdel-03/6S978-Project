#!/bin/bash
#SBATCH --job-name=bm-medea-cpu
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/%x-%j.out
# Usage: sbatch slurm/bm/medea_cpu.sbatch <python -m args...>   (runs in envs/bm-medea unless PY is set)
set -euo pipefail
R=/orcd/data/lhtsai/001/mabdel03/6S978
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj
export PYTHONPATH=$REPO/src DNAH_ROOT=$R OMP_NUM_THREADS=8
PY=${PY:-$R/envs/bm-medea/bin/python}
cd $REPO
$PY "$@"
