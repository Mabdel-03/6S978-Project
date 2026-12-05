#!/bin/bash
#SBATCH --job-name=bm-c2s-cpu
#SBATCH --partition=mit_normal
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=/orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/%x-%j.out
# Generic CPU job for the c2s / cellwhisperer families: runs the command given after the script name.
set -euo pipefail
export R=/orcd/data/lhtsai/001/mabdel03/6S978
export HF_HOME=$R/hf_cache
export PYTHONPATH=/orcd/data/manoli/001/mabdel03/6S978-Proj/src
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
cd /orcd/data/manoli/001/mabdel03/6S978-Proj
echo "[$(date)] host=$(hostname) cmd: $*"
eval "$@"
echo "[$(date)] exit=$?"
