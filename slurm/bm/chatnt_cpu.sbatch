#!/bin/bash
#SBATCH --job-name=bm-chatnt-cpu
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=/orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/%x-%j.out
#
# CPU steps of bm-chatnt, run in R/envs/bm-chatnt:
#   sbatch -J bm-chatnt-manifest slurm/bm/chatnt_cpu.sbatch -m dnaharness.bm.families.chatnt.build manifest
#   sbatch -J bm-chatnt-harbor   slurm/bm/chatnt_cpu.sbatch -m dnaharness.bm.families.chatnt.build harbor
#   sbatch -J bm-chatnt-probe    slurm/bm/chatnt_cpu.sbatch -m dnaharness.bm.families.chatnt.analysis probes --tasks ...
set -euo pipefail
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj
R=/orcd/data/lhtsai/001/mabdel03/6S978
cd "$REPO"
export PYTHONPATH="$REPO/src" HF_HOME="$R/hf_cache" DNAH_ROOT="$R"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
echo "host $(hostname) start $(date)"; echo "args: $*"
"$R/envs/bm-chatnt/bin/python" "$@"
echo "end $(date)"
