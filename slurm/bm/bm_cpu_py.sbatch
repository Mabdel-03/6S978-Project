#!/bin/bash
# Any bm analysis module on a CPU node, in R/envs/bm-brp (sklearn, Biopython).
#   sbatch --export=ALL,MOD=dnaharness.bm.families.rulecomp.probes,ARGS="all" slurm/bm/bm_cpu_py.sbatch
#SBATCH -J bm-cpu
#SBATCH -p mit_normal
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 6:00:00
#SBATCH -o /orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/cpu_%x_%j.out
set -euo pipefail
R=/orcd/data/lhtsai/001/mabdel03/6S978
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj
export PYTHONPATH=$REPO/src DNAH_ROOT=$R OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
cd $REPO
$R/envs/bm-brp/bin/python -u -m "$MOD" $ARGS
