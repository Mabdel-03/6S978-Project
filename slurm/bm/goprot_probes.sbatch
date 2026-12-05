#!/bin/bash
# bm-goprot probes (within-family + per-term GO probes). CPU by default; add --gres for a GPU.
#   sbatch --export=ALL,WHICH="family go" slurm/bm/goprot_probes.sbatch
#SBATCH -J bm-goprot-probes
#SBATCH -p mit_normal
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH -o /orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/goprot_probes_%j.out
set -euo pipefail
R=/orcd/data/lhtsai/001/mabdel03/6S978
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj
export PYTHONPATH=$REPO/src OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
cd $R/logs/bm
for w in ${WHICH:-family go}; do
  $R/envs/bm-brp/bin/python -u -m dnaharness.bm.families.goprot.probes $w ${ARGS:-}
done
