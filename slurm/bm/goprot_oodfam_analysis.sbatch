#!/bin/bash
# bm-goprot OOD-family scoring and probes. The probes fit ~200 multilabel logistic regressions, so give
# this a GPU; score/refs/homology are CPU-only but cheap.
#   sbatch -p pi_manoli --gres=gpu:a100:1 --export=ALL,WHICH="score refs probes homology report" \
#          slurm/bm/goprot_oodfam_analysis.sbatch
#SBATCH -J bm-goprot-oodan
#SBATCH -p mit_normal
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 8:00:00
#SBATCH -o /orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/goprot_oodfam_analysis_%j.out
set -euo pipefail
R=/orcd/data/lhtsai/001/mabdel03/6S978
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj
export PYTHONPATH=$REPO/src HF_HOME=$R/hf_cache HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
MODEL=${MODEL:-bioreason-pro-rl}
cd $R/logs/bm
for w in ${WHICH:-score refs probes homology report}; do
  echo "=== $w ==="
  case $w in
    score)  $R/envs/bm-brp/bin/python -u -m dnaharness.bm.families.goprot.oodfam_analysis score --model $MODEL ;;
    report) $R/envs/bm-brp/bin/python -u -m dnaharness.bm.families.goprot.oodfam_analysis report --model $MODEL ;;
    probes) $R/envs/bm-brp/bin/python -u -m dnaharness.bm.families.goprot.oodfam_analysis probes --models $MODEL ${PROBE_ARGS:-} ;;
    *)      $R/envs/bm-brp/bin/python -u -m dnaharness.bm.families.goprot.oodfam_analysis $w ;;
  esac
done
