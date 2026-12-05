#!/bin/bash
#SBATCH --job-name=bm-prot2text-retrieval
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=/orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/%x-%j.out
# Retrieval baselines on BioBERT BERTScore (families/prot2text/retrieval.py); runs on GPU if one is allocated,
# else CPU (torch matmuls + BERTScore on CPU are feasible at this size).
set -euo pipefail
source /orcd/data/lhtsai/001/mabdel03/6S978/bm/prot2text/env.sh
export OMP_NUM_THREADS=32 MKL_NUM_THREADS=32
cd /tmp && $PY -m dnaharness.bm.families.prot2text.retrieval
echo ALLDONE
