#!/bin/bash
#SBATCH --job-name=bm-prot2text-smoke
#SBATCH --partition=ou_bcs_normal
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=/orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/%x-%j.out
# Throughput smoke test of the released Prot2Text-V2 driver (bio-mirage generate.py, unmodified) on the
# first 60 requests of requests_A.jsonl, then bio-mirage pairs.py (BioBERT BERTScore pair selection).
set -euo pipefail
source /orcd/data/lhtsai/001/mabdel03/6S978/bm/prot2text/env.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
P=$INPUT_USE_RESULTS_DIR/protein/prot2text_v2
cd /orcd/data/manoli/001/mabdel03/6S978-Proj/third_party/bio-mirage
$PY $BM_DRIVER/generate.py --requests $P/runs/requests_A.jsonl --out $P/runs/smoke_gen --shard 0 --nshards 1 --limit 60
if [ "${RUN_PAIRS:-1}" = 1 ]; then $PY $BM_DRIVER/pairs.py; fi
