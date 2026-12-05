#!/bin/bash
#SBATCH --job-name=bm-prot2text-score
#SBATCH --partition=ou_bcs_normal
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/%x-%j.out
# BERTScore scoring of bm-prot2text native-arm answers with BioMirage's own scorers (unmodified):
# export answers -> biomirage gen files; score_A.py; score_B.py (if conflicts exist); analyze.py (needs all
# 3 shuffle seeds; skipped with a warning otherwise); then families/prot2text/analysis.py.
set -uo pipefail
source /orcd/data/lhtsai/001/mabdel03/6S978/bm/prot2text/env.sh
P=$INPUT_USE_RESULTS_DIR/protein/prot2text_v2
cd /tmp && $PY -m dnaharness.bm.families.prot2text.export || exit 1
cd /orcd/data/manoli/001/mabdel03/6S978-Proj/third_party/bio-mirage
$PY $BM_DRIVER/score_A.py --gen-dir $P/runs/genA || exit 1
if [ -s $P/runs/genB/generations_shard00of01.jsonl ]; then $PY $BM_DRIVER/score_B.py --gen-dir $P/runs/genB; fi
$PY $BM_DRIVER/analyze.py || echo "analyze.py failed (expected if not all shuffle seeds are generated)"
cd /tmp && $PY -m dnaharness.bm.families.prot2text.analysis
echo ALLDONE
