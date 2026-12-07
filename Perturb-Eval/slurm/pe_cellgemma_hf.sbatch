#!/bin/bash
#SBATCH -J pe-cg-hf
#SBATCH -p ou_bcs_normal
#SBATCH --gres=gpu:h100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH --requeue
#SBATCH --signal=B:TERM@120
#SBATCH -o /orcd/compute/bcs/001/mabdel03/perturb-eval/logs/pe-cg-hf-%j.out
#
# CellGemma HF reference (G5): (1) the model card's Getting Started example verbatim, card-vs-adapter decoder
# reconstruction; (2) HF generations of a parity plan's exact prompts (--draws each) for the HF-vs-vLLM
# distributional parity check (DR-004). Loads the LOCKED snapshot offline. Resume-safe: card receipt skipped when
# present; prompts mode appends and skips finished (id, draw) rows.
#   sbatch slurm/pe_cellgemma_hf.sbatch RUN_ID [DRAWS] [BATCH]
set -euo pipefail
RUN_ID="$1"; DRAWS="${2:-2}"; BATCH="${3:-8}"
PE=/orcd/compute/bcs/001/mabdel03/perturb-eval
VENV="$PE/envs/pe-vllm"; OENV="$PE/envs/pe-orch"
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj/Perturb-Eval
JOB="${SLURM_JOB_ID:-local}"
unset APPTAINER_BINDPATH APPTAINER_BIND SINGULARITY_BINDPATH SINGULARITY_BIND
export HF_HOME="$PE/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XDG_CACHE_HOME="$PE/cache" \
       TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
export TMPDIR="/tmp/pe-cg-hf-$JOB"; mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
trap 'exit 143' TERM INT
cd "$REPO"
echo "[pe-cg-hf] run=$RUN_ID job=$JOB node=$(hostname) $(date -u +%FT%TZ)"
if nvidia-smi -L | grep -q MIG; then echo "[pe-cg-hf] MIG slice refused"; exit 2; fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
SNAP="$("$OENV/bin/python" - <<'EOF'
import sys
from perturb_eval.models.manifest import load_lock, verify_snapshot
lock = load_lock("cellgemma_e4b")
p = verify_snapshot(lock)
if p:
    print("HARD STOP snapshot differs from lock: " + "; ".join(p[:5]), file=sys.stderr)
    sys.exit(3)
print(lock["snapshot"])
EOF
)" || { echo "[pe-cg-hf] HARD STOP: snapshot/lock check failed"; exit 3; }
"$VENV/bin/python" -c "import torch, transformers; print('[pe-cg-hf] torch', torch.__version__, 'transformers', transformers.__version__)"
OUT="$PE/runs/$RUN_ID/cellgemma/hf"; mkdir -p "$OUT"
if [ ! -s "$OUT/card.json" ]; then
  "$VENV/bin/python" -m perturb_eval.engines.cellgemma_hf card --snapshot "$SNAP" --out "$OUT/card.json" --seed 0
fi
PROMPTS="$PE/runs/$RUN_ID/cellgemma/plans/parity.prompts.jsonl"
if [ -s "$PROMPTS" ]; then
  "$VENV/bin/python" -m perturb_eval.engines.cellgemma_hf prompts --snapshot "$SNAP" --inp "$PROMPTS" \
    --out "$OUT/parity.hf.jsonl" --draws "$DRAWS" --batch "$BATCH" --seed 0
fi
echo "[pe-cg-hf] done $(date -u +%FT%TZ)"
