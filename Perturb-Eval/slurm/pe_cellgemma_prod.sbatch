#!/bin/bash
#SBATCH -J pe-cg-prod
#SBATCH -p ou_bcs_normal,ou_bcs_low,mit_preemptable
#SBATCH --gres=gpu:h100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH --requeue
#SBATCH --signal=B:TERM@120
#SBATCH -o /orcd/compute/bcs/001/mabdel03/perturb-eval/logs/pe-cg-prod-%j.out
#
# CellGemma PRODUCTION generation on the HF reference engine (DR-004: HF<->vLLM parity failed). Reads the needed-profile
# plan written by `perturb-eval run cellgemma-hf-plan --run-id RUN --tag TAG ...` and fills the run's content-addressed
# profile cache ($PE/runs/RUN/cellgemma/{profiles,audit}/). Resume-safe and requeue-safe: finished records are skipped
# and never overwritten, so preemption loses at most the batch in flight. Shards split the batch list round-robin.
#   sbatch slurm/pe_cellgemma_prod.sbatch RUN_ID TAG [BATCH=8] [SHARD=0] [N_SHARDS=1]
# Then (CPU, no server): perturb-eval run predict --system cellgemma_e4b --run-id RUN_ID <same selection args>
set -euo pipefail
RUN_ID="$1"; TAG="$2"; BATCH="${3:-8}"; SHARD="${4:-0}"; NSH="${5:-1}"
PE=/orcd/compute/bcs/001/mabdel03/perturb-eval
VENV="$PE/envs/pe-vllm"; OENV="$PE/envs/pe-orch"
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj/Perturb-Eval
JOB="${SLURM_JOB_ID:-local}"
unset APPTAINER_BINDPATH APPTAINER_BIND SINGULARITY_BINDPATH SINGULARITY_BIND
export HF_HOME="$PE/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XDG_CACHE_HOME="$PE/cache" \
       TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
export TMPDIR="/tmp/pe-cg-prod-$JOB"; mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
trap 'exit 143' TERM INT
cd "$REPO"
echo "[pe-cg-prod] run=$RUN_ID tag=$TAG shard=$SHARD/$NSH batch=$BATCH job=$JOB node=$(hostname) $(date -u +%FT%TZ)"
if nvidia-smi -L | grep -q MIG; then echo "[pe-cg-prod] MIG slice refused"; exit 2; fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
PLAN="$PE/runs/$RUN_ID/cellgemma/plans/hf_needed.$TAG.jsonl"
[ -s "$PLAN" ] || { echo "[pe-cg-prod] no plan $PLAN (run cellgemma-hf-plan first)"; exit 2; }
SNAP="$("$OENV/bin/python" - <<'EOF'
import sys
from perturb_eval.models.cellgemma_plan import generation_engine
from perturb_eval.models.manifest import load_lock, verify_snapshot
if generation_engine() != "hf_batch":
    print("configs/models/cellgemma.yaml generation_engine is not hf_batch", file=sys.stderr)
    sys.exit(2)
lock = load_lock("cellgemma_e4b")
p = verify_snapshot(lock)
if p:
    print("HARD STOP snapshot differs from lock: " + "; ".join(p[:5]), file=sys.stderr)
    sys.exit(3)
print(lock["snapshot"])
EOF
)" || { echo "[pe-cg-prod] HARD STOP: snapshot/lock/engine check failed"; exit 3; }
"$VENV/bin/python" -c "import torch, transformers; print('[pe-cg-prod] torch', torch.__version__, 'transformers', transformers.__version__)"
"$VENV/bin/python" -m perturb_eval.engines.cellgemma_hf generate --snapshot "$SNAP" --inp "$PLAN" \
  --out "$PE/runs/$RUN_ID/cellgemma" --batch "$BATCH" --shard "$SHARD" --n-shards "$NSH"
echo "[pe-cg-prod] done $(date -u +%FT%TZ)"
