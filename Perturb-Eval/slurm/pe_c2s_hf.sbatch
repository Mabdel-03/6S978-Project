#!/bin/bash
#SBATCH -J pe-c2s-hf
#SBATCH -p ou_bcs_normal
#SBATCH --gres=gpu:h100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH --requeue
#SBATCH -o /orcd/compute/bcs/001/mabdel03/perturb-eval/logs/pe-c2s-hf-%j.out
#
# C2S HF reference (G5): the model card's cell-type example (greedy, 20 new tokens) on fixed real control cells, and
# greedy HF generations of the adapter's exact tutorial-10 prompts at batch 1 (HF-vs-vLLM parity, DR-006).
#   sbatch slurm/pe_c2s_hf.sbatch SYSTEM RUN_ID      (inputs under $PE/runs/RUN_ID/{inputs,SYSTEM/hf})
set -euo pipefail
SYSTEM="$1"; RUN_ID="$2"
PE=/orcd/compute/bcs/001/mabdel03/perturb-eval
VENV="$PE/envs/pe-vllm"; OENV="$PE/envs/pe-orch"
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj/Perturb-Eval
JOB="${SLURM_JOB_ID:-local}"
unset APPTAINER_BINDPATH APPTAINER_BIND SINGULARITY_BINDPATH SINGULARITY_BIND
export HF_HOME="$PE/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XDG_CACHE_HOME="$PE/cache" \
       TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
export TMPDIR="/tmp/pe-c2s-hf-$JOB"; mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
trap 'exit 143' TERM INT
cd "$REPO"
echo "[pe-c2s-hf] $SYSTEM run=$RUN_ID job=$JOB node=$(hostname) $(date -u +%FT%TZ)"
if nvidia-smi -L | grep -q MIG; then echo "[pe-c2s-hf] MIG slice refused"; exit 2; fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
SNAP="$("$OENV/bin/python" - "$SYSTEM" <<'EOF'
import sys
from perturb_eval.models.manifest import load_lock, verify_snapshot
lock = load_lock(sys.argv[1])
p = verify_snapshot(lock)
if p:
    print("HARD STOP snapshot differs from lock: " + "; ".join(p[:5]), file=sys.stderr)
    sys.exit(3)
print(lock["snapshot"])
EOF
)" || { echo "[pe-c2s-hf] HARD STOP: snapshot/lock check failed"; exit 3; }
D="$PE/runs/$RUN_ID/$SYSTEM/hf"; mkdir -p "$D"
if [ ! -s "$D/celltype.hf.jsonl" ]; then
  "$VENV/bin/python" -m perturb_eval.engines.c2s_hf celltype --snapshot "$SNAP" \
    --inp "$PE/runs/$RUN_ID/inputs/celltype.jsonl" --out "$D/celltype.hf.jsonl"
fi
"$VENV/bin/python" -m perturb_eval.engines.c2s_hf prompts --snapshot "$SNAP" --inp "$D/parity.prompts.jsonl" \
  --out "$D/parity.hf.jsonl" --max-model-len 8192
echo "[pe-c2s-hf] done $(date -u +%FT%TZ)"
