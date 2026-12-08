#!/bin/bash
#SBATCH --job-name=rlm-trained
#SBATCH --partition=pi_mghassem
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --exclude=node3311,node1625
#SBATCH --output=logs/slurm-%x-%j.out
# Trained-RLM runs (src/dnaharness/bench/rlm_trained.py, appendix F11): one vLLM server (serve env), then every
# scaffold:arm in $RUNS in parallel against it. Same server settings as F9's rlm_arm_local.sbatch (40,960-token
# context, seed 0, 0.9 GPU memory); private TMPDIR; the sandbox is F9's.
#   RLM-Qwen3-8B (non-thinking, its own Qwen3-Coder chat template, no reasoning parser):
#     TAG=RLM-Qwen3-8B SAMPLING=qwen3_nonthinking RUNS="native:rlm native:coding_repl rlms:rlm rlms:coding_repl" \
#       sbatch slurm/rlm_trained_local.sbatch $HOME/orcd/scratch/6S978/models/rlm-qwen3-8b-v0.1
#   base Qwen3-8B in the paper scaffold (thinking on, as F9):
#     TAG=Qwen3-8B SAMPLING=qwen3_thinking REASONING=qwen3 RUNS="native:rlm native:coding_repl" \
#       sbatch slurm/rlm_trained_local.sbatch Qwen/Qwen3-8B
set -euo pipefail
M="$1"
ROOT="${DNAH_ROOT:-/orcd/pool/005/hmor/6S978}"
export HF_HOME="$ROOT/hf_cache" VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0 PYTHONPATH="$PWD/src"
export TMPDIR="$(mktemp -d /tmp/${USER}_rlmtr_XXXXXX)"; trap 'kill $VP 2>/dev/null || true; rm -rf "$TMPDIR"' EXIT
R="${RUN:-$HOME/orcd/scratch/6S978/bench/v1_rlm_trained}"
LEN="${MAX_MODEL_LEN:-40960}"
PORT=$((18000 + SLURM_JOB_ID % 1000))
EXTRA=()
[ -n "${REASONING:-}" ] && EXTRA+=(--reasoning-parser "$REASONING")
[ -f "$M/chat_template.jinja" ] && EXTRA+=(--chat-template "$M/chat_template.jinja")
mkdir -p "$R/preds"
"$ROOT/envs/serve/bin/vllm" serve "$M" --served-model-name "$TAG" --port "$PORT" --host 127.0.0.1 \
    --max-model-len "$LEN" --seed 0 --gpu-memory-utilization 0.9 "${EXTRA[@]}" > "$R/preds/vllm_${TAG}_${SLURM_JOB_ID}.log" 2>&1 &
VP=$!
for i in $(seq 1 120); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break; sleep 10; done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "vLLM did not come up"; exit 1; }
PIDS=""
for SA in $RUNS; do
  S="${SA%%:*}"; A="${SA##*:}"
  "$ROOT/envs/main/bin/python" -m dnaharness.bench.rlm_trained run --run "$R" --model "$TAG" --tag "$TAG@$S" \
      --scaffold "$S" --arm "$A" --sampling "$SAMPLING" --base-url "http://127.0.0.1:$PORT/v1" \
      --max-tokens "${MAXTOK:-16384}" --max-model-len "$LEN" --workers "${WORKERS:-12}" --concurrency 64 \
      --n "${N:-2}" ${LIMIT:+--limit $LIMIT} ${SAMPLES:+--samples $SAMPLES} ${SUFFIX:+--out-suffix $SUFFIX} ${SHARD:+--shard $SHARD} \
      >> "$R/preds/${TAG}@${S}__$A${SUFFIX:-}.log" 2>&1 &
  PIDS="$PIDS $!"
done
wait $PIDS
