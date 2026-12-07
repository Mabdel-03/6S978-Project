#!/bin/bash
#SBATCH --job-name=rlm-arm-local
#SBATCH --partition=pi_mghassem
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --exclude=node3311,node1625
#SBATCH --output=logs/slurm-%x-%j.out
# RLM arm (src/dnaharness/bench/rlm_arm.py, appendix F9) with a local model: a vLLM OpenAI server (serve env,
# thinking on, reasoning parser so `content` excludes <think>), then both arms in parallel against it.
#   sbatch slurm/rlm_arm_local.sbatch Qwen/Qwen3-8B        (LIMIT=5 for a smoke test, N=2 for two samples)
set -euo pipefail
M="$1"
ROOT="${DNAH_ROOT:-/orcd/pool/005/hmor/6S978}"
export HF_HOME="$ROOT/hf_cache" VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0 PYTHONPATH="$PWD/src"
export TMPDIR="$(mktemp -d /tmp/${USER}_rlmarm_XXXXXX)"; trap 'kill $VP 2>/dev/null || true; rm -rf "$TMPDIR"' EXIT
R="${RUN:-$HOME/orcd/scratch/6S978/bench/v1_rlm}"
LEN="${MAX_MODEL_LEN:-40960}"
PORT=$((18000 + SLURM_JOB_ID % 1000))
mkdir -p "$R/preds"
"$ROOT/envs/serve/bin/vllm" serve "$M" --port "$PORT" --host 127.0.0.1 --max-model-len "$LEN" --seed 0 \
    --gpu-memory-utilization 0.9 --reasoning-parser qwen3 > "$R/preds/vllm_${M##*/}.log" 2>&1 &
VP=$!
for i in $(seq 1 120); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break; sleep 10; done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "vLLM did not come up"; exit 1; }
PIDS=""
for A in coding_repl rlm; do
  "$ROOT/envs/main/bin/python" -m dnaharness.bench.rlm_arm run --run "$R" --model "$M" --arm "$A" \
      --base-url "http://127.0.0.1:$PORT/v1" --max-tokens "${MAXTOK:-16384}" --max-model-len "$LEN" \
      --workers "${WORKERS:-24}" --concurrency 64 --n "${N:-1}" ${LIMIT:+--limit $LIMIT} \
      > "$R/preds/${M##*/}__$A.log" 2>&1 &
  PIDS="$PIDS $!"
done
wait $PIDS
