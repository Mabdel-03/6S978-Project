#!/bin/bash
#SBATCH --job-name=rlm-trained-judge
#SBATCH --partition=pi_mghassem
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --exclude=node3311,node1625
#SBATCH --output=logs/slurm-%x-%j.out
# F11 judge on local vLLM (the OpenRouter key was near its limit): Qwen/Qwen3-32B, the model F8/F9's OpenRouter
# judge uses (qwen/qwen3-32b), TP 2, thinking off, T 0. Judges the trained-RLM run dir and the F9 Qwen3-8B shadow
# dir (so base and trained are judged by the same backend).
#   sbatch slurm/rlm_trained_judge.sbatch
set -euo pipefail
ROOT="${DNAH_ROOT:-/orcd/pool/005/hmor/6S978}"
export HF_HOME="$ROOT/hf_cache" VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0 PYTHONPATH="$PWD/src"
export TMPDIR="$(mktemp -d /tmp/${USER}_rlmtj_XXXXXX)"; trap 'kill $VP 2>/dev/null || true; rm -rf "$TMPDIR"' EXIT
R="${RUN:-$HOME/orcd/scratch/6S978/bench/v1_rlm_trained}"
PORT=$((18000 + SLURM_JOB_ID % 1000))
"$ROOT/envs/serve/bin/vllm" serve Qwen/Qwen3-32B --served-model-name qwen/qwen3-32b --port "$PORT" --host 127.0.0.1 \
    --tensor-parallel-size 2 --max-model-len 40960 --seed 0 --gpu-memory-utilization 0.9 > "$R/vllm_judge_${SLURM_JOB_ID}.log" 2>&1 &
VP=$!
for i in $(seq 1 120); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break; sleep 10; done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "vLLM did not come up"; exit 1; }
"$ROOT/envs/main/bin/python" -m dnaharness.bench.rlm_trained judge-local --run ${DIRS:-"$R/base_f9" "$R"} \
    --base-url "http://127.0.0.1:$PORT/v1" ${JUDGE_ARGS:-}
