#!/bin/bash
#SBATCH -J pe-predict
#SBATCH -p ou_bcs_normal
#SBATCH --gres=gpu:h100:1
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 24:00:00
#SBATCH -o /orcd/compute/bcs/001/mabdel03/perturb-eval/logs/pe-predict-%j.out
#
# Predict phase for one chat system (plan: predict-then-package, DR-003). Serves the LOCKED snapshot with vLLM on a
# leased loopback port, verifies served == declared (exit 3 = hard stop), then ledgers every planned request
# through the front-end core and runs the 2% live audit on the GPU.
#   sbatch [-p PART --gres=gpu:TYPE:1] slurm/pe_predict.sbatch SYSTEM RUN_ID -- <run predict selection args>
#   e.g. ... pe_predict.sbatch qwen3_8b_think pilot-v1 -- --family P01 --partition dev --limit 50
#   PE_SUBCMD=profile-generate ... pe_predict.sbatch cellgemma_e4b RUN -- --plan PLAN --draw 0 --draw 1
#   (CellGemma serves the verified k_norm overlay, models/cellgemma_overlay.py; other systems the locked snapshot)
set -euo pipefail
SYSTEM="$1"; RUN_ID="$2"; shift 2
[ "${1:-}" = "--" ] && shift
PE=/orcd/compute/bcs/001/mabdel03/perturb-eval
VENV="$PE/envs/pe-vllm"; OENV="$PE/envs/pe-orch"
# DR-016: the CellGemma k_norm overlay is served by pe-cellgemma-vllm (vLLM 0.21 + transformers 5.9.0); transformers
# 5.23 (pe-vllm) refuses its per-layer head_dim config. Every other system uses pe-vllm.
case "$SYSTEM" in cellgemma_e4b|gemma4_e4b_it) VENV="$PE/envs/pe-cellgemma-vllm" ;; esac  # Gemma-4 configs
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj/Perturb-Eval
JOB="${SLURM_JOB_ID:-local}"
unset APPTAINER_BINDPATH APPTAINER_BIND SINGULARITY_BINDPATH SINGULARITY_BIND
export HF_HOME="$PE/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 \
       XDG_CACHE_HOME="$PE/cache" VLLM_CACHE_ROOT="$PE/cache/vllm" TOKENIZERS_PARALLELISM=false \
       VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0   # declared in configs/models/serving.yaml vllm_defaults.env
export TMPDIR="/tmp/pe-predict-$JOB"; mkdir -p "$TMPDIR"   # node-local
cd "$REPO"
echo "[pe-predict] $SYSTEM run=$RUN_ID job=$JOB node=$(hostname) $(date -u +%FT%TZ)"
if nvidia-smi -L | grep -q MIG; then echo "[pe-predict] MIG slice refused"; exit 2; fi
GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "[pe-predict] gpu: $GPU"

# ---- declared serving parameters (exit 3 if the snapshot/overlay differs from its lock)
read -r SNAP MAXLEN UTIL DTYPE GENCFG CTF < <("$OENV/bin/python" - "$SYSTEM" <<'EOF'
import sys
from perturb_eval.models.manifest import ManifestError, serve_spec, serving
try:
    ss = serve_spec(sys.argv[1])
except ManifestError as e:
    print(f"HARD STOP served path differs from its lock: {e}", file=sys.stderr)
    sys.exit(3)
srv = serving(); d = srv["vllm_defaults"]
chat = (srv.get("chat_systems") or {}).get(sys.argv[1])
# chat message content is rendered as plain strings unless the block declares otherwise (INCIDENT 2026-12-07
# gemma4 content format: vLLM auto-detects "openai" for Gemma-4, whose template then adds a space to the system turn)
ctf = (chat or {}).get("chat_template_content_format", "string") if chat is not None else "-"
print(ss["path"], ss["max_model_len"], d["gpu_memory_utilization"], d["dtype"], d["generation_config"], ctf)
EOF
) || { echo "[pe-predict] HARD STOP: snapshot/lock check failed"; exit 3; }
echo "[pe-predict] serving $SNAP (max_model_len $MAXLEN, chat content format $CTF)"
CTF_ARGS=(); [ "$CTF" != "-" ] && CTF_ARGS=(--chat-template-content-format "$CTF")

# ---- lease a loopback port (shared lease dir with the Harbor guard; held until this shell exits)
LEASE_DIR="${DNAH_PORT_LEASE_DIR:-/tmp/dnah-harbor-ports-$(id -u)}"
mkdir -p -m 700 "$LEASE_DIR"
PORT=""
for p in $(shuf -i 20000-20999 -n 64); do
  exec {LFD}>"$LEASE_DIR/$p.lock"
  if flock -n "$LFD" && ! ss -ltn 2>/dev/null | awk '{print $4}' | grep -q ":$p\$"; then PORT=$p; break; fi
  exec {LFD}>&-
done
[ -n "$PORT" ] || { echo "[pe-predict] no leasable port"; exit 2; }

RUN="$PE/runs/$RUN_ID"; mkdir -p "$RUN/logs" "$RUN/secrets"; chmod 700 "$RUN/secrets"
KEY="$RUN/secrets/vllm-$JOB.key"
( umask 077; head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n' > "$KEY" )
VLOG="$RUN/logs/vllm-$SYSTEM-$JOB.log"

cleanup() {
  if [ -n "${VPID:-}" ]; then kill -TERM -- -"$VPID" 2>/dev/null || kill -TERM "$VPID" 2>/dev/null || true; sleep 5
    kill -KILL -- -"$VPID" 2>/dev/null || true; fi
  rm -f "$KEY"; rm -rf "$TMPDIR"
}
trap cleanup EXIT
trap 'exit 143' TERM INT

VLLM_API_KEY="$(cat "$KEY")" setsid "$VENV/bin/vllm" serve "$SNAP" --served-model-name "$SYSTEM" \
  --host 127.0.0.1 --port "$PORT" --dtype "$DTYPE" --max-model-len "$MAXLEN" --gpu-memory-utilization "$UTIL" \
  --enable-prefix-caching --seed 0 --generation-config "$GENCFG" "${CTF_ARGS[@]}" > "$VLOG" 2>&1 &
VPID=$!
echo "[pe-predict] vllm pid $VPID port $PORT log $VLOG"
for i in $(seq 1 180); do
  if ! kill -0 "$VPID" 2>/dev/null; then echo "[pe-predict] vLLM exited during startup"; tail -40 "$VLOG"; exit 5; fi
  if curl -s -f --noproxy '*' -H "Authorization: Bearer $(cat "$KEY")" "http://127.0.0.1:$PORT/v1/models" >/dev/null; then
    echo "[pe-predict] vLLM healthy after $((i*5)) s"; break; fi
  [ "$i" = 180 ] && { echo "[pe-predict] vLLM not healthy after 900 s"; tail -40 "$VLOG"; exit 5; }
  sleep 5
done
"$VENV/bin/python" -c "import vllm, torch, transformers; print('[pe-predict] vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)"

set +e
"$OENV/bin/perturb-eval" run "${PE_SUBCMD:-predict}" --root "$PE" --system "$SYSTEM" --run-id "$RUN_ID" \
  --base-url "http://127.0.0.1:$PORT" --api-key-file "$KEY" --served-model "$SYSTEM" --writer "$JOB" \
  --hardware "$GPU" "$@"
rc=$?
set -e
echo "[pe-predict] exit $rc $(date -u +%FT%TZ)"
exit $rc
