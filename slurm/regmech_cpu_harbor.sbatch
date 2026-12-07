#!/bin/bash
#SBATCH -J regmech-cpu
#SBATCH -p ou_bcs_normal,mit_normal
#SBATCH -c 16
#SBATCH --mem=48G
#SBATCH -t 4:00:00
#SBATCH -o /orcd/data/lhtsai/001/mabdel03/6S978/logs/regmech/cpu_%x_%j.out
#
# RegMech CPU smoke (M1): run rendered Harbor jobs WITHOUT vLLM -- oracle / nop / isolation probe, or (with
# REGMECH_MOCK_GATEWAY=1) RegMechDirectAgent against bm.regmech.mock_gateway (the real Gateway with a stub backend).
#   sbatch slurm/regmech_cpu_harbor.sbatch <rendered job dir> [...]
#   REGMECH_MOCK_GATEWAY=1 sbatch --export=ALL slurm/regmech_cpu_harbor.sbatch <job dir>
set -euo pipefail
R=/orcd/data/lhtsai/001/mabdel03/6S978
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj
MAIN="$R/envs/main/bin"
cd "$REPO"
[ $# -ge 1 ] || { echo "usage: sbatch $0 <rendered job dir> [...]"; exit 2; }
export DNAH_ROOT="$R" HF_HOME="$R/hf_cache" PYTHONPATH="$REPO/src"
export TMPDIR="/tmp/regmech-${SLURM_JOB_ID:-$$}"; mkdir -p "$TMPDIR"
export DNAH_RESUME_FILTER=""          # never let Harbor delete+rerun a finished trial (spec: archive-then-resume)
module load apptainer
# CRITICAL: the apptainer module exports APPTAINER_BINDPATH=/orcd,/nfs (would expose lab storage to sandboxes)
unset APPTAINER_BINDPATH APPTAINER_BIND SINGULARITY_BINDPATH SINGULARITY_BIND
HOOK="$REPO/slurm/pyhooks"
harbor_() { PYTHONPATH="$HOOK:$REPO/src" "$MAIN/harbor" "$@"; }
"$MAIN/python" -m dnaharness.harbor_ext.sandbox_reaper || true
# port block distinct from serve_and_run's slots 0-9 (offsets 0-900)
export DNAH_PORT_OFFSET=$(( (10 + ${SLURM_JOB_ID:-$$} % 40) * 100 ))
GW_PORT=$("$MAIN/python" -c "from dnaharness import config;print(config.paths()['gateway_port'])")
export DNAH_GATEWAY_URL="http://127.0.0.1:$GW_PORT"
MOCK_PID=""
cleanup() {
  [ -n "$MOCK_PID" ] && kill "$MOCK_PID" 2>/dev/null || true
  "$MAIN/python" -m dnaharness.harbor_ext.sandbox_reaper >/dev/null 2>&1 || true
  rm -rf "$TMPDIR"
}
trap cleanup EXIT
trap 'exit 143' TERM INT
if [ "${REGMECH_MOCK_GATEWAY:-0}" = "1" ]; then
  META=$("$MAIN/python" -c "import json;print(' '.join(json.load(open('$1/serve.json'))['meta_dirs']))")
  GWLOG="$R/logs/regmech/mock_gateway-${SLURM_JOB_ID:-local}"
  mkdir -p "$GWLOG"
  "$MAIN/python" -m dnaharness.bm.regmech.mock_gateway --meta-dirs $META --log-dir "$GWLOG" --port "$GW_PORT" \
      > "$GWLOG/gateway.log" 2>&1 &
  MOCK_PID=$!
  for i in $(seq 1 60); do curl -sf "$DNAH_GATEWAY_URL/health" >/dev/null && break; sleep 2; done
  curl -sf "$DNAH_GATEWAY_URL/health" || { echo "mock gateway failed"; tail -50 "$GWLOG/gateway.log"; exit 1; }
  echo
  echo "[mock] gateway on $DNAH_GATEWAY_URL (log $GWLOG)"
fi
run_one() {
  local JOB="$1" NAME
  NAME=$(basename "$JOB")
  if [ -f "$JOB/lock.json" ]; then
    echo "[run] resuming $NAME (no filter: finished trials are kept)"
    harbor_ jobs resume -p "$JOB" || echo "[run] harbor exited non-zero for $NAME"
  else
    echo "[run] harbor job $NAME"
    harbor_ run -c "$JOB/harbor_config.yaml" || echo "[run] harbor exited non-zero for $NAME"
  fi
  [ -n "$MOCK_PID" ] && cp -r "$GWLOG" "$JOB/gateway_logs" 2>/dev/null || true
}
# REGMECH_PARALLEL_JOBS=1: run the given job dirs concurrently (several harbor processes on one node -- also the
# cross-process stress test of the singularity port guard); default: one after another.
if [ "${REGMECH_PARALLEL_JOBS:-0}" = "1" ]; then
  PIDS=()
  for JOB in "$@"; do run_one "$JOB" > "$R/logs/regmech/cpu_${SLURM_JOB_ID:-local}_$(basename "$JOB").log" 2>&1 & PIDS+=($!); done
  for p in "${PIDS[@]}"; do wait "$p" || true; done
  for JOB in "$@"; do echo "== $(basename "$JOB")"; grep -E "^\[run\]|singularity guard|Error|error" \
      "$R/logs/regmech/cpu_${SLURM_JOB_ID:-local}_$(basename "$JOB").log" | tail -8; done
else
  for JOB in "$@"; do run_one "$JOB"; done
fi
echo "[done]"
