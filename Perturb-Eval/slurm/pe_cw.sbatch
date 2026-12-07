#!/bin/bash
#SBATCH -J pe-cw
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:h200:1
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH -o /orcd/compute/bcs/001/mabdel03/perturb-eval/logs/pe-cw-%j.out
#
# CellWhisperer predict phase (spec §11.5; systems cellwhisperer_v1*). Verifies the locked snapshot, starts the py3.10
# worker (engines/cw_worker.py, env pe-cw) on a leased loopback port with a bearer key, waits for /health, then runs
# `perturb-eval run predict` once per listed system against that one worker (same weights); `run predict` compares
# the worker identity with the lock and serving.yaml cw_worker (exit 3 = hard stop) before ledgering anything.
#   sbatch slurm/pe_cw.sbatch SYSTEMS RUN_ID -- <run predict selection args>
#     SYSTEMS: comma-separated, e.g. cellwhisperer_v1 or cellwhisperer_v1,cellwhisperer_v1_noz,cellwhisperer_v1_loglik
#   e.g. sbatch slurm/pe_cw.sbatch cellwhisperer_v1 smoke-cw-20261207 -- --family P01 --partition dev --limit 20
#   MODE=parity sbatch slurm/pe_cw.sbatch cellwhisperer_v1 g5-cw-parity
#     (official-output parity, engines/cw_parity.py, in-process; tolerances from configs/models/parity.yaml)
#   MODE=parity+predict PARITY_RUN=g5-cw-parity ...  parity first (receipt under runs/$PARITY_RUN); predict only if it
#     passes (one allocation) unless PARITY_GATE=0 (verdict reported, predict runs anyway; say so in the report).
#   MODE=parity-extended[+predict]  pooled closed-choice parity over every intact pseudobulk of the diseases declared in
#     parity.yaml cellwhisperer_v1_extended (runs/$PARITY_RUN/extended/{<disease>/,pooled.json}).
#   PE_CW_EXTRA="<args>" adds one more `run predict` of EVERY listed system with those args (writer $JOB-extra).
set -euo pipefail
SYSTEMS="$1"; RUN_ID="$2"; shift 2
[ "${1:-}" = "--" ] && shift
PE=/orcd/compute/bcs/001/mabdel03/perturb-eval
CENV="$PE/envs/pe-cw"; OENV="$PE/envs/pe-orch"
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj/Perturb-Eval
JOB="${SLURM_JOB_ID:-local}"
unset APPTAINER_BINDPATH APPTAINER_BIND SINGULARITY_BINDPATH SINGULARITY_BIND
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 WANDB_MODE=disabled \
       WANDB_DISABLED=true TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1 XDG_CACHE_HOME="$PE/cache"
export TMPDIR="/tmp/pe-cw-$JOB"; mkdir -p "$TMPDIR"   # node-local
CW_PYTHONPATH="$REPO/src:$PE/src-mirror/Geneformer-1720385:$PE/src-mirror/UCE-436f999"
cd "$REPO"
echo "[pe-cw] $SYSTEMS run=$RUN_ID job=$JOB node=$(hostname) $(date -u +%FT%TZ)"
if nvidia-smi -L | grep -q MIG; then echo "[pe-cw] MIG slice refused"; exit 2; fi
GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
case "$GPU" in *B200*) echo "[pe-cw] B200 refused"; exit 2;; esac
echo "[pe-cw] gpu: $GPU"
FIRST="${SYSTEMS%%,*}"

# ---- declared serving parameters (exit 3 if the snapshot differs from its lock)
read -r SNAP CAP MAXB WAIT SBUD SMB < <("$OENV/bin/python" - "$FIRST" <<'PYEOF'
import sys
from perturb_eval.models.manifest import ManifestError, serve_spec, serving, system_class
if system_class(sys.argv[1]) != "cellwhisperer":
    print(f"HARD STOP {sys.argv[1]} is not a CellWhisperer system", file=sys.stderr); sys.exit(3)
try:
    ss = serve_spec(sys.argv[1])
except ManifestError as e:
    print(f"HARD STOP served path differs from its lock: {e}", file=sys.stderr)
    sys.exit(3)
w = serving()["cw_worker"]
print(ss["path"], w["max_new_tokens"], w["max_batch"], w["batch_wait_s"], w["score_token_budget"], w["score_max_batch"])
PYEOF
) || { echo "[pe-cw] HARD STOP: snapshot/lock check failed"; exit 3; }
echo "[pe-cw] snapshot $SNAP (cap $CAP, max_batch $MAXB)"
RUN="$PE/runs/$RUN_ID"; mkdir -p "$RUN/logs"

MODE="${MODE:-predict}"
case "$MODE" in
  predict) ;;
  parity|parity+predict|parity-extended|parity-extended+predict)
    PRUN="$PE/runs/${PARITY_RUN:-$RUN_ID}"; mkdir -p "$PRUN/logs"
    PY_PAR=(env PYTHONPATH="$CW_PYTHONPATH" "$CENV/bin/python" -m perturb_eval.engines.cw_parity)
    set +e
    if [ "${MODE%%+*}" = "parity" ]; then
      TOL="$("$OENV/bin/python" -c "import json,yaml; print(json.dumps(yaml.safe_load(open('configs/models/parity.yaml'))['cellwhisperer_v1']))")"
      PARGS=(); [ "$MODE" = "parity" ] && PARGS=("$@")
      "${PY_PAR[@]}" --snapshot "$SNAP" --out "$PRUN" --tol-json "$TOL" "${PARGS[@]}" 2>&1 | tee "$PRUN/logs/parity-$JOB.log"
      rc=${PIPESTATUS[0]}
    else  # extended closed-choice parity: every intact pseudobulk of the declared diseases, pooled
      TOL="$("$OENV/bin/python" -c "import json,yaml; print(json.dumps(yaml.safe_load(open('configs/models/parity.yaml'))['cellwhisperer_v1_extended']))")"
      DIS="$("$OENV/bin/python" -c "import yaml; print(' '.join(yaml.safe_load(open('configs/models/parity.yaml'))['cellwhisperer_v1_extended']['diseases']))")"
      DIRS=()
      for d in $DIS; do
        "${PY_PAR[@]}" --snapshot "$SNAP" --out "$PRUN/extended/$d" --tol-json "$TOL" --disease "$d" \
          --n-score-samples -1 --n-generate-rows 0 2>&1 | tee "$PRUN/logs/parity-extended-$d-$JOB.log"
        DIRS+=("$PRUN/extended/$d")
      done
      "${PY_PAR[@]}" pool --dirs "${DIRS[@]}" --tol-json "$TOL" --out "$PRUN/extended/pooled.json"
      rc=$?
    fi
    set -e
    echo "[pe-cw] $MODE exit $rc $(date -u +%FT%TZ)"
    if [ "${MODE#*+}" = "$MODE" ]; then rm -rf "$TMPDIR"; exit $rc; fi
    if [ "$rc" != 0 ] && [ "${PARITY_GATE:-1}" != 0 ]; then
      echo "[pe-cw] parity did not pass: no task run"; rm -rf "$TMPDIR"; exit $rc
    fi
    [ "$rc" != 0 ] && echo "[pe-cw] PARITY_GATE=0: parity verdict reported, predict runs anyway (documented)"
    ;;
  *) echo "[pe-cw] unknown MODE $MODE"; exit 2;;
esac

# ---- lease a loopback port (shared lease dir with the Harbor guard; held until this shell exits)
LEASE_DIR="${DNAH_PORT_LEASE_DIR:-/tmp/dnah-harbor-ports-$(id -u)}"
mkdir -p -m 700 "$LEASE_DIR"
PORT=""
for p in $(shuf -i 20000-20999 -n 64); do
  exec {LFD}>"$LEASE_DIR/$p.lock"
  if flock -n "$LFD" && ! ss -ltn 2>/dev/null | awk '{print $4}' | grep -q ":$p\$"; then PORT=$p; break; fi
  exec {LFD}>&-
done
[ -n "$PORT" ] || { echo "[pe-cw] no leasable port"; exit 2; }

mkdir -p "$RUN/secrets"; chmod 700 "$RUN/secrets"
KEY="$RUN/secrets/cw-$JOB.key"
( umask 077; head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n' > "$KEY" )
WLOG="$RUN/logs/cw-worker-$JOB.log"

cleanup() {
  if [ -n "${WPID:-}" ]; then kill -TERM -- -"$WPID" 2>/dev/null || kill -TERM "$WPID" 2>/dev/null || true; sleep 5
    kill -KILL -- -"$WPID" 2>/dev/null || true; fi
  rm -f "$KEY"; rm -rf "$TMPDIR"
}
trap cleanup EXIT
trap 'exit 143' TERM INT

PE_CW_API_KEY_FILE="$KEY" PYTHONPATH="$CW_PYTHONPATH" setsid "$CENV/bin/python" -m perturb_eval.engines.cw_worker \
  --snapshot "$SNAP" --port "$PORT" --max-new-tokens "$CAP" --max-batch "$MAXB" --batch-wait-s "$WAIT" \
  --score-token-budget "$SBUD" --score-max-batch "$SMB" > "$WLOG" 2>&1 &
WPID=$!
echo "[pe-cw] worker pid $WPID port $PORT log $WLOG"
for i in $(seq 1 180); do
  if ! kill -0 "$WPID" 2>/dev/null; then echo "[pe-cw] worker exited during startup"; tail -40 "$WLOG"; exit 5; fi
  if curl -s -f --noproxy '*' -H "Authorization: Bearer $(cat "$KEY")" "http://127.0.0.1:$PORT/health" >/dev/null; then
    echo "[pe-cw] worker healthy after $((i*5)) s"; break; fi
  [ "$i" = 180 ] && { echo "[pe-cw] worker not healthy after 900 s"; tail -40 "$WLOG"; exit 5; }
  sleep 5
done

rc=0
IFS=',' read -ra SYS <<< "$SYSTEMS"
for S in "${SYS[@]}"; do
  set +e
  "$OENV/bin/perturb-eval" run predict --root "$PE" --system "$S" --run-id "$RUN_ID" \
    --base-url "http://127.0.0.1:$PORT" --api-key-file "$KEY" --served-model "$S" --writer "$JOB" \
    --hardware "$GPU" "$@"
  r=$?
  set -e
  echo "[pe-cw] $S exit $r $(date -u +%FT%TZ)"
  [ "$r" = 3 ] && { echo "[pe-cw] HARD STOP on $S"; exit 3; }
  [ "$r" != 0 ] && rc=$r
done
if [ -n "${PE_CW_EXTRA:-}" ]; then
  for S in "${SYS[@]}"; do
    set +e
    # shellcheck disable=SC2086
    "$OENV/bin/perturb-eval" run predict --root "$PE" --system "$S" --run-id "$RUN_ID" \
      --base-url "http://127.0.0.1:$PORT" --api-key-file "$KEY" --served-model "$S" --writer "$JOB-extra" \
      --hardware "$GPU" $PE_CW_EXTRA
    r=$?
    set -e
    echo "[pe-cw] $S extra exit $r $(date -u +%FT%TZ)"
    [ "$r" = 3 ] && exit 3
    [ "$r" != 0 ] && rc=$r
  done
fi
echo "[pe-cw] exit $rc $(date -u +%FT%TZ)"
exit $rc
