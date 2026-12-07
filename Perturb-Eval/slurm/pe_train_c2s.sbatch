#!/bin/bash
#SBATCH -J pe-train-c2s
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH --requeue
#SBATCH --signal=B:TERM@180
#SBATCH --open-mode=append
#SBATCH -o /orcd/compute/bcs/001/mabdel03/perturb-eval/logs/pe-train/%x-%j.out
#
# Adapted C2S (DR-024). Two modes; partition, GPU and time are given on the command line:
#
#   data PROFILE [BUDGET_S]   train-only example build (CPU, env pe-orch, DR-017 numeric env). Shard-resumable:
#                             stops launching shards after BUDGET_S seconds and exits 75; resubmit to continue.
#       sbatch -J pe-train-data-g02 -p mit_quicktest -t 00:15:00 -c 32 --mem=180G slurm/pe_train_c2s.sbatch data G02 690
#   train SYSTEM              GPU fine-tune (env pe-train) -> export + lock -> dev-only sanity. Resume-safe: SIGTERM
#                             (preemption / --signal B:TERM@180) or the time-left deadline -> checkpoint, exit 75,
#                             `scontrol requeue` (the requeued job resumes from the checkpoint).
#       sbatch -J pe-train-410m-g02 -p mit_preemptable,mit_normal_gpu --gres=gpu:h200:1 slurm/pe_train_c2s.sbatch train c2s_410m_adapted_g02
set -uo pipefail
MODE="$1"; ARG="$2"; BUDGET="${3:-}"
PE=/orcd/compute/bcs/001/mabdel03/perturb-eval
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj/Perturb-Eval
JOB="${SLURM_JOB_ID:-local}"
unset APPTAINER_BINDPATH APPTAINER_BIND SINGULARITY_BINDPATH SINGULARITY_BIND
unset OPENBLAS_CORETYPE  # DR-017 amendment 2: never force a core type
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"
export HF_HOME="$PE/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 XDG_CACHE_HOME="$PE/cache" \
       TRITON_CACHE_DIR="$PE/cache/triton" TORCHINDUCTOR_CACHE_DIR="$PE/cache/inductor" PIP_CACHE_DIR="$PE/cache/pip" \
       UV_CACHE_DIR="$PE/cache/uv" TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
export TMPDIR="/tmp/pe-train-$JOB"; mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
cd "$REPO"
echo "[pe-train] mode=$MODE arg=$ARG job=$JOB restarts=${SLURM_RESTART_COUNT:-0} node=$(hostname) $(date -u +%FT%TZ)"

CHILD=""
on_term() { echo "[pe-train] TERM received $(date -u +%FT%TZ)"; [ -n "$CHILD" ] && kill -TERM "$CHILD" 2>/dev/null; }
trap on_term TERM INT

run_child() {  # run "$@" in the background so the TERM trap can forward to it; returns its exit code
  "$@" &
  CHILD=$!
  local rc
  while true; do
    wait "$CHILD"; rc=$?
    if kill -0 "$CHILD" 2>/dev/null; then continue; fi  # wait interrupted by the trap: keep waiting
    break
  done
  CHILD=""
  return $rc
}

time_left_s() {  # seconds left in this allocation (squeue %L), 21600 if unknown
  local L; L="$(squeue -h -j "$JOB" -o %L 2>/dev/null | tail -1)"
  python3 - "$L" <<'EOF'
import sys
s = sys.argv[1].strip()
try:
    d, _, hms = s.rpartition("-")
    p = [int(x) for x in hms.split(":")]
    while len(p) < 3:
        p.insert(0, 0)
    print(int(d or 0) * 86400 + p[0] * 3600 + p[1] * 60 + p[2])
except Exception:
    print(21600)
EOF
}

requeue_or_exit() {
  if [ "$JOB" != "local" ]; then
    echo "[pe-train] requeue $JOB $(date -u +%FT%TZ)"
    scontrol requeue "$JOB" && exit 0
  fi
  exit 75
}

case "$MODE" in
data)
  run_child "$PE/envs/pe-orch/bin/python" -m perturb_eval.training.build_data --profile "$ARG" --root "$PE" \
    --workers "${SLURM_CPUS_PER_TASK:-8}" ${BUDGET:+--time-budget-s "$BUDGET"}
  rc=$?
  echo "[pe-train] data $ARG exit $rc $(date -u +%FT%TZ)"
  exit $rc
  ;;
train)
  if nvidia-smi -L | grep -q MIG; then echo "[pe-train] MIG slice refused"; exit 2; fi
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  SD="$PE/models/adapted/$ARG"; mkdir -p "$SD"
  PY="$PE/envs/pe-train/bin/python"
  nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | sed 's/^/[pe-train] driver /'
  if ! "$PY" -c "import sys, torch; print('[pe-train] torch', torch.__version__, 'cuda', torch.version.cuda); sys.exit(0 if torch.cuda.is_available() else 4)"; then
    echo "[pe-train] torch cannot initialise CUDA on $(hostname) (driver too old for cu130?)"; exit 4
  fi
  if [ ! -s "$SD/export_summary.json" ]; then
    LEFT="$(time_left_s)"; DL=$(( LEFT - 900 ))
    [ "$DL" -lt 600 ] && DL=600
    echo "[pe-train] time left ${LEFT}s -> training deadline ${DL}s"
    run_child "$PY" -m perturb_eval.training.trainer --system "$ARG" --root "$PE" --deadline-s "$DL"
    rc=$?
    echo "[pe-train] trainer exit $rc $(date -u +%FT%TZ)"
    if [ "$rc" -eq 75 ]; then requeue_or_exit; fi
    [ "$rc" -ne 0 ] && exit "$rc"
  fi
  if [ ! -s "$SD/sanity_dev.json" ]; then
    LEFT="$(time_left_s)"
    if [ "$LEFT" -lt 3000 ]; then echo "[pe-train] ${LEFT}s left: too little for sanity"; requeue_or_exit; fi
    run_child "$PY" -m perturb_eval.training.sanity --system "$ARG" --root "$PE"
    rc=$?
    echo "[pe-train] sanity exit $rc $(date -u +%FT%TZ)"
    [ "$rc" -ne 0 ] && exit "$rc"
  fi
  # the final snapshot verified against its new lock: drop the optimizer checkpoint and the duplicate best weights
  if [ -s "$SD/export_summary.json" ] && [ -s "$SD/sanity_dev.json" ]; then
    rm -f "$SD/_work/ckpt.pt" "$SD/_work/best/model.safetensors"
  fi
  echo "[pe-train] done $ARG $(date -u +%FT%TZ)"
  ;;
*)
  echo "usage: pe_train_c2s.sbatch data PROFILE [BUDGET_S] | train SYSTEM"; exit 2 ;;
esac
