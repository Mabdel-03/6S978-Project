#!/bin/bash
#SBATCH --job-name=bm-chatnt-worker
#SBATCH --partition=ou_bcs_normal
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=1-00:00:00
#SBATCH --output=/orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/%x-%j.out
#
# GPU worker for bm-chatnt: keeps one allocation and runs queued command files in name order, so the GPU
# steps (smoke, embeddings, GPU probes, native runs) do not each wait in the queue. Workers share one queue
# dir and claim a command with an atomic rename, so two workers never run the same file.
#   sbatch -J bm-chatnt-worker-a slurm/bm/chatnt_worker.sbatch a
#   echo '<command line>' > R/bm/chatnt/workq/010-embed.cmd
# Each <name>.cmd runs with bash in the repo dir (env below); output -> <name>.log, then renamed <name>.done
# (exit 0) or <name>.failed. A worker exits after IDLE_MAX seconds without work, or on STOP.<worker>.
# On a requeue (preemptable partitions) the command the worker held is put back as <name>.cmd.
set -uo pipefail
WORKER="${1:-a}"
REPO=/orcd/data/manoli/001/mabdel03/6S978-Proj
R=/orcd/data/lhtsai/001/mabdel03/6S978
Q="$R/bm/chatnt/workq"
IDLE_MAX="${IDLE_MAX:-2700}"
mkdir -p "$Q"
cd "$REPO"
export PYTHONPATH="$REPO/src" HF_HOME="$R/hf_cache" DNAH_ROOT="$R" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PY="$R/envs/bm-chatnt/bin/python" R REPO
echo "worker $WORKER host $(hostname) gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) start $(date)"
echo "$SLURM_JOB_ID $(hostname) $(date +%s)" > "$Q/ALIVE.$WORKER"
for f in "$Q"/*.running."$WORKER"; do [ -e "$f" ] && mv "$f" "${f%.running.$WORKER}.cmd"; done
idle=0
while true; do
  [ -e "$Q/STOP.$WORKER" ] && { echo "STOP file, exiting $(date)"; rm -f "$Q/STOP.$WORKER"; break; }
  next=$(ls "$Q"/*.cmd 2>/dev/null | sort | head -1)
  if [ -z "$next" ]; then
    sleep 20; idle=$((idle + 20))
    [ "$idle" -ge "$IDLE_MAX" ] && { echo "idle ${idle}s, exiting $(date)"; break; }
    continue
  fi
  idle=0
  base="${next%.cmd}"
  mv "$next" "$base.running.$WORKER" 2>/dev/null || continue
  echo "=== $(date) running $(basename "$base")"; cat "$base.running.$WORKER"
  echo "worker $WORKER job $SLURM_JOB_ID host $(hostname) $(date)" > "$base.log"
  bash "$base.running.$WORKER" >> "$base.log" 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then mv "$base.running.$WORKER" "$base.done"; else mv "$base.running.$WORKER" "$base.failed"; fi
  echo "=== $(date) $(basename "$base") exit $rc"
done
rm -f "$Q/ALIVE.$WORKER"
