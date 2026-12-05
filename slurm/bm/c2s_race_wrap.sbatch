#!/bin/bash
#SBATCH --job-name=bm-c2s-wrap
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=/orcd/data/lhtsai/001/mabdel03/6S978/logs/bm/%x-%j.out
# Race wrapper (scripts/bm/c2s_race_submit.sh): cancel pending siblings with the same --comment, then run
# another sbatch script's body with the remaining args:  sbatch ... slurm/bm/c2s_race_wrap.sbatch <inner.sbatch> [args]
set -eo pipefail
if [ -n "${SLURM_JOB_ID:-}" ]; then
  TAG=$(squeue -h -j $SLURM_JOB_ID -o %k)
  if [ -n "$TAG" ] && [ "$TAG" != "(null)" ]; then
    squeue -u $USER -h -t PD -o "%i %k" | awk -v t="$TAG" -v me="$SLURM_JOB_ID" '$2==t && $1!=me {print $1}' | xargs -r scancel
  fi
fi
INNER=$1; shift
echo "[$(date)] host=$(hostname) inner=$INNER args: $*"
bash "$INNER" "$@"
