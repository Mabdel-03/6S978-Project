#!/bin/bash
# Back up the project's scratch outputs to pool (persistent). Scratch may be purged.
#   scripts/backup_to_pool.sh            one-off: archives + benchmark sync
#   scripts/backup_to_pool.sh --loop N   then re-sync the benchmark dir every N minutes while API runs are alive
# Archives skip full model weights (merged SFT models, native checkpoints): they are rebuilt from adapters/code.
set -euo pipefail
S="${SCRATCH_DIR:-$HOME/orcd/scratch/6S978}"
P="${BACKUP_DIR:-/orcd/pool/005/hmor/6S978/backup}"
mkdir -p "$P"
sync_bench() {
  rsync -a --partial "$S/bench/" "$P/bench/"
  date -Is > "$P/bench/LAST_SYNC"
}
if [ "${1:-}" != "--loop" ] || [ ! -e "$P/pilot_perturb.tar.gz" ]; then
  for d in pilot_perturb posttrain jobs; do
    nice -n 10 tar czf "$P/$d.tar.gz.tmp" -C "$S" \
      --exclude='model.safetensors' --exclude='model-*.safetensors' --exclude='pytorch_model*.bin' \
      --exclude='optimizer*' --exclude='checkpoint-*' --exclude='*.pt' "$d"
    mv "$P/$d.tar.gz.tmp" "$P/$d.tar.gz"
  done
fi
sync_bench
if [ "${1:-}" = "--loop" ]; then
  while pgrep -u "$USER" -f "dnaharness.bench.api_run" > /dev/null; do
    sleep "$(( ${2:-30} * 60 ))"
    sync_bench
  done
  sync_bench
fi
echo "backup done -> $P ($(cat "$P/bench/LAST_SYNC"))"
