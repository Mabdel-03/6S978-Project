#!/bin/bash
#SBATCH -J pe-pilot
#SBATCH -p ou_bcs_normal
#SBATCH --gres=gpu:h100:1
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 08:00:00
#SBATCH --requeue
#SBATCH -o /orcd/compute/bcs/001/mabdel03/perturb-eval/logs/pe-pilot-%j.out
#
# Several systems' predict phases back to back on ONE GPU allocation (the queue, not the GPU, is the bottleneck).
# Each system is a complete, independent slurm/pe_predict.sbatch run: its own vLLM server and leased port, the
# served == declared check, its own ledger and predict summary (<system>.<job>.json), and the 2% live audit.
# A hard stop (exit 3) from any system ends the job immediately; other failures are reported and the loop goes on.
# Requeue-safe: request ids are idempotent, so a re-run replays finished requests from the ledger.
#   sbatch [-p PART --gres=gpu:TYPE:1] slurm/pe_predict_multi.sbatch RUN_ID SYS1,SYS2,... -- <run predict selection args>
set -uo pipefail
RUN="$1"; SYSTEMS="$2"; shift 2
[ "${1:-}" = "--" ] && shift
ONE=/orcd/data/manoli/001/mabdel03/6S978-Proj/Perturb-Eval/slurm/pe_predict.sbatch
echo "[pe-pilot] run=$RUN systems=$SYSTEMS job=${SLURM_JOB_ID:-local} node=$(hostname) $(date -u +%FT%TZ)"
worst=0
for S in ${SYSTEMS//,/ }; do
  echo "[pe-pilot] === $S start $(date -u +%FT%TZ)"
  bash "$ONE" "$S" "$RUN" -- "$@"
  rc=$?
  echo "[pe-pilot] === $S rc=$rc $(date -u +%FT%TZ)"
  if [ "$rc" -eq 3 ]; then echo "[pe-pilot] HARD STOP from $S; remaining systems not run"; exit 3; fi
  [ "$rc" -ne 0 ] && worst=$rc
done
echo "[pe-pilot] exit $worst $(date -u +%FT%TZ)"
exit $worst
