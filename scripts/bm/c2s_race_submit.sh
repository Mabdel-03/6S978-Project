#!/bin/bash
# Submit one GPU job to several partitions / GPU types at once; the first copy to start cancels the others
# (slurm/bm/c2s_native.sbatch does that via the shared --comment tag).
#   scripts/bm/c2s_race_submit.sh <job-name> <hours> <sbatch script> [args...]
# Members: pi_manoli+ou_bcs_normal a100; ou_bcs_normal h100; ou_bcs_low a100 (preemptable, requeue);
#          mit_normal_gpu h100 (time capped at 6 h; runners are resumable).
set -euo pipefail
NAME=$1; HRS=$2; SCRIPT=$3; shift 3
TAG="race-$NAME-$(date +%s%N | tail -c 9)"
T=$(printf "%02d:00:00" "$HRS")
S="sbatch --parsable --job-name=$NAME --comment=$TAG --time=$T"
ids="$($S --partition=pi_manoli,ou_bcs_normal --gres=gpu:a100:1 "$SCRIPT" "$@")"
ids="$ids $($S --partition=ou_bcs_normal --gres=gpu:h100:1 "$SCRIPT" "$@")"
ids="$ids $($S --partition=ou_bcs_low --requeue --gres=gpu:a100:1 "$SCRIPT" "$@")"
T6=$(printf "%02d:00:00" $(( HRS < 6 ? HRS : 6 )))
ids="$ids $(sbatch --parsable --job-name=$NAME --comment=$TAG --time=$T6 --partition=mit_normal_gpu --gres=gpu:h100:1 "$SCRIPT" "$@")"
echo "$TAG $ids"
