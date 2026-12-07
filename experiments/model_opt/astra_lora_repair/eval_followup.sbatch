#!/bin/bash
#SBATCH --job-name=wsp-followup
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=followup-%j.log

set -euo pipefail
run="${1:?Pass the new output directory}"
stage="${2:?Pass the native evaluation stage}"
control="${3:?Pass the trained synthetic adapter run}"
tradeoff="${4:?Pass the completed development comparison directory}"
mode="${5:?Pass auto, diagnosis, or swaps}"

test -s "$tradeoff/summary.json"
module load apptainer
unset APPTAINER_BINDPATH APPTAINER_BIND APPTAINER_MOUNT
unset SINGULARITY_BINDPATH SINGULARITY_BIND SINGULARITY_MOUNT
container=(apptainer exec --nv --containall
  -B "$run:$run,$tradeoff:$tradeoff:ro,$stage:$stage:ro,$control:$control:ro" --pwd "$run"
  --env "HF_HOME=$stage/cache/huggingface" --env "OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}"
  --env TOKENIZERS_PARALLELISM=false --env HF_HUB_OFFLINE=1
  --env HF_DATASETS_OFFLINE=1 "$stage/evo2-30869827.sif")
python="$control/env/bin/python"

if [ "$mode" = auto ]; then
  mode="$(python3 -c 'import json,sys; result=json.load(open(sys.argv[1])); print("diagnosis" if result["advance_to_diagnosis"] else "swaps")' "$tradeoff/summary.json")"
fi
printf 'Follow-up phase: %s\n' "$mode"

case "$mode" in
  diagnosis)
    "${container[@]}" "$python" -c 'import json,sys; assert json.load(open(sys.argv[1]))["advance_to_diagnosis"]' \
      "$tradeoff/summary.json"
    "${container[@]}" "$python" -B -u "$run/diagnose_tradeoff.py" \
      --stage "$stage" --control "$control" --out "$run/smoke" --limit 2
    "${container[@]}" "$python" -B -u "$run/diagnose_tradeoff.py" \
      --stage "$stage" --control "$control" --out "$run/diagnosis"
    ;;
  swaps)
    "${container[@]}" "$python" -B -u "$run/eval_native_swaps.py" \
      --stage "$stage" --control "$control" --intact "$tradeoff" --out "$run/swaps"
    ;;
  *) printf 'Unknown follow-up: %s\n' "$mode" >&2; exit 2 ;;
esac
