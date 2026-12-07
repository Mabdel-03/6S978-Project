#!/bin/bash
#SBATCH --job-name=wsp-repair
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=repair-%j.log

set -euo pipefail
run="${1:?Pass the isolated candidate run}"
stage="${2:?Pass the native evaluation stage}"
control="${3:?Pass the trained synthetic adapter run}"
tradeoff="${4:?Pass the paired comparison}"
repo="${5:?Pass the space-weight repo}"
mode="${6:?Pass build or score}"

module load apptainer
unset APPTAINER_BINDPATH APPTAINER_BIND APPTAINER_MOUNT
unset SINGULARITY_BINDPATH SINGULARITY_BIND SINGULARITY_MOUNT
container=(apptainer exec --containall
  -B "$run:$run,$repo:$repo:ro,$tradeoff:$tradeoff:ro,$stage:$stage:ro,$control:$control:ro"
  --pwd "$run" --env "PYTHONPATH=$repo/src" --env "HF_HOME=$stage/cache/huggingface"
  --env "OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}"
  --env TOKENIZERS_PARALLELISM=false --env HF_HUB_OFFLINE=1 --env HF_DATASETS_OFFLINE=1)
image="$stage/evo2-30869827.sif"
python="$control/env/bin/python"

case "$mode" in
  build)
    "${container[@]}" "$image" "$python" -B -u "$run/build_edit.py" \
      --adapter "$control/sft-control-adapter" --out "$run/adapters"
    ;;
  score)
    test -s "$run/adapters/recipe.json"
    for arm in target uniform random; do
      "${container[@]}" --nv "$image" "$python" -B -u "$run/eval_repair_candidates.py" \
        --stage "$stage" --control "$control" --tradeoff "$tradeoff" \
        --adapters "$run/adapters" --out "$run/development/$arm" --arm "$arm"
    done
    ;;
  *) printf 'Unknown candidate phase: %s\n' "$mode" >&2; exit 2 ;;
esac
