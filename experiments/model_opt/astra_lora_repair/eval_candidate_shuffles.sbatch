#!/bin/bash
# Compare the three frozen candidate adapters with base/full controls on the
# existing three native DNA-shuffle conditions. Arguments:
# <run-dir> <native-stage> <control-run> <tradeoff-development> <repo>
#SBATCH --job-name=wsp-shuffles
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=shuffles-%j.log

set -euo pipefail
run="${1:?Pass the isolated candidate run}"
stage="${2:?Pass the native evaluation stage}"
control="${3:?Pass the trained synthetic adapter run}"
tradeoff="${4:?Pass the original paired comparison directory}"
repo="${5:?Pass the space-weight repository}"

module load apptainer
unset APPTAINER_BINDPATH APPTAINER_BIND APPTAINER_MOUNT
unset SINGULARITY_BINDPATH SINGULARITY_BIND SINGULARITY_MOUNT
container=(apptainer exec --nv --containall
  -B "$run:$run,$repo:$repo:ro,$tradeoff:$tradeoff:ro,$stage:$stage:ro,$control:$control:ro"
  --pwd "$run" --env "PYTHONPATH=$repo/src" --env "HF_HOME=$stage/cache/huggingface"
  --env "OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}"
  --env TOKENIZERS_PARALLELISM=false --env HF_HUB_OFFLINE=1 --env HF_DATASETS_OFFLINE=1)
image="$stage/evo2-30869827.sif"
python="$control/env/bin/python"

"${container[@]}" "$image" "$python" -B -u "$run/eval_candidate_shuffles.py" \
  --stage "$stage" --control "$control" --tradeoff "$tradeoff" \
  --adapters "$run/adapters" --candidate-results "$run/development" \
  --out "$run/development/shuffles_pair" --arms adapter uniform --resume
