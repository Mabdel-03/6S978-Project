#!/bin/bash
#SBATCH --job-name=wsp-tradeoff
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=tradeoff-%j.log

set -euo pipefail
run="${1:?Pass the new run directory}"
repo="${2:?Pass the existing space-weight repository}"
stage="${3:?Pass the native evaluation stage}"
control="${4:?Pass the trained synthetic adapter run}"

module load apptainer
unset APPTAINER_BINDPATH APPTAINER_BIND APPTAINER_MOUNT
unset SINGULARITY_BINDPATH SINGULARITY_BIND SINGULARITY_MOUNT
container=(apptainer exec --nv --containall
  -B "$run:$run,$repo:$repo:ro,$stage:$stage:ro,$control:$control:ro" --pwd "$run"
  --env "PYTHONPATH=$repo/src" --env "HF_HOME=$stage/cache/huggingface"
  --env "OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}"
  --env TOKENIZERS_PARALLELISM=false --env HF_HUB_OFFLINE=1
  --env HF_DATASETS_OFFLINE=1 "$stage/evo2-30869827.sif")

"${container[@]}" "$control/env/bin/python" -B -u "$run/eval_tradeoff.py" \
  --stage "$stage" --control "$control" --out "$run/smoke" --smoke
"${container[@]}" "$control/env/bin/python" -B -u "$run/eval_tradeoff.py" \
  --stage "$stage" --control "$control" --out "$run/development"
