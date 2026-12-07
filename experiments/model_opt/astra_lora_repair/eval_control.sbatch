#!/bin/bash
# Evaluate base and adapter on paired, held-out arithmetic and parser tasks.
# Arguments: <run-dir> <space-weight-repo> <native-stage>
# Submit from the run directory so eval-<jobid>.log lands beside its artifacts.
#SBATCH --job-name=astra-lora-eval
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=eval-%j.log

set -euo pipefail
run="${1:?Pass the isolated control run directory}"
repo="${2:?Pass the project repository}"
stage="${3:?Pass the existing native evaluation stage}"
image="$stage/evo2-30869827.sif"
test -r "$image"
test -r "$run/sft-control-adapter/adapter_model.safetensors"
test -r "$run/ckpts/bioreason-1.7b/model.safetensors"
test -r "$repo/experiments/model_opt/astra_lora_repair/eval_control.py"

module load apptainer
unset APPTAINER_BINDPATH APPTAINER_BIND APPTAINER_MOUNT
unset SINGULARITY_BINDPATH SINGULARITY_BIND SINGULARITY_MOUNT
container=(apptainer exec --nv --containall
  -B "$run:$run,$repo:$repo:ro,$stage:$stage:ro" --pwd "$run"
  --env "PYTHONPATH=$repo/src" --env "HF_HOME=$run/hf_cache"
  --env "OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}"
  --env TOKENIZERS_PARALLELISM=false --env HF_HUB_OFFLINE=1
  --env HF_DATASETS_OFFLINE=1 "$image")

"${container[@]}" python -B -u "$repo/experiments/model_opt/astra_lora_repair/eval_control.py" \
  --base "$run/ckpts/bioreason-1.7b" \
  --tokenizer "$run/ckpts/qwen3-1.7b" \
  --adapter "$run/sft-control-adapter" \
  --n-per-type 64 \
  --out "$run/eval_summary.json"
