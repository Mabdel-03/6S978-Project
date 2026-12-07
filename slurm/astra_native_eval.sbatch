#!/bin/bash
#SBATCH --job-name=astra-native-dev
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=astra-native-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the staged evaluation directory}"
root="$(pwd -P)"
image="${1:?Pass the path to an existing Evo2 Apptainer image}"
test -f "$image"
module load apptainer
mkdir -p "$root/cache/huggingface" "$root/runs"
unset APPTAINER_BINDPATH APPTAINER_BIND SINGULARITY_BINDPATH SINGULARITY_BIND
container=(
  apptainer exec --nv --containall -B "$root:$root" --pwd "$root"
  --env "HF_HOME=$root/cache/huggingface"
  --env "TRITON_LIBCUDA_PATH=/.singularity.d/libs"
  --env "OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}"
  --env "TOKENIZERS_PARALLELISM=false"
  "$image"
)
evo2_revision="$("${container[@]}" python -c 'import json; print(json.load(open("data/evo2_cache_identity.json"))["observed_hf_revision"])')"
"${container[@]}" python -B scripts/freeze_eval.py
if [ ! -f checkpoints/qwen_followup/bio17/download_complete ]; then
  "${container[@]}" python -B -u -m qwen_followup.download_models bio17
fi
"${container[@]}" python -B scripts/astra_prepare_native.py
"${container[@]}" python -B -u scripts/cache_evo2.py --population smoke --expected-revision "$evo2_revision"
"${container[@]}" python -B -u scripts/astra_native_eval.py --smoke --batch-size 2
"${container[@]}" python -B -u scripts/cache_evo2.py --population dev --expected-revision "$evo2_revision"
"${container[@]}" python -B -u scripts/astra_native_eval.py --batch-size 4
