#!/bin/bash
#SBATCH --job-name=mech-qwen3-8b-download
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm-%x-%j.out

set -euo pipefail
RUN_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
cd "$RUN_DIR"
module load apptainer
unset APPTAINER_BINDPATH APPTAINER_BIND SINGULARITY_BINDPATH SINGULARITY_BIND
SIF="${TRANSFORMERS_SIF:-/orcd/scratch/orcd/013/lesterhg/astra-native-20261128.kzvj1V/evo2-30869827.sif}"
[ -r "$SIF" ] || { echo "container not readable: $SIF"; exit 3; }
mkdir -p hf_home logs

apptainer exec --bind "$RUN_DIR:/work" --env HF_HOME=/work/hf_home "$SIF" \
  hf download Qwen/Qwen3-8B \
    --revision b968826d9c46dd6066d109eabc6255188de91218 \
    --cache-dir /work/hf_home
