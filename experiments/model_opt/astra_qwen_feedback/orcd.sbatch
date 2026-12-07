#!/bin/bash
set -euo pipefail

mode="${1:?Pass setup or run}"
run="${2:?Pass the run directory}"
image="${3:?Pass the Apptainer image}"
source_run="${4:-}"
cd "$run"
module load apptainer
unset APPTAINER_BINDPATH APPTAINER_BIND SINGULARITY_BINDPATH SINGULARITY_BIND
mkdir -p "$run/tmp" "$run/hf_cache" "$run/pip_cache"
runtime=(apptainer exec --containall -B "$run:$run" --pwd "$run"
  --env "HF_HOME=$run/hf_cache" --env "TMPDIR=$run/tmp"
  --env "PIP_CACHE_DIR=$run/pip_cache" --env HF_HUB_DISABLE_XET=1
  --env "OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}" --env TOKENIZERS_PARALLELISM=false)
if [[ -n "$source_run" ]]; then
  runtime+=(-B "$source_run:$source_run:ro")
fi

if [[ "$mode" == setup ]]; then
  "${runtime[@]}" "$image" python -m venv --system-site-packages "$run/env"
  "${runtime[@]}" "$image" env -u PIP_CONSTRAINT "$run/env/bin/python" -m pip install \
    --disable-pip-version-check 'transformers==5.4.0' 'pyarrow==21.0.0'
  "${runtime[@]}" "$image" "$run/env/bin/python" -B -u study.py setup "$run"
elif [[ "$mode" == run ]]; then
  "${runtime[@]}" --nv "$image" "$run/env/bin/python" -B -u study.py serve "$run"
elif [[ "$mode" == exact ]]; then
  "${runtime[@]}" --nv "$image" "$run/env/bin/python" -B -u study.py serve "$run" --checkpoints 10 25 50
elif [[ "$mode" == compare ]]; then
  "${runtime[@]}" --nv "$image" "$run/env/bin/python" -B -u compare_candidates.py "$run"
else
  printf 'Unknown mode: %s\n' "$mode" >&2
  exit 2
fi
