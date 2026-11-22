#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
export BIOREASON_USE_VORTEX_PYTORCH_LINEAR=1 TORCHDYNAMO_DISABLE=1 MAX_JOBS=4
export HF_HOME=/workspace/bioreason-wsp/cache/huggingface UV_CACHE_DIR=/opt/bioreason-uv-cache
python3 scripts/record_interrupted_runs.py
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y python3-venv build-essential
python3 -m venv /opt/uv-bootstrap
/opt/uv-bootstrap/bin/python -m pip install uv
export PATH="/opt/uv-bootstrap/bin:$PATH"
python3 -m uv python install 3.12
python3 -m uv venv --python 3.12 --seed /opt/bioreason-venv
ln -sfn /opt/bioreason-venv venv
python3 - <<'PY'
from pathlib import Path
names={'torch','vllm','transformers','evo2','vtx','numpy','datasets','packaging','ninja','wheel','psutil','tokenizers','huggingface-hub'}
lines=[line for line in Path('runs/gpu_requirements.lock').read_text().splitlines() if line.split('==')[0] in names]
Path('/tmp/bioreason_restore_requirements.txt').write_text('\n'.join(lines)+'\n')
PY
python3 -m uv pip install --python venv/bin/python -r /tmp/bioreason_restore_requirements.txt
venv/bin/python scripts/install_flash.py
python3 -m uv venv --python 3.12 --seed /opt/bioreason-analysis-venv
python3 -m uv pip install --python /opt/bioreason-analysis-venv/bin/python 'scikit-learn==1.9.0' 'numpy==2.5.1' 'scipy==1.18.0'
venv/bin/python -m pip freeze > runs/gpu_requirements_current.lock
venv/bin/python scripts/check_prompt_equivalence.py
venv/bin/python scripts/benchmark_vllm.py
bash scripts/finish_gpu_restore.sh
