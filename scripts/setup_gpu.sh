#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
mkdir -p runs cache checkpoints
if [[ ! -f runs/evo2_install_started_at.txt ]]; then date -u +%FT%TZ > runs/evo2_install_started_at.txt; fi
export BIOREASON_USE_VORTEX_PYTORCH_LINEAR=1 TORCHDYNAMO_DISABLE=1 MAX_JOBS=4
export HF_HOME=/workspace/bioreason-wsp/cache/huggingface
export UV_CACHE_DIR=/opt/bioreason-uv-cache
if [[ ! -x /opt/uv-bootstrap/bin/python ]]; then
    apt-get update
    DEBIAN_FRONTEND=noninteractive apt-get install -y python3-venv build-essential
    python3 -m venv /opt/uv-bootstrap
fi
/opt/uv-bootstrap/bin/python -m pip install uv
export PATH="/opt/uv-bootstrap/bin:$PATH"
python3 -m uv python install 3.12
python3 -m uv venv --python 3.12 --seed /opt/bioreason-venv
ln -sfn /opt/bioreason-venv venv
python3 -m uv pip install --python venv/bin/python 'vllm==0.11.0' 'transformers==4.57.3' 'evo2==0.6.0' 'datasets' 'numpy<2.3' packaging ninja wheel psutil
export TORCH_CUDA_ARCH_LIST="$(venv/bin/python -c 'import torch; print(".".join(map(str, torch.cuda.get_device_capability())))')"
venv/bin/python scripts/install_flash.py
venv/bin/python -c 'import torch; from evo2 import Evo2; print("evo2 import OK", torch.__version__, torch.cuda.get_device_name())'
venv/bin/python -m pip freeze > runs/gpu_requirements.lock
date -u +%FT%TZ > runs/evo2_install_completed_at.txt
venv/bin/python scripts/download_checkpoint.py
# The paper's probe packages need a separate environment: vLLM 0.11 pins
# numba 0.61.2, which cannot resolve against numpy 2.5.1.
python3 -m uv venv --python 3.12 --seed /opt/bioreason-analysis-venv
python3 -m uv pip install --python /opt/bioreason-analysis-venv/bin/python 'scikit-learn==1.9.0' 'numpy==2.5.1' 'scipy==1.18.0'
