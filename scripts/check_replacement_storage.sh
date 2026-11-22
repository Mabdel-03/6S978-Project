#!/usr/bin/env bash
set -euo pipefail
mountpoint -q /data
mkdir -p /workspace
if test ! -e /workspace/bioreason-wsp; then ln -s /data/bioreason-wsp /workspace/bioreason-wsp; fi
nvidia-smi --query-gpu=name,memory.total --format=csv
timeout -k 2s 12s stat /data/bioreason-wsp/cache/evo2_raw/identity.json
timeout -k 2s 12s stat /data/bioreason-wsp/checkpoints/runtime/config.json
timeout -k 2s 12s cat /data/bioreason-wsp/cache/evo2_raw/identity.json
