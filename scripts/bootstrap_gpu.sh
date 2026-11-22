#!/usr/bin/env bash
set -euo pipefail
mountpoint -q /data
mkdir -p /data/bioreason-wsp /workspace
ln -sfn /data/bioreason-wsp /workspace/bioreason-wsp
cd /workspace/bioreason-wsp
tar -xzf /tmp/bioreason-wsp-source.tar.gz
mkdir -p vendor runs
git clone https://github.com/mims-harvard/bio-mirage.git vendor/bio-mirage
git -C vendor/bio-mirage checkout 467d7d081fd1c97f03639241e8b089814d7d8518
git clone https://github.com/mims-harvard/bio-posttrain.git vendor/bio-posttrain
git -C vendor/bio-posttrain checkout 03c872d3a1f38993f98786f774beb738df55a7be
git clone https://github.com/bowang-lab/BioReason.git vendor/BioReason
git -C vendor/BioReason checkout 684ff7c09eb1d65e70925c114a7a05a1fcc0403f
nohup timeout 7100 bash scripts/setup_gpu.sh > runs/setup.log 2>&1 < /dev/null &
echo "Setup running with PID $!; the install process has a 7,100-second deadline."
