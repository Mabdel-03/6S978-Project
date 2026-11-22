#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
mkdir -p attempts/attempt1 runs/attempt1
test ! -e attempts/attempt1/delta.pt
