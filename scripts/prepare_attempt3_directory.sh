#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
mkdir -p attempts/attempt3 runs/attempt3
test ! -e attempts/attempt3/delta.pt
