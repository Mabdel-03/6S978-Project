#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
mkdir -p attempts/attempt2 runs/attempt2
test ! -e attempts/attempt2/delta.pt
