#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
if test ! -f runs/baseline/runtime_identity.json; then cp runs/runtime_restored.json runs/baseline/runtime_identity.json; fi
tar -cf /tmp/a6000_recovered_results.tar runs/baseline runs/runtime_restored.json runs/gpu_requirements_current.lock runs/baseline.log forward_pass_log.jsonl
sha256sum /tmp/a6000_recovered_results.tar
ls -lh /tmp/a6000_recovered_results.tar
