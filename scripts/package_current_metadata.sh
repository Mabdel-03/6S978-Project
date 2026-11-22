#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
tar -czf /tmp/blackwell_metadata.tar.gz runs/baseline/runtime_identity.json runs/baseline/dev_probes.json runs/baseline/all_probes.json runs/baseline/held_out_probes.json runs/baseline/intact_dev_interim.json runs/baseline/guard_metrics.json runs/diagnosis/read_statistics.json runs/diagnosis/answer_attention_statistics.json runs/diagnosis/dev_attention_values.npz runs/diagnosis/unlabeled_moments.pt runs/gpu_requirements_current.lock forward_pass_log.jsonl
sha256sum /tmp/blackwell_metadata.tar.gz
