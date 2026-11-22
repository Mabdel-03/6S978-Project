#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
for attempt in 1 2 3; do test -f "runs/attempt${attempt}/complete"; done
test ! -e frozen_candidates.json
venv/bin/python scripts/freeze_eval.py
venv/bin/python scripts/build_final_plan.py
venv/bin/python scripts/freeze_candidates.py --plan attempts/final_plan.json
venv/bin/python scripts/forecast_final.py --hourly-rate 2.8628
# This study has no eligible analytical edits. Refuse accidental final decoding.
venv/bin/python -c "import json; assert not json.load(open('frozen_candidates.json'))['candidates']"
venv/bin/python scripts/run_final_evaluation.py
venv/bin/python scripts/audit_forward_log.py --output runs/forward_budget_audit.json
venv/bin/python -u scripts/package_study_results.py
