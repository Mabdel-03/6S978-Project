#!/usr/bin/env bash
set -euo pipefail
cd /workspace/bioreason-wsp
for path in scripts/attempt1_job.sh scripts/attempt2_job.sh scripts/attempt3_job.sh scripts/wait_and_run_attempt1.sh scripts/wait_and_run_attempt2.sh scripts/wait_and_run_attempt3.sh; do
    bash -n "$path"
done
venv/bin/python - <<'PY'
from pathlib import Path
paths=['scripts/make_centering_delta.py','scripts/make_gene_ablation_delta.py','scripts/make_contrast_delta.py','scripts/check_gene_edit.py','scripts/record_dev_selection.py','scripts/make_random_control.py']
for name in paths:
    compile(Path(name).read_text(),name,'exec')
print('All queued edit, scoring and control scripts pass syntax checks.')
PY
