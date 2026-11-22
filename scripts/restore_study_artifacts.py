"""Restore verified final artifacts without replacing differing study results."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / 'runs/recovered_primary_study_20261113'
assert (ROOT / 'infra/recovery_primary_study_receipt.json').is_file()


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


files = []
for name in ('attempts', 'runs/baseline', 'runs/baseline_dev', 'runs/attempt1',
             'runs/attempt2', 'runs/attempt3', 'runs/diagnosis'):
    files.extend(path for path in (source / name).rglob('*') if path.is_file())
for name in ('frozen_eval.json', 'frozen_candidates.json', 'runs/forward_budget_audit.json',
             'runs/runtime_restored.json', 'runs/gpu_requirements_current.lock'):
    files.append(source / name)
conflicts = []
for path in files:
    target = ROOT / path.relative_to(source)
    if target.exists() and digest(path) != digest(target):
        conflicts.append(str(target.relative_to(ROOT)))
if conflicts:
    raise RuntimeError(f'Existing artifacts differ; nothing restored: {conflicts}')
count = 0
for path in files:
    target = ROOT / path.relative_to(source)
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        count += 1
# The remote log is the authoritative complete append-only event history.
shutil.copy2(source / 'forward_pass_log.jsonl', ROOT / 'forward_pass_log.jsonl')
report = {'source': str(source.relative_to(ROOT)), 'new_artifacts_restored': count,
          'existing_artifacts_match': True, 'authoritative_forward_log_restored': True}
(ROOT / 'infra/final_restore_receipt.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report))
