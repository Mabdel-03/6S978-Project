"""Bundle only the non-secret scripts required for runtime restoration."""
import hashlib
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
names = ["restore_runtime_current.sh", "finish_gpu_restore.sh", "baseline_job.sh",
         "start_baseline.sh", "start_probes.sh", "probe_job.sh", "check_cache_provenance.py",
         "install_flash.py", "check_prompt_equivalence.py", "benchmark_vllm.py", "record_interrupted_runs.py"]
target = ROOT / "infra/runtime_restore_bundle.tar.gz"
status = json.loads((ROOT / "infra/status.json").read_text())
pod = status["pod"]
identity = {"pod_id": pod["id"], "created_at_utc": pod["createdAt"], "gpu_type": pod["gpuName"]}
identity_path = ROOT / "infra/current_instance_public.json"
identity_path.write_text(json.dumps(identity, indent=2))
with tarfile.open(target, "w:gz") as stream:
    for name in names:
        stream.add(ROOT / "scripts" / name, arcname="scripts/" + name)
    stream.add(identity_path, arcname="runs/current_instance.json")
receipt = {"files": {name: hashlib.sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() for name in names},
           "archive_sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
(ROOT / "infra/runtime_restore_manifest.json").write_text(json.dumps(receipt, indent=2))
print(json.dumps({"script_count": len(names), "archive_bytes": target.stat().st_size}))
