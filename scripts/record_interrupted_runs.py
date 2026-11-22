"""Close older unfinished log entries when a replacement instance is restored."""
from datetime import datetime, timezone
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
identity = json.loads((ROOT / "runs/current_instance.json").read_text())
cutoff = datetime.fromisoformat(identity["created_at_utc"].replace("Z", "+00:00"))
if cutoff.tzinfo is None:
    cutoff = cutoff.replace(tzinfo=timezone.utc)
path = ROOT / "forward_pass_log.jsonl"
entries = [json.loads(line) for line in path.read_text().splitlines()]
closed = {entry["id"] for entry in entries if entry.get("event") != "start" and "id" in entry}
for entry in entries:
    if entry.get("event") != "start" or entry["id"] in closed:
        continue
    if datetime.fromisoformat(entry["utc"]) >= cutoff:
        continue
    record = {"event": "interruption_recovered", "id": entry["id"],
              "observed_at_utc": datetime.now(timezone.utc).isoformat(),
              "reason": "Unfinished call from a terminated earlier instance; exact completion time is not inferred.",
              "replacement_pod_id": identity["pod_id"]}
    with path.open("a") as stream:
        stream.write(json.dumps(record) + "\n")
    print(json.dumps({"closed_interrupted_run": entry["id"], "condition": entry["condition"]}), flush=True)
