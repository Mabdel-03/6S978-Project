"""Aggregate comparison of two unedited runs; never displays individual rows."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval import correct_vector, label_of, load_rows


def intact(path):
    with path.open() as stream:
        records = [json.loads(line) for line in stream]
    return {record["example_id"]: record for record in records if record["condition"] == "intact"}


old = intact(ROOT / "runs/baseline_rtx6000_interrupted/predictions.jsonl")
new = intact(ROOT / "runs/baseline/predictions.jsonl")
shared = set(old) & set(new)
if not shared:
    raise RuntimeError("No common completed intact queries yet.")
labels = json.loads((ROOT / "data/labels.json").read_text())
rows = [row for row in load_rows() if row["example_id"] in shared]
old_raw = {eid: old[eid]["raw"] for eid in shared}
new_raw = {eid: new[eid]["raw"] for eid in shared}
old_hit = correct_vector(rows, old_raw, labels).astype(bool)
new_hit = correct_vector(rows, new_raw, labels).astype(bool)
old_labels = {eid: label_of(old_raw[eid], labels) for eid in shared}
new_labels = {eid: label_of(new_raw[eid], labels) for eid in shared}
report = {"models": "Unedited RTX 6000 Ada versus unedited A100; same pinned runtime and weights.",
          "matched_completed_queries": len(shared), "all_queries": len(shared) == 1449,
          "text_token_hash_matches": sum(old[eid]["text_token_sha256"] == new[eid]["text_token_sha256"] for eid in shared),
          "projected_dna_hash_matches": sum(old[eid]["dna_tensor_sha256"] == new[eid]["dna_tensor_sha256"] for eid in shared),
          "raw_generation_matches": sum(old_raw[eid] == new_raw[eid] for eid in shared),
          "parsed_label_matches": sum(old_labels[eid] == new_labels[eid] for eid in shared),
          "unmapped_old": sum(value is None for value in old_labels.values()),
          "unmapped_new": sum(value is None for value in new_labels.values()),
          "old_correct": int(old_hit.sum()), "new_correct": int(new_hit.sum()),
          "gained_on_a100": int((~old_hit & new_hit).sum()),
          "lost_on_a100": int((old_hit & ~new_hit).sum()),
          "use": "Runtime diagnostic only. Edited candidates use the fresh same-hardware A100 baseline as their counterfactual."}
(ROOT / "runs/diagnosis/hardware_comparison.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
if report["text_token_hash_matches"] != len(shared):
    raise RuntimeError("Text inputs changed unexpectedly across the two unedited runs.")
