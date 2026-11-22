"""Apply upstream preprocessing and shuffle code without running either model."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor/bio-mirage"))
from input_use.modalities.dna.prepare import truncate_around
from input_use.modalities.dna.interventions import make_conditions

rows = json.loads((ROOT / "data/private/rows.json").read_text())
sequences, references = {}, {}
seeds = (20260812, 20260813, 20260814)
for row in rows:
    ref, var = truncate_around(row["reference_sequence"], row["variant_sequence"], 1024)
    conditions = {"intact": [ref, var]}
    for index, seed in enumerate(seeds):
        # Preserve the upstream RNG call order: it builds scramble_variant first.
        conditions[f"shuffle_{index}"] = make_conditions(ref, var, row["question"], seed + row["index"])["scramble"]["dna_sequences"]
    references[row["example_id"]] = {}
    for condition, pair in conditions.items():
        keys = []
        for sequence in pair:
            key = hashlib.sha256(sequence.encode()).hexdigest()
            sequences[key] = sequence
            keys.append(key)
        references[row["example_id"]][condition] = keys
manifest = {"preprocessing": "bio-mirage truncate_around(per_side=1024); upstream Evo2Tokenizer truncation at 2048; no special tokens",
            "shuffle_seeds": seeds, "references": references, "sequences": sequences}
target = ROOT / "data/private/cache_manifest.json"
target.write_text(json.dumps(manifest), encoding="utf-8")
print(json.dumps({"queries": len(references), "unique_sequences": len(sequences),
                  "raw_bf16_upper_bound_gib": sum(min(len(s), 2048) * 1920 * 2 for s in sequences.values()) / 1024**3,
                  "manifest_sha256": hashlib.sha256(target.read_bytes()).hexdigest()}, indent=2))
