"""Check partition overlap at the actual intact cached-sequence-pair level."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rows = json.loads((ROOT / "data/private/rows.json").read_text())
cache = json.loads((ROOT / "data/private/cache_manifest.json").read_text())
pools = {"dev": [r for r in rows if r["genome_dependent"] and r["genome_partition"] == "dev"],
         "held_out": [r for r in rows if r["genome_dependent"] and r["genome_partition"] == "held_out"],
         "guard": [r for r in rows if r["guard_eligible"]]}
keys = {name: {tuple(cache["references"][r["example_id"]]["intact"]) for r in chosen} for name, chosen in pools.items()}
report = {"method": "Compare only ordered SHA-256 pairs of intact preprocessed reference/variant sequences; no examples or labels inspected.",
          "partitions": {name: {"queries": len(chosen), "genome_ids": len({r['genome_id'] for r in chosen}),
                                "unique_cached_input_pairs": len(keys[name])} for name, chosen in pools.items()},
          "dev_held_out_shared_cached_pairs": len(keys["dev"] & keys["held_out"]),
          "guard_held_out_shared_cached_pairs": len(keys["guard"] & keys["held_out"])}
(ROOT / "data/cached_partition_audit.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
