"""Development-exposure index (spec §8.3 "Prior-pilot exposure"; plan D1-D2; T-L10).

The locked inventory (``locks/exposure/inventory.v1.json``) lists everything earlier project work consulted. Each
measured condition gets ``development_exposed`` if ANY entry covers it, with the most specific level:

* ``condition_exact``  - the exact (compound, dose, line, time) arm appears in a consulted task set;
* ``target_exact``     - the target (in that cell line) appears in an exactly reconstructed consulted set;
* ``target_blanket``   - the target appears in a superset reconstruction (unreadable teammate selections);
* ``source_aggregate`` - only whole-source / aggregate consultation (e.g. PCA fits, effect-magnitude screens).

Otherwise ``audited_no_known_overlap`` (an audit result with limits, not proof of absence). Inventory symbols are
resolved through the same locked HGNC table as everything else. A condition can never lose exposure by being
regenerated or moved (T-L10): the index is keyed on source, cell line and canonical target identity.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable

LEVEL_ORDER = ("condition_exact", "target_exact", "target_blanket", "source_aggregate")


def _line(s: str | None) -> str:
    return (s or "").strip().upper().replace("-", "")


class ExposureIndex:
    def __init__(self, inventory: dict[str, Any], resolve: Callable[[str], str | None]):
        self.version_sha = inventory.get("redaction", {}).get("full_sha256")
        self.by_target: dict[tuple[str, str, str], list[tuple[str, str]]] = defaultdict(list)
        self.by_condition: dict[str, list[tuple[str, str]]] = defaultdict(list)
        self.whole: list[tuple[str, str | None, str | None, str]] = []  # (sid, line or None, time filter, name)
        self.unresolved_symbols: dict[str, int] = defaultdict(int)
        for e in inventory["entries"]:
            name, level, conf = e["exposure_source"], e["level"], e.get("confidence", "")
            sids = [s for s in e.get("perturb_eval_sources", []) if s != "D01"]
            line = _line(e.get("cell_line"))
            if level == "target":
                lev = "target_exact" if conf == "exact" else "target_blanket"
                for sym in e.get("targets", []):
                    hid = resolve(sym)
                    if not hid:
                        self.unresolved_symbols[name] += 1
                        continue
                    for sid in sids:
                        self.by_target[(sid, line, hid)].append((name, lev))
                if name.startswith("scfm_bench_t21"):  # selection read every essential-screen effect size
                    for sid in sids:
                        self.whole.append((sid, line, "essential", name))
            elif level == "compound_dose":
                for c in e.get("conditions", []):
                    if c.get("d06_condition_id"):
                        self.by_condition[c["d06_condition_id"]].append((name, "condition_exact"))
            elif level in ("whole_source",):
                if not sids:
                    continue
                known_line = line if line in ("K562", "RPE1", "HEPG2", "JURKAT", "A549", "MCF7") else None
                tfilter = "24" if "24h" in name or "24 h" in str(e.get("scope", "")) else None
                for sid in sids:
                    self.whole.append((sid, known_line, tfilter, name))
            # blanket_legacy_test concerns D01 itself (whole legacy test set); D02/D03 lineage is covered by the
            # per-line target entries above

    def condition_status(self, sid: str, context_key: str, targets: Iterable[str], condition_id: str) -> dict[str, Any]:
        f = dict(p.partition("=")[::2] for p in context_key.split("|"))
        line = _line(f.get("cell_line"))
        hits: list[tuple[str, str]] = list(self.by_condition.get(condition_id, []))
        for t in targets:
            hits += self.by_target.get((sid, line, t), [])
        for wsid, wline, tfilter, name in self.whole:
            if wsid != sid or (wline and wline != line):
                continue
            if tfilter == "essential" and f.get("screen") != "essential":
                continue
            if tfilter == "24" and f.get("time") not in ("24", "24.0"):
                continue
            hits.append((name, "source_aggregate"))
        if sid == "D01":
            hits.append(("perturbqa_legacy_test_blanket", "source_aggregate"))
        if not hits:
            return {"status": "audited_no_known_overlap", "level": None, "entries": []}
        lev = min((h[1] for h in hits), key=LEVEL_ORDER.index)
        return {"status": "development_exposed", "level": lev, "entries": sorted({h[0] for h in hits})}


def load_index(path: Path, resolve: Callable[[str], str | None]) -> ExposureIndex:
    return ExposureIndex(json.loads(Path(path).read_text()), resolve)


def condition_table(index: ExposureIndex, tables: dict[tuple[str, str], Any]):
    """One row per QC-passing treated condition of every construct table."""
    import pandas as pd

    rows = []
    for (sid, stem), df in sorted(tables.items()):
        tr = df[(~df.is_control) & df.qc_pass & df.intervention_key.notna()]
        for r in tr.itertuples(index=False):
            targets = [] if str(r.intervention_key).startswith("chemical:") else str(r.hgnc_id).split("+")
            st = index.condition_status(sid, r.context_key, targets, r.condition_id)
            rows.append({"source_id": sid, "store": stem, "context_key": r.context_key, "condition_id": r.condition_id,
                         "intervention_key": r.intervention_key, "status": st["status"], "level": st["level"],
                         "entries": "|".join(st["entries"])})
    return pd.DataFrame(rows)
